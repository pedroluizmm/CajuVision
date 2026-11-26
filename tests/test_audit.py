"""Testes de src/audit.py — imagens sintéticas geradas em diretório temporário (sem internet)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image, PngImagePlugin

from src import audit


def _imagem_estruturada(semente: int, lado: int = 128) -> Image.Image:
    """Imagem RGB com gradientes e formas assimétricas (sensível a rotações e espelhamentos)."""
    rng = np.random.default_rng(semente)
    y, x = np.mgrid[0:lado, 0:lado] / lado
    a = np.stack([x * 255, (x * y) * 255, (1 - y) * 200], axis=-1)
    for _ in range(6):
        cx, cy, r = rng.integers(10, lado - 10, 2).tolist() + [int(rng.integers(5, 20))]
        a[(np.mgrid[0:lado, 0:lado][0] - cy) ** 2 + (np.mgrid[0:lado, 0:lado][1] - cx) ** 2 < r * r] = rng.integers(0, 255, 3)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


# --------------------------------------------------------------------------- integridade
def test_inspecionar_imagem_valida_e_invalidas(tmp_path):
    ok = tmp_path / "ok.jpg"
    _imagem_estruturada(1).resize((80, 60)).save(ok, quality=90)
    dados = ok.read_bytes()
    (tmp_path / "truncada.jpg").write_bytes(dados[: len(dados) // 2])
    (tmp_path / "texto.jpg").write_bytes(b"isto nao e uma imagem")
    (tmp_path / "vazia.jpg").write_bytes(b"")

    r = audit.inspecionar_imagem(ok)
    assert r["valido"] and r["formato"] == "JPEG" and (r["largura"], r["altura"]) == (80, 60)
    assert r["canais"] == 3 and len(r["phash_d4"].split(";")) == 8 and len(r["sha256_pixels"]) == 64
    assert r["jpeg_subamostragem"] in (0, 1, 2) and r["jpeg_tabela_lum_media"] > 0
    for nome in ("truncada.jpg", "texto.jpg", "vazia.jpg"):
        r = audit.inspecionar_imagem(tmp_path / nome)
        assert r["valido"] is False and r["erro"], nome


def test_inspecao_distingue_falha_de_acesso_e_nao_interrompe_o_lote(tmp_path):
    """Regressão (auditoria Codex, §8): arquivo ausente ou ilegível não pode derrubar o lote."""
    ok = tmp_path / "ok.jpg"
    _imagem_estruturada(11).save(ok, quality=90)
    (tmp_path / "pasta.jpg").mkdir()                      # caminho que existe mas não é arquivo legível
    caminhos = [ok, tmp_path / "ausente.jpg", tmp_path / "pasta.jpg"]
    r = audit.inspecionar_imagens(caminhos, trabalhadores=2)
    assert r["valido"].tolist() == [True, False, False]
    assert r.loc[1, "erro"].startswith("acesso:") and r.loc[2, "erro"].startswith("acesso:")
    assert r.loc[1, "sha256"] == "" and r.loc[1, "bytes"] == 0
    (tmp_path / "texto.jpg").write_bytes(b"nao e imagem")
    assert audit.inspecionar_imagem(tmp_path / "texto.jpg")["erro"].startswith("decodificacao:")


def test_hash_de_pixels_ignora_metadados_do_arquivo(tmp_path):
    img = _imagem_estruturada(2)
    info = PngImagePlugin.PngInfo()
    info.add_text("comentario", "metadado extra")
    img.save(tmp_path / "a.png")
    img.save(tmp_path / "b.png", pnginfo=info)
    a, b = audit.inspecionar_imagem(tmp_path / "a.png"), audit.inspecionar_imagem(tmp_path / "b.png")
    assert a["sha256"] != b["sha256"] and a["sha256_pixels"] == b["sha256_pixels"]


# --------------------------------------------------------------------------- hash perceptual
def test_phash_d4_invariante_a_rotacoes_e_espelhamentos():
    img = _imagem_estruturada(3)
    h = audit.phash_d4(img)
    for indice, nome in enumerate(audit.TRANSFORMACOES_D4):
        transformada = audit.aplicar_simetria(img, indice)
        distancia, _, _ = audit.distancia_d4(h, audit.phash_d4(transformada))
        assert distancia <= 2, f"{nome}: distância {distancia}"
    # Sem a invariância D4, a rotação de 90° costuma mudar muitos bits.
    rot = audit.phash_d4(audit.aplicar_simetria(img, 1))
    assert int(np.bitwise_count(h[0] ^ rot[0])) > 8


def test_phash_separa_imagens_independentes():
    d, _, _ = audit.distancia_d4(audit.phash_d4(_imagem_estruturada(4)), audit.phash_d4(_imagem_estruturada(5)))
    assert d >= 12


def test_hex_ida_e_volta():
    h = audit.phash_d4(_imagem_estruturada(6))
    assert (audit.hex_para_hashes(audit.hashes_para_hex(h)) == h).all()
    with pytest.raises(ValueError):
        audit.hex_para_hashes("abc;def")


# --------------------------------------------------------------------------- pares e grupos
def _hashes_sinteticos():
    rng = np.random.default_rng(0)
    base = rng.integers(0, np.iinfo(np.int64).max, size=(6, 8), dtype=np.int64).astype(np.uint64)
    base[1] = base[0]                                  # 1 = cópia de 0
    base[2] = base[0] ^ np.uint64(0b111)               # 2 difere de 0 em 3 bits em todas as simetrias
    base[3, 2] = base[0, 0]                            # 3 = rotação de 180° de 0 (só a simetria 2 coincide)
    return base


def test_pares_proximos_consideram_simetrias_e_vizinho_mais_proximo():
    pares, vizinho = audit.pares_proximos(_hashes_sinteticos(), limite=4)
    obtidos = {(r.i, r.j): r.distancia for r in pares.itertuples()}
    assert obtidos[(0, 1)] == 0 and obtidos[(0, 2)] == 3 and obtidos[(1, 2)] == 3
    assert obtidos[(0, 3)] == 0, "a rotação de 180° deve ser reconhecida"
    assert (4, 5) not in obtidos
    assert vizinho[0] == 0 and vizinho[2] == 3 and vizinho[4] > 4
    assert len(pd.concat([pares, pares])) == 2 * len(pares), "o resultado deve funcionar em operações do pandas"


def test_agrupar_componentes_deterministicos_e_valida_indices():
    grupos = audit.agrupar(6, [(2, 0), (1, 2), (4, 5)])
    assert grupos.tolist() == [0, 0, 0, 1, 2, 2]
    with pytest.raises(ValueError):
        audit.agrupar(3, [(0, 3)])


def test_diametro_detecta_encadeamento():
    h = _hashes_sinteticos()
    grupos = np.array([0, 0, 0, 1, 2, 3])
    diam = audit.diametro_grupos(grupos, h).set_index("grupo")
    assert diam.loc[0, "tamanho"] == 3 and diam.loc[0, "diametro"] == 3


def test_indice_sequencial_extrai_numero_do_nome():
    nomes = pd.Series(["leaf miner1101_.jpg", "anthracnose10_.jpg", "gumosis7.jpg", "sem_numero.jpg"])
    assert audit.indice_sequencial(nomes).tolist() == [1101, 10, 7, -1]


def test_arestas_sequenciais_respeitam_pasta_delta_e_limite():
    h = _hashes_sinteticos()  # 0≈1 (d=0), 2 difere em 3 bits, 4 e 5 aleatórios
    pastas = pd.Series(["x", "x", "x", "y", "x", "x"])
    indices = np.array([10, 11, 12, 11, 20, 21])
    ar = audit.arestas_sequenciais(pastas, indices, h, {1: 4, 2: 0})
    obtidos = {(r.i, r.j, r.delta) for r in ar.itertuples()}
    assert (0, 1, 1) in obtidos and (1, 2, 1) in obtidos   # vizinhos imediatos e semelhantes
    assert (0, 2, 2) not in obtidos                        # Δ=2 exige distância 0; aqui é 3
    assert not any(3 in (i, j) for i, j, _ in obtidos)     # pasta diferente nunca é ligada por sequência
    assert (4, 5, 1) not in obtidos                        # vizinhos, mas visualmente distantes


def test_correlacao_detalhes_reconhece_mesma_foto_girada():
    img, outra = _imagem_estruturada(9), _imagem_estruturada(10)
    girada = audit.aplicar_simetria(img, 3)                # rot270
    D = audit.detalhes_alta_frequencia([img, girada, outra])
    H = np.stack([audit.phash_d4(x) for x in (img, girada, outra)])
    pares = []
    for i, j in ((0, 1), (0, 2)):
        d, s, lado = audit.distancia_d4(H[i], H[j])
        pares.append({"i": i, "j": j, "simetria": s, "lado": lado})
    ncc = audit.correlacao_detalhes(D, pd.DataFrame(pares))
    assert ncc[0] > 0.9 and ncc[1] < 0.5
    with pytest.raises(ValueError):
        audit.correlacao_detalhes(D, pd.DataFrame([{"i": 0, "j": 1}]))


def test_similaridade_deslocada_tolera_reenquadramento_e_rotacao():
    """Recaptura com pequeno deslocamento (e girada) deve pontuar alto; imagens independentes, baixo."""
    cena = _imagem_estruturada(12, lado=176)
    base = cena.crop((0, 0, 160, 160))
    deslocada = cena.crop((6, 4, 166, 164))                                  # reenquadramento de poucos pixels
    girada = audit.aplicar_simetria(cena.crop((4, 6, 164, 166)), 1)
    D = audit.detalhes_alta_frequencia([base, deslocada, girada, _imagem_estruturada(13, lado=160)], lado=48, raio=2)
    sim, alinh = audit.similaridade_deslocada(D, [0, 0, 0], [1, 2, 3], max_desloc=3)
    assert sim[0] > 0.8 and sim[1] > 0.8 and sim[2] < 0.5
    assert alinh[1, 0] in (3, 1), "a rotação de 90° deve ser reconhecida pela simetria aplicada a B"
    sem_desloc, _ = audit.similaridade_deslocada(D, [0], [1], max_desloc=0)
    assert sim[0] >= sem_desloc[0]
    with pytest.raises(ValueError):
        audit.similaridade_deslocada(D, [0, 1], [1], max_desloc=3)


def test_ligacoes_adjudicadas_exigem_vereditos_explicitos():
    """Regressão (A02): só vereditos explícitos ligam; 'incerto' nunca é tratado como confirmado por exclusão."""
    v = pd.DataFrame([
        dict(caminho_a="a1", caminho_b="a2", rotulo_a="x", rotulo_b="x", veredito="mesma_origem"),
        dict(caminho_a="a3", caminho_b="a4", rotulo_a="x", rotulo_b="x", veredito="mesma_cena_provavel"),
        dict(caminho_a="a5", caminho_b="a6", rotulo_a="x", rotulo_b="x", veredito="distintas"),
        dict(caminho_a="a7", caminho_b="a8", rotulo_a="x", rotulo_b="x", veredito="incerto"),
        dict(caminho_a="a9", caminho_b="b1", rotulo_a="x", rotulo_b="y", veredito="inconclusivo"),
    ])
    sem = audit.ligacoes_adjudicadas(v, "nao_ligar")
    assert set(zip(sem.caminho_a, sem.caminho_b)) == {("a1", "a2"), ("a3", "a4")}
    com = audit.ligacoes_adjudicadas(v, "ligar")
    assert ("a7", "a8") in set(zip(com.caminho_a, com.caminho_b))
    assert ("a9", "b1") not in set(zip(com.caminho_a, com.caminho_b)), "inconclusivo entre classes não isola imagens"
    assert set(com.motivo) == {"adjudicado_mesma_cena", "adjudicado_inconclusivo_precaucao"}
    seq = audit.ligacoes_adjudicadas(v.assign(sequencial=[True, False, False, False, True]), "ligar_sequenciais")
    assert ("a7", "a8") not in set(zip(seq.caminho_a, seq.caminho_b)), "inconclusivo não sequencial não liga"
    seq = audit.ligacoes_adjudicadas(v.assign(sequencial=[False, False, False, True, True]), "ligar_sequenciais")
    assert set(zip(seq.caminho_a, seq.caminho_b)) == {("a1", "a2"), ("a3", "a4"), ("a7", "a8")}
    with pytest.raises(ValueError, match="sequencial"):
        audit.ligacoes_adjudicadas(v, "ligar_sequenciais")
    # 'sequencial' lido de CSV como texto: "False" não pode virar True (todos os inconclusivos seriam ligados)
    with pytest.raises(ValueError, match="booleana"):
        audit.ligacoes_adjudicadas(v.assign(sequencial=["True", "False", "False", "False", "True"]), "ligar_sequenciais")
    for invalido in ("", "talvez"):
        with pytest.raises(ValueError, match="vereditos desconhecidos"):
            audit.ligacoes_adjudicadas(v.assign(veredito=invalido), "ligar")
    with pytest.raises(ValueError):
        audit.ligacoes_adjudicadas(v, "depende")


def test_ligacoes_preventivas_so_para_inconclusivos_de_mesmo_rotulo():
    """D-041 (opção C+): o responsável liga por precaução pares inconclusivos não sequenciais, sem afirmar
    correspondência fotográfica; a decisão nunca contradiz um veredito explícito nem cruza classes."""
    v = pd.DataFrame([
        dict(id="R1", caminho_a="a1", caminho_b="a2", rotulo_a="x", rotulo_b="x", veredito="inconclusivo", sequencial=False),
        dict(id="R2", caminho_a="a3", caminho_b="a4", rotulo_a="x", rotulo_b="x", veredito="inconclusivo", sequencial=True),
        dict(id="R3", caminho_a="a5", caminho_b="a6", rotulo_a="x", rotulo_b="x", veredito="distintas", sequencial=False),
        dict(id="R4", caminho_a="a7", caminho_b="b1", rotulo_a="x", rotulo_b="y", veredito="inconclusivo", sequencial=False),
    ])
    sem = audit.ligacoes_adjudicadas(v, "ligar_sequenciais")
    assert set(zip(sem.caminho_a, sem.caminho_b)) == {("a3", "a4")}
    com = audit.ligacoes_adjudicadas(v, "ligar_sequenciais", preventivas={"R1"})
    assert dict(zip(zip(com.caminho_a, com.caminho_b), com.motivo)) == {
        ("a3", "a4"): "adjudicado_inconclusivo_precaucao", ("a1", "a2"): "adjudicado_inconclusivo_preventivo"}
    for invalida, mensagem in (({"R3"}, "inconclusivos de mesmo rótulo"), ({"R4"}, "inconclusivos de mesmo rótulo"),
                               ({"R9"}, "inexistentes")):
        with pytest.raises(ValueError, match=mensagem):
            audit.ligacoes_adjudicadas(v, "ligar_sequenciais", preventivas=invalida)
    with pytest.raises(ValueError, match="'id'"):
        audit.ligacoes_adjudicadas(v.drop(columns="id"), "ligar_sequenciais", preventivas={"R1"})


def test_folha_de_pares_gera_png_e_valida_colunas(tmp_path):
    for nome, semente in (("a.jpg", 7), ("b.jpg", 8)):
        _imagem_estruturada(semente).save(tmp_path / nome)
    pares = pd.DataFrame([{"caminho_a": "a.jpg", "caminho_b": "b.jpg", "distancia": 3, "simetria": 2, "lado": "b",
                           "rotulo_a": "x", "rotulo_b": "y", "veredito": "distintas"}])
    saida = audit.salvar_folha_de_pares(pares, tmp_path, tmp_path / "folha.png", "teste", "rodapé")
    with Image.open(saida) as im:
        assert im.format == "PNG" and im.height > 140
    with pytest.raises(ValueError):
        audit.salvar_folha_de_pares(pares.drop(columns=["lado"]), tmp_path, tmp_path / "x.png", "t", "r")


def test_rodape_de_creditos_nao_e_truncado(tmp_path):
    """Regressão (A09): o crédito CC BY 4.0 precisa caber inteiro na folha, com quebra de linha."""
    from PIL import ImageDraw, ImageFont

    credito = ("Imagens: Mensah, P. K. et al. (2023), CCMT, Mendeley Data, v1, DOI 10.17632/bwh3zbpkpv.1. "
               "Licença CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Alterações: redimensionamento "
               "para exibição e alinhamento por rotação de 90° ou espelhamento.")
    fonte = ImageFont.load_default(size=13)
    desenho = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    linhas = audit._quebrar_texto(credito, fonte, 300, desenho)
    assert len(linhas) > 1 and " ".join(linhas).split() == credito.split(), "nenhuma palavra pode se perder"
    assert all(desenho.textlength(l, font=fonte) <= 300 for l in linhas if " " in l)
    for nome, semente in (("a.jpg", 7), ("b.jpg", 8)):
        _imagem_estruturada(semente).save(tmp_path / nome)
    pares = pd.DataFrame([{"caminho_a": "a.jpg", "caminho_b": "b.jpg", "distancia": 3, "simetria": 0, "lado": "b",
                           "rotulo_a": "x", "rotulo_b": "x", "texto_extra": "sim = 0,91\nação: ligar"}])
    curta = audit.salvar_folha_de_pares(pares, tmp_path, tmp_path / "curta.png", "t", "crédito")
    longa = audit.salvar_folha_de_pares(pares, tmp_path, tmp_path / "longa.png", "t", credito)
    with Image.open(curta) as c, Image.open(longa) as l:
        assert l.height > c.height, "um crédito longo deve ganhar linhas, não ser cortado"


# --------------------------------------------------------------------------- política de duplicatas
def test_politica_de_duplicatas_exatas_e_por_pixels():
    linha = dict(valido=True, erro="", sha256_pixels="")
    df = pd.DataFrame([
        dict(linha, caminho="x/2.jpg", rotulo="x", sha256="S1", sha256_pixels="P1"),
        dict(linha, caminho="x/1.jpg", rotulo="x", sha256="S1", sha256_pixels="P1"),   # dup. exata, mesmo rótulo
        dict(linha, caminho="x/3.jpg", rotulo="x", sha256="S2", sha256_pixels="P2"),
        dict(linha, caminho="y/1.jpg", rotulo="y", sha256="S2", sha256_pixels="P2"),   # dup. exata, conflito
        dict(linha, caminho="x/4.jpg", rotulo="x", sha256="S4", sha256_pixels="P4"),
        dict(linha, caminho="x/5.jpg", rotulo="x", sha256="S5", sha256_pixels="P4"),   # mesmos pixels
        dict(linha, caminho="z/1.jpg", rotulo="z", sha256="S6", sha256_pixels="", valido=False, erro="OSError: x"),
    ])
    r = audit.aplicar_politica_duplicatas(df).set_index("caminho")
    assert r.loc["x/1.jpg", "status"] == "incluida"
    assert r.loc["x/2.jpg", "status"] == "excluida" and r.loc["x/2.jpg", "duplicata_de"] == "x/1.jpg"
    assert r.loc["x/2.jpg", "motivo"] == "duplicata_exata_arquivo_mesmo_rotulo"
    assert r.loc[["x/3.jpg", "y/1.jpg"], "motivo"].eq("duplicata_exata_arquivo_rotulos_conflitantes").all()
    assert r.loc["x/4.jpg", "status"] == "incluida"
    assert r.loc["x/5.jpg", "motivo"] == "duplicata_exata_pixels_mesmo_rotulo"
    assert r.loc["z/1.jpg", "motivo"].startswith("imagem_invalida")
    assert len(r) == len(df), "nenhuma linha pode ser removida (exclusão é lógica)"


def test_conflito_simultaneo_de_arquivo_e_pixels_exclui_a_recodificacao():
    """Regressão (A08): dois arquivos idênticos com rótulos conflitantes e uma recodificação dos mesmos
    pixels. Antes, a recodificação continuava incluída; agora a classe de equivalência inteira é excluída."""
    linha = dict(valido=True, erro="")
    df = pd.DataFrame([
        dict(linha, caminho="x/1.jpg", rotulo="x", sha256="S1", sha256_pixels="P1"),
        dict(linha, caminho="y/1.jpg", rotulo="y", sha256="S1", sha256_pixels="P1"),
        dict(linha, caminho="x/2.jpg", rotulo="x", sha256="S2", sha256_pixels="P1"),   # recodificação
        dict(linha, caminho="x/3.jpg", rotulo="x", sha256="S3", sha256_pixels="P3"),
    ])
    r = audit.aplicar_politica_duplicatas(df).set_index("caminho")
    assert (r.loc[["x/1.jpg", "y/1.jpg", "x/2.jpg"], "status"] == "excluida").all()
    assert r.loc["x/1.jpg", "motivo"] == "duplicata_exata_arquivo_rotulos_conflitantes"
    assert r.loc["x/2.jpg", "motivo"] == "duplicata_exata_pixels_rotulos_conflitantes"
    assert r.loc["x/3.jpg", "status"] == "incluida"
    # Cadeia transitiva com o mesmo rótulo: arquivo igual a um, pixels iguais a outro → uma representante.
    cadeia = pd.DataFrame([
        dict(linha, caminho="z/1.jpg", rotulo="z", sha256="T1", sha256_pixels="Q1"),
        dict(linha, caminho="z/2.jpg", rotulo="z", sha256="T1", sha256_pixels="Q1"),
        dict(linha, caminho="z/3.jpg", rotulo="z", sha256="T3", sha256_pixels="Q1"),
    ])
    c = audit.aplicar_politica_duplicatas(cadeia).set_index("caminho")
    assert c["status"].tolist() == ["incluida", "excluida", "excluida"]
    assert c.loc["z/2.jpg", "motivo"].startswith("duplicata_exata_arquivo") and c.loc["z/3.jpg", "motivo"].startswith(
        "duplicata_exata_pixels")
    assert set(c.loc[["z/2.jpg", "z/3.jpg"], "duplicata_de"]) == {"z/1.jpg"}


def test_politica_rejeita_imagem_valida_sem_hash():
    df = pd.DataFrame([dict(caminho="x/1.jpg", rotulo="x", sha256="", sha256_pixels="P", valido=True, erro="")])
    with pytest.raises(ValueError, match="sem 'sha256'"):
        audit.aplicar_politica_duplicatas(df)


# --------------------------------------------------------------------------- vazamento e atalhos
def test_classe_da_pasta():
    assert audit.classe_da_pasta("CCMT Dataset-Augmented/Cashew/train_set/leaf miner3466") == "leaf miner"
    assert audit.classe_da_pasta("Raw Data/CCMT Dataset/Cashew/gumosis") == "gumosis"


def test_comparar_conjuntos_por_hash_relata_contagens_e_denominador():
    a = pd.DataFrame({"sha256": ["h1", "h2", "h2", "h3"], "classe": ["x", "y", "y", "z"]})
    b = pd.DataFrame({"sha256": ["h2", "h4", "h1"], "classe": ["y", "y", "w"]})
    r = audit.comparar_conjuntos_por_hash(a, b)
    assert (r["arquivos_a"], r["hashes_unicos_a"], r["arquivos_b"], r["hashes_unicos_b"]) == (4, 3, 3, 3)
    assert r["hashes_unicos_coincidentes"] == 2
    assert r["arquivos_a_com_hash_em_b"] == 3 and r["arquivos_b_com_hash_em_a"] == 2
    assert r["proporcao_b"] == pytest.approx(2 / 3) and r["denominador"] == "arquivos_b"
    assert r["coincidencias_com_classe_divergente"] == 1   # h1: classe x em A, w em B


def test_diagnostico_atalho_compara_com_baseline_do_treino():
    rng = np.random.default_rng(0)
    y_tr, y_va = rng.choice(["a", "b", "c"], 300, p=[0.6, 0.2, 0.2]), rng.choice(["a", "b", "c"], 100, p=[0.6, 0.2, 0.2])
    codigo = {"a": 0.0, "b": 1.0, "c": 2.0}
    x_tr = np.c_[[codigo[v] for v in y_tr]] + rng.normal(0, 0.1, (300, 1))
    x_va = np.c_[[codigo[v] for v in y_va]] + rng.normal(0, 0.1, (100, 1))
    r = audit.diagnostico_atalho(x_tr, y_tr, x_va, y_va, semente=42).set_index("modelo")
    assert r.loc["baseline_majoritario", "acuracia"] == pytest.approx((y_va == "a").mean())
    assert r.loc["regressao_logistica", "f1_macro"] > r.loc["baseline_majoritario", "f1_macro"]
