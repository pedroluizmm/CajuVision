"""Testes de src/dataset.py — sem internet e sem o dataset completo.

O único teste que usa artefato real é o de integridade do manifesto versionado (`dados/manifest.csv`).
"""

from __future__ import annotations

import email.message
import email.utils
import hashlib
import json
import pathlib
import urllib.error

import numpy as np
import pandas as pd
import pytest

from src import dataset as ds

RAIZ = pathlib.Path(__file__).resolve().parents[1]


def _sha(conteudo: bytes) -> str:
    return hashlib.sha256(conteudo).hexdigest()


def _arquivo(fid: str, nome: str, pasta: str, conteudo: bytes) -> dict:
    return {
        "id": fid, "filename": nome, "folder_id": pasta, "size": len(conteudo),
        "content_details": {"sha256_hash": _sha(conteudo), "download_url": f"https://exemplo.invalid/{fid}"},
    }


@pytest.fixture
def metadados(tmp_path):
    pastas = [
        {"id": "R", "name": "Raw Data", "parent_id": None},
        {"id": "C", "name": "CCMT Dataset", "parent_id": "R"},
        {"id": "K", "name": "Cashew", "parent_id": "C"},
        {"id": "A", "name": "anthracnose", "parent_id": "K"},
        {"id": "G", "name": "gumosis", "parent_id": "K"},
        {"id": "O", "name": "Tomato", "parent_id": "C"},
    ]
    conteudos = {"f1": b"imagem-um", "f2": b"imagem-dois", "f3": b"outra-cultura"}
    dados = {
        "id": "abc", "version": 1, "versions": [{"version": 1}],
        "data_licence": {"short_name": "CC BY 4.0"},
        "files": [
            _arquivo("f1", "anthracnose1_.jpg", "A", conteudos["f1"]),
            _arquivo("f2", "gumosis1_.jpg", "G", conteudos["f2"]),
            _arquivo("f3", "x1_.jpg", "O", conteudos["f3"]),
        ],
    }
    caminho_dados, caminho_pastas = tmp_path / "dataset.json", tmp_path / "pastas.json"
    caminho_dados.write_text(json.dumps(dados), encoding="utf-8")
    caminho_pastas.write_text(json.dumps(pastas), encoding="utf-8")
    return caminho_dados, caminho_pastas, dados, pastas, conteudos


MAPA = {"anthracnose": "anthracnose", "gumosis": "gummosis"}


# --------------------------------------------------------------------------- metadados
def test_ler_metadados_reconstroi_caminhos_completos(metadados):
    info, tabela = ds.ler_metadados_mendeley(*metadados[:2])
    assert info["versao"] == 1 and info["versoes_publicadas"] == [1] and info["licenca"] == "CC BY 4.0"
    pastas = dict(zip(tabela["file_id"], tabela["pasta"]))
    assert pastas["f1"] == "Raw Data/CCMT Dataset/Cashew/anthracnose"
    assert pastas["f3"] == "Raw Data/CCMT Dataset/Tomato"
    assert tabela["sha256"].str.fullmatch(r"[0-9a-f]{64}").all()


@pytest.mark.parametrize("defeito", ["sem_sha", "sha_invalido", "pasta_desconhecida", "ciclo"])
def test_ler_metadados_rejeita_estrutura_invalida(metadados, defeito):
    caminho_dados, caminho_pastas, dados, pastas, _ = metadados
    if defeito == "sem_sha":
        del dados["files"][0]["content_details"]["sha256_hash"]
    elif defeito == "sha_invalido":
        dados["files"][0]["content_details"]["sha256_hash"] = "xyz"
    elif defeito == "pasta_desconhecida":
        dados["files"][0]["folder_id"] = "NAO_EXISTE"
    else:
        pastas[0]["parent_id"] = "K"  # R → K → C → R
    caminho_dados.write_text(json.dumps(dados), encoding="utf-8")
    caminho_pastas.write_text(json.dumps(pastas), encoding="utf-8")
    with pytest.raises(ValueError):
        ds.ler_metadados_mendeley(caminho_dados, caminho_pastas)


def test_digest_canonico_independe_da_ordem_e_detecta_alteracao(metadados):
    _, tabela = ds.ler_metadados_mendeley(*metadados[:2])
    referencia = ds.digest_listagem_canonica(tabela)
    assert ds.digest_listagem_canonica(tabela.iloc[::-1]) == referencia
    alterada = tabela.copy()
    alterada.loc[0, "sha256"] = "0" * 64
    assert ds.digest_listagem_canonica(alterada) != referencia


def test_verificar_fonte_detecta_divergencias(metadados):
    info, tabela = ds.ler_metadados_mendeley(*metadados[:2])
    fonte = {"dataset_id": "abc", "versao": 1, "licenca": "CC BY 4.0",
             "digest_listagem_canonica": ds.digest_listagem_canonica(tabela)}
    assert ds.verificar_fonte(info, tabela, fonte) == []
    errada = dict(fonte, versao=2, licenca="CC0", digest_listagem_canonica="f" * 64)
    assert len(ds.verificar_fonte(info, tabela, errada)) == 4  # versão, versões publicadas, licença, digest


# --------------------------------------------------------------------------- rótulos e caminhos
def test_selecionar_subconjunto_e_normalizar_rotulos(metadados):
    _, tabela = ds.ler_metadados_mendeley(*metadados[:2])
    sub = ds.selecionar_subconjunto(tabela, "Raw Data/CCMT Dataset/Cashew", MAPA)
    assert sub["file_id"].tolist() == ["f1", "f2"]
    assert dict(zip(sub["rotulo_original"], sub["rotulo"])) == {"anthracnose": "anthracnose", "gumosis": "gummosis"}
    assert sub["caminho"].tolist() == ["anthracnose/anthracnose1_.jpg", "gumosis/gumosis1_.jpg"]
    with pytest.raises(ValueError, match="fora do mapeamento"):
        ds.selecionar_subconjunto(tabela, "Raw Data/CCMT Dataset/Cashew", {"anthracnose": "anthracnose"})


@pytest.mark.parametrize("relativo", ["../fora.jpg", "a/../b.jpg", "a\\b.jpg", "/absoluto.jpg", "a//b.jpg", "x:y.jpg"])
def test_caminho_seguro_rejeita_travessia_e_nomes_inesperados(tmp_path, relativo):
    with pytest.raises(ValueError):
        ds.caminho_seguro(tmp_path, relativo)


def test_caminho_seguro_aceita_nomes_do_ccmt(tmp_path):
    alvo = ds.caminho_seguro(tmp_path, "leaf miner/leaf miner10_.jpg")
    assert alvo.parent.name == "leaf miner" and tmp_path.resolve() in alvo.parents


def test_espera_retry_after():
    assert ds.espera_retry_after("7") == 7.0
    futuro = email.utils.format_datetime(pd.Timestamp("2030-01-01", tz="UTC").to_pydatetime())
    assert ds.espera_retry_after(futuro) > 0
    assert ds.espera_retry_after("depois") is None
    assert ds.espera_retry_after(None) is None


# --------------------------------------------------------------------------- download
def _erro_http(codigo: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    cabecalhos = email.message.Message()
    if retry_after is not None:
        cabecalhos["Retry-After"] = retry_after
    return urllib.error.HTTPError("https://exemplo.invalid", codigo, "erro simulado", cabecalhos, None)


def test_baixar_arquivos_verifica_retenta_respeita_retry_after_e_reaproveita(metadados, tmp_path):
    _, tabela = ds.ler_metadados_mendeley(*metadados[:2])
    conteudos = metadados[4]
    sub = ds.selecionar_subconjunto(tabela, "Raw Data/CCMT Dataset/Cashew", MAPA)
    roteiro = {  # respostas simuladas por URL, em ordem
        "https://exemplo.invalid/f1": [_erro_http(429, "7"), b"conteudo-corrompido", conteudos["f1"]],
        "https://exemplo.invalid/f2": [_erro_http(404)],
    }
    chamadas, esperas = [], []

    def obter_falso(url, timeout):
        chamadas.append(url)
        resposta = roteiro[url].pop(0)
        if isinstance(resposta, Exception):
            raise resposta
        return resposta

    destino = tmp_path / "brutos"
    reg = ds.baixar_arquivos(sub, destino, obter=obter_falso, trabalhadores=1, intervalo_s=0,
                             dormir=esperas.append, relogio=lambda: 0.0)
    reg = reg.set_index("file_id")
    assert reg.loc["f1", "status"] == "baixado" and reg.loc["f1", "tentativas"] == 3
    assert reg.loc["f2", "status"] == "falha" and reg.loc["f2", "tentativas"] == 1
    assert int(reg.loc["f2", "http_status"]) == 404
    assert max(esperas) >= 7, "o Retry-After de 7 s deveria ter sido respeitado"
    assert "tentativa 1: HTTP 429" in reg.loc["f1", "erro"] and "tentativa 2: conteúdo divergente" in reg.loc["f1", "erro"], \
        "o histórico das tentativas que falharam deve ficar registrado mesmo com sucesso final"
    assert (destino / "anthracnose" / "anthracnose1_.jpg").read_bytes() == conteudos["f1"]
    assert not (destino / "gumosis" / "gumosis1_.jpg").exists()
    assert not list(destino.rglob("*.part"))

    # Segunda execução: arquivo íntegro é reaproveitado sem requisição.
    chamadas.clear()
    roteiro["https://exemplo.invalid/f2"] = [conteudos["f2"]]
    reg2 = ds.baixar_arquivos(sub, destino, obter=obter_falso, trabalhadores=1, intervalo_s=0,
                              dormir=esperas.append, relogio=lambda: 0.0).set_index("file_id")
    assert reg2.loc["f1", "status"] == "reutilizado" and reg2.loc["f2", "status"] == "baixado"
    assert chamadas == ["https://exemplo.invalid/f2"]


def test_baixar_arquivos_preserva_arquivo_local_divergente(metadados, tmp_path):
    _, tabela = ds.ler_metadados_mendeley(*metadados[:2])
    sub = ds.selecionar_subconjunto(tabela, "Raw Data/CCMT Dataset/Cashew", MAPA).iloc[:1]
    destino = tmp_path / "brutos"
    (destino / "anthracnose").mkdir(parents=True)
    (destino / "anthracnose" / "anthracnose1_.jpg").write_bytes(b"versao-local-diferente")
    reg = ds.baixar_arquivos(sub, destino, obter=lambda url, t: metadados[4]["f1"], trabalhadores=1, intervalo_s=0)
    assert reg.loc[0, "status"] == "baixado"
    assert (destino / "anthracnose" / "anthracnose1_.jpg.divergente").read_bytes() == b"versao-local-diferente"


def test_retry_after_e_respeitado_integralmente(metadados, tmp_path):
    """Regressão (A04): um Retry-After maior que a espera máxima do backoff não pode ser encurtado;
    acima do limite configurado, o arquivo falha sem nova tentativa antecipada."""
    _, tabela = ds.ler_metadados_mendeley(*metadados[:2])
    sub = ds.selecionar_subconjunto(tabela, "Raw Data/CCMT Dataset/Cashew", MAPA).iloc[:1]
    conteudo = metadados[4]["f1"]

    def roteiro(*respostas):
        fila = list(respostas)

        def obter(url, timeout):
            r = fila.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        return obter, fila

    esperas = []
    obter, _ = roteiro(_erro_http(503, "300"), conteudo)
    reg = ds.baixar_arquivos(sub, tmp_path / "a", obter=obter, trabalhadores=1, intervalo_s=0, espera_maxima_s=120,
                             dormir=esperas.append, relogio=lambda: 0.0)
    assert reg.loc[0, "status"] == "baixado" and max(esperas) >= 300

    esperas = []
    obter, fila = roteiro(_erro_http(429, "7200"), conteudo)
    reg = ds.baixar_arquivos(sub, tmp_path / "b", obter=obter, trabalhadores=1, intervalo_s=0,
                             limite_retry_after_s=3600, dormir=esperas.append, relogio=lambda: 0.0)
    assert reg.loc[0, "status"] == "falha" and "Retry-After de 7200 s" in reg.loc[0, "erro"]
    assert len(fila) == 1 and not esperas, "não pode haver nova tentativa antes do prazo pedido"


def test_divergentes_anteriores_nunca_sao_sobrescritos(metadados, tmp_path):
    _, tabela = ds.ler_metadados_mendeley(*metadados[:2])
    sub = ds.selecionar_subconjunto(tabela, "Raw Data/CCMT Dataset/Cashew", MAPA).iloc[:1]
    alvo = tmp_path / "anthracnose" / "anthracnose1_.jpg"
    alvo.parent.mkdir(parents=True)
    for versao in (b"primeira-divergencia", b"segunda-divergencia"):
        alvo.write_bytes(versao)
        ds.baixar_arquivos(sub, tmp_path, obter=lambda url, t: metadados[4]["f1"], trabalhadores=1, intervalo_s=0)
    assert (alvo.parent / "anthracnose1_.jpg.divergente").read_bytes() == b"primeira-divergencia"
    assert (alvo.parent / "anthracnose1_.jpg.divergente.1").read_bytes() == b"segunda-divergencia"


def test_salvar_csv_usa_finais_de_linha_lf(tmp_path):
    caminho = tmp_path / "x.csv"
    sha = ds.salvar_csv(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}), caminho)
    assert b"\r\n" not in caminho.read_bytes() and sha == ds.sha256_arquivo(caminho)


def test_registro_de_aquisicao_preserva_historico_e_sinaliza_falhas(tmp_path, monkeypatch):
    """Regressão (A04): o registro original não é o destino padrão, nada é sobrescrito e a execução
    incompleta termina com código 1."""
    caminho = tmp_path / "registro.csv"
    ds.salvar_csv(pd.DataFrame({"a": [1]}), caminho, exclusivo=True)
    original = caminho.read_bytes()
    with pytest.raises(FileExistsError):
        ds.salvar_csv(pd.DataFrame({"a": [2]}), caminho, exclusivo=True)
    assert caminho.read_bytes() == original

    novo = ds.caminho_registro_aquisicao(pd.Timestamp("2026-11-25T10:00:00Z").to_pydatetime())
    assert novo == "resultados/auditoria/aquisicao_20261125T100000Z.csv" and novo != ds.REGISTRO_AQUISICAO_ORIGINAL

    assert ds.codigo_saida_aquisicao(pd.DataFrame({"status": ["baixado", "reutilizado"]})) == 0
    assert ds.codigo_saida_aquisicao(pd.DataFrame({"status": ["baixado", "falha"]})) == 1
    assert ds.codigo_saida_aquisicao(pd.DataFrame({"status": []})) == 1

    # A CLI recusa um --registro existente antes de qualquer acesso à rede.
    monkeypatch.setattr("sys.argv", ["dataset", "adquirir", "--registro", str(caminho)])
    monkeypatch.setattr(ds, "garantir_metadados", lambda *a, **k: pytest.fail("não deveria acessar a rede"))
    with pytest.raises(SystemExit) as saida:
        ds._cli()
    assert saida.value.code == 2 and caminho.read_bytes() == original


# --------------------------------------------------------------------------- divisão
def _amostra_sintetica(semente=0):
    rng = np.random.default_rng(semente)
    classes = rng.choice(["a", "b", "c", "d", "e"], size=600, p=[0.27, 0.06, 0.21, 0.21, 0.25])
    grupos = np.arange(600).astype(str)
    for inicio in range(0, 120, 4):  # grupos de até 4 membros com o mesmo rótulo
        grupos[inicio:inicio + 4] = f"g{inicio}"
        classes[inicio:inicio + 4] = classes[inicio]
    return classes, grupos


PROPORCOES = {"treino": 0.70, "validacao": 0.15, "teste": 0.15}


def test_divisao_reprodutivel_sem_sobreposicao_e_com_todas_as_classes():
    classes, grupos = _amostra_sintetica()
    s1 = ds.dividir_agrupado_estratificado(classes, grupos, PROPORCOES, semente=42)
    s2 = ds.dividir_agrupado_estratificado(classes, grupos, PROPORCOES, semente=42)
    assert (s1 == s2).all(), "mesma semente deve gerar a mesma divisão"
    df = pd.DataFrame({"g": grupos, "s": s1, "c": classes})
    assert (df.groupby("g")["s"].nunique() == 1).all(), "nenhum grupo pode cruzar conjuntos"
    for s, alvo in PROPORCOES.items():
        assert set(df.loc[df["s"] == s, "c"]) == set("abcde")
        assert abs((df["s"] == s).mean() - alvo) < 0.05


def test_divisao_rejeita_entradas_invalidas():
    classes, grupos = _amostra_sintetica()
    misturado = classes.copy()
    misturado[1] = "e" if misturado[0] != "e" else "a"  # grupo g0 com rótulos mistos
    with pytest.raises(ValueError, match="mistura"):
        ds.dividir_agrupado_estratificado(misturado, grupos, PROPORCOES, semente=42)
    with pytest.raises(ValueError):
        ds.dividir_agrupado_estratificado(classes, grupos, {"treino": 0.8, "validacao": 0.1, "teste": 0.15}, 42)


def test_verificar_split_detecta_vazamento_e_classes_ausentes():
    base = dict(status="incluida", rotulo="a", sha256_pixels="p")
    m = pd.DataFrame([
        dict(base, grupo="g1", sha256="s1", sha256_pixels="p1", split="treino"),
        dict(base, grupo="g1", sha256="s2", sha256_pixels="p2", split="teste"),      # grupo cruzado
        dict(base, grupo="g2", sha256="s3", sha256_pixels="p3", split="validacao"),
        dict(base, grupo="g3", sha256="s3", sha256_pixels="p4", split="treino"),     # SHA cruzado
        dict(base, grupo="g4", sha256="s5", sha256_pixels="p5", split="", status="excluida"),
        dict(base, grupo="g5", sha256="s6", sha256_pixels="p6", split="teste", status="isolada"),
    ])
    problemas = " | ".join(ds.verificar_split(m, ["a", "b"]))
    assert "'grupo'" in problemas and "'sha256'" in problemas
    assert "excluídas ou isoladas com conjunto" in problemas
    assert "sem as classes ['b']" in problemas


def test_verificar_split_rejeita_chaves_nulas():
    """Regressão (A08): três incluídas com grupo e hashes nulos eram aceitas e devolviam []."""
    m = pd.DataFrame([
        dict(status="incluida", rotulo="a", grupo=None, sha256=None, sha256_pixels=None, split=s)
        for s in ("treino", "validacao", "teste")
    ])
    problemas = " | ".join(ds.verificar_split(m, ["a"]))
    for coluna in ("grupo", "sha256", "sha256_pixels"):
        assert f"3 imagens incluídas sem '{coluna}'" in problemas
    vazias = m.assign(grupo="", sha256=" ", sha256_pixels="")
    assert len(ds.verificar_split(vazias, ["a"])) >= 3
    assert "colunas ausentes" in ds.verificar_split(m.drop(columns=["grupo"]), ["a"])[0]


def test_verificar_pares_juntos():
    m = pd.DataFrame([
        dict(caminho="p1", grupo="G1", status="incluida", split="treino"),
        dict(caminho="p2", grupo="G1", status="incluida", split="treino"),
        dict(caminho="p3", grupo="G2", status="incluida", split="teste"),
        dict(caminho="p4", grupo="G2", status="excluida", split=""),
        dict(caminho="p5", grupo="G3", status="incluida", split="validacao"),
        dict(caminho="p6", grupo="G3", status="incluida", split="teste"),     # manifesto inconsistente
    ])
    pares = pd.DataFrame({"caminho_a": ["p1", "p3", "p1", "p5", "p1"], "caminho_b": ["p2", "p4", "p3", "p6", "zz"]})
    problemas = ds.verificar_pares_juntos(m, pares)
    assert len(problemas) == 3
    assert any("grupos diferentes: p1" in p for p in problemas)
    assert any("conjuntos diferentes: p5" in p for p in problemas)
    assert any("fora do manifesto" in p for p in problemas)


def test_reconciliar_split_nunca_move_imagens_para_o_teste():
    """D-037: grupos fundidos vão para o primeiro conjunto (treino → validação → teste) de seus membros."""
    anterior = pd.Series(["treino", "teste", "validacao", "teste", "teste", "validacao", "treino", ""])
    grupos = pd.Series(["A", "A", "B", "B", "C", "D", "D", "E"])
    incluida = pd.Series([True] * 7 + [False])
    novo = ds.reconciliar_split(anterior, grupos, incluida)
    assert novo.tolist() == ["treino", "treino", "validacao", "validacao", "teste", "treino", "treino", ""]
    assert not ((novo == "teste") & (anterior != "teste")).any(), "nenhuma imagem pode entrar no teste"
    with pytest.raises(ValueError, match="nenhum membro com conjunto anterior"):
        ds.reconciliar_split(pd.Series(["", ""]), pd.Series(["X", "X"]), pd.Series([True, True]))


def test_revisar_manifesto_une_pares_adjudicados_e_isola_conflitos():
    """Regressão (A01): um par adjudicado que atravessava treino/teste termina no mesmo grupo e conjunto;
    uma nova ligação entre rótulos diferentes isola o grupo inteiro; nada entra no teste."""
    linhas = []
    for n, (rot, split) in enumerate([("a", "treino"), ("a", "teste"), ("b", "validacao"), ("a", "validacao"),
                                      ("b", "treino"), ("b", "teste"), ("a", "teste"), ("b", "validacao"),
                                      ("a", "treino"), ("b", "teste"), ("a", "validacao")]):
        linhas.append(dict(caminho=f"x/{n:02d}.jpg", rotulo=rot, sha256=f"s{n}", sha256_pixels=f"p{n}", grupo=f"G{n:04d}",
                           tamanho_grupo="1", status="incluida", motivo="", duplicata_de="", split=split))
    v1 = pd.DataFrame(linhas)
    ligacoes = pd.DataFrame({"caminho_a": ["x/00.jpg", "x/02.jpg"], "caminho_b": ["x/01.jpg", "x/03.jpg"]})
    v2 = ds.revisar_manifesto(v1, ligacoes, ["a", "b"]).set_index("caminho")
    assert v2.loc["x/00.jpg", "grupo"] == v2.loc["x/01.jpg", "grupo"]
    assert v2.loc[["x/00.jpg", "x/01.jpg"], "split"].tolist() == ["treino", "treino"]
    assert v2.loc[["x/02.jpg", "x/03.jpg"], "status"].tolist() == ["isolada", "isolada"]
    assert (v2.loc[["x/02.jpg", "x/03.jpg"], "split"] == "").all()
    assert not ((v2["split"] == "teste") & (v1.set_index("caminho")["split"] != "teste")).any()
    assert ds.verificar_pares_juntos(v2.reset_index(), ligacoes.iloc[:1]) == []
    with pytest.raises(ValueError, match="fora do manifesto"):
        ds.revisar_manifesto(v1, pd.DataFrame({"caminho_a": ["x/00.jpg"], "caminho_b": ["y.jpg"]}), ["a", "b"])


# --------------------------------------------------------------------------- manifesto real
COLUNAS_MANIFESTO = {
    "file_id", "caminho", "rotulo_original", "rotulo", "bytes", "sha256", "sha256_pixels", "phash_d4",
    "formato", "modo", "largura", "altura", "grupo", "tamanho_grupo", "status", "motivo", "duplicata_de", "split",
}


def test_manifesto_versionado_integro_e_consistente():
    cfg = ds.ler_config()
    caminho = RAIZ / cfg["dados"]["caminhos"]["manifesto"]
    assert caminho.exists(), "o manifesto congelado é artefato obrigatório da entrega (não pode ser pulado)"
    m = pd.read_csv(caminho, dtype=str, keep_default_na=False)

    assert COLUNAS_MANIFESTO <= set(m.columns)
    assert ds.sha256_arquivo(caminho) == cfg["dados"]["manifesto_sha256"], "manifesto alterado sem atualizar o registro"
    assert b"\r\n" not in caminho.read_bytes()
    # Contagem: uma linha por arquivo do subconjunto, igual aos metadados verificados.
    fonte = cfg["dados"]["fonte"]
    assert len(m) == fonte["total_arquivos_subconjunto"]
    assert m["file_id"].is_unique and m["caminho"].is_unique
    assert m["rotulo_original"].value_counts().to_dict() == fonte["contagens_esperadas"]
    assert (m["rotulo"] == m["rotulo_original"].map(cfg["classes"]["mapeamento_original"])).all()
    assert m["sha256"].str.fullmatch(r"[0-9a-f]{64}").all()
    # Exclusões são lógicas e justificadas; a divisão respeita grupos e duplicatas.
    assert (m.loc[m["status"] != "incluida", "motivo"] != "").all()
    assert ds.verificar_split(m, cfg["classes"]["ordem"]) == []


def test_historico_preserva_manifestos_anteriores_byte_a_byte():
    for versao in ds.ler_config()["dados"]["historico_manifestos"].values():
        assert ds.sha256_arquivo(RAIZ / versao["arquivo"]) == versao["sha256"]


def _sha_csv(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()


def test_manifesto_oficial_cmais_reproduzivel_e_protegido():
    """D-041: a divisão oficial (v2, opção C+) é regenerada byte a byte só de artefatos versionados: v1 + ligações
    da v1 + vereditos da revisão v2 (opção C) + as ligações preventivas R157 e R194. Regressões de A01/A02: nenhum
    par ligado fica separado; nenhuma imagem de treino ou validação entra no teste."""
    cfg = ds.ler_config()
    v2, ligacoes = ds.manifesto_aprovado(cfg)
    assert _sha_csv(v2) == cfg["dados"]["manifesto_sha256"] == ds.sha256_arquivo(RAIZ / cfg["dados"]["caminhos"]["manifesto"])
    assert ds.verificar_split(v2, cfg["classes"]["ordem"]) == [] and ds.verificar_pares_juntos(v2, ligacoes) == []
    v1 = pd.read_csv(RAIZ / cfg["dados"]["historico_manifestos"]["v1"]["arquivo"], dtype=str, keep_default_na=False)
    c = pd.read_csv(RAIZ / cfg["dados"]["historico_manifestos"]["v2_opcao_c"]["arquivo"], dtype=str, keep_default_na=False)
    for anterior in (v1, c):
        assert not ((v2["split"] == "teste") & (anterior["split"] != "teste")).any(), "imagem nova no teste"
        assert (v2["status"] == anterior["status"]).all() and (v2["rotulo"] == anterior["rotulo"]).all()
    inc = v2[v2["status"] == "incluida"]
    esperado = {"anthracnose": (1226, 252, 247), "gummosis": (271, 63, 58), "healthy": (982, 205, 178),
                "leaf_miner": (973, 203, 201), "red_rust": (1165, 260, 256)}
    obtido = pd.crosstab(inc["rotulo"], inc["split"])[list(ds.SPLITS)]
    assert {r: tuple(int(x) for x in obtido.loc[r]) for r in obtido.index} == esperado
    # C → C+: só os grupos de teste de R157 e R194 vão para o treino, inteiros
    m = v2.set_index("caminho")
    adj = pd.read_csv(RAIZ / cfg["auditoria"]["revisao_ligacoes"]["arquivos"]["adjudicacao"], dtype=str,
                      keep_default_na=False).set_index("id")
    for rid in ("R157", "R194"):
        a, b = adj.loc[rid, ["caminho_a", "caminho_b"]]
        assert adj.loc[rid, "veredito_agente"] == "inconclusivo" and m.loc[a, "grupo"] == m.loc[b, "grupo"]
        assert m.loc[a, "split"] == m.loc[b, "split"] == "treino"
    mudaram = sorted(v2.loc[v2["split"] != c["split"], "caminho"])
    assert mudaram == ["healthy/healthy331_.jpg", "healthy/healthy332_.jpg", "healthy/healthy549_.jpg", "healthy/healthy550_.jpg"]
    adjudicadas = ligacoes[ligacoes["tipo"].str.startswith("adjudicado")]
    cruzavam = {(a, b) for a, b in zip(adjudicadas["caminho_a"], adjudicadas["caminho_b"])
                if v1.set_index("caminho").loc[a, "split"] != v1.set_index("caminho").loc[b, "split"]}
    assert {("leaf miner/leaf miner1256_.jpg", "leaf miner/leaf miner1257_.jpg"),
            ("healthy/healthy1233_.jpg", "healthy/healthy1234_.jpg")} <= cruzavam


def test_opcao_c_historica_reproduzida_sem_ligacoes_preventivas():
    """A proposta C de 25/11 (nunca oficial) continua reproduzível: mesma construção, sem R157/R194."""
    import copy

    cfg = copy.deepcopy(ds.ler_config())
    cfg["auditoria"]["revisao_ligacoes"]["ligacoes_preventivas"] = []
    c, _ = ds.manifesto_aprovado(cfg)
    assert _sha_csv(c) == cfg["dados"]["historico_manifestos"]["v2_opcao_c"]["sha256"]


def test_pares_sequenciais_mesma_pasta_e_delta():
    a = ["x/x10_.jpg", "x/x10_.jpg", "x/x10_.jpg", "x/x10_.jpg", "x/sem_numero.jpg"]
    b = ["x/x12_.jpg", "x/x13_.jpg", "y/y11_.jpg", "x/x9.jpg", "x/x1_.jpg"]
    assert ds.pares_sequenciais(a, b).tolist() == [True, False, False, True, False]


def test_ligacoes_revisadas_usam_veredito_humano_e_preventivas():
    lig_v1 = pd.DataFrame({"caminho_a": ["x/x1_.jpg"], "caminho_b": ["x/x2_.jpg"], "tipo": ["sequencial_delta1"]})
    inspecao = pd.DataFrame([  # Fase 2: um par já revisto na v2 (ignorado) e um não revisto
        dict(caminho_a="x/x5_.jpg", caminho_b="x/x6_.jpg", rotulo_a="x", rotulo_b="x", veredito="incerto"),
        dict(caminho_a="x/x7_.jpg", caminho_b="x/x30_.jpg", rotulo_a="x", rotulo_b="x", veredito="mesma_origem"),
    ])
    adj = pd.DataFrame([
        dict(id="R1", caminho_a="x/x5_.jpg", caminho_b="x/x6_.jpg", rotulo_a="x", rotulo_b="x",
             veredito_agente="inconclusivo", veredito_humano="distintas", sequencial="True"),
        dict(id="R2", caminho_a="x/x8_.jpg", caminho_b="x/x40_.jpg", rotulo_a="x", rotulo_b="x",
             veredito_agente="inconclusivo", veredito_humano="", sequencial="False"),
    ])
    lig = ds.ligacoes_revisadas(lig_v1, inspecao, adj, "ligar_sequenciais", preventivas={"R2"})
    assert dict(zip(zip(lig.caminho_a, lig.caminho_b), lig.tipo)) == {
        ("x/x1_.jpg", "x/x2_.jpg"): "sequencial_delta1",
        ("x/x7_.jpg", "x/x30_.jpg"): "adjudicado_mesma_cena",          # Fase 2 não revista: veredito original
        ("x/x8_.jpg", "x/x40_.jpg"): "adjudicado_inconclusivo_preventivo",
    }, "o veredito humano 'distintas' prevalece sobre o inconclusivo sequencial do agente"
    with pytest.raises(ValueError, match="não confere"):
        ds.ligacoes_revisadas(lig_v1, inspecao, adj.assign(sequencial=["False", "False"]), "ligar_sequenciais")


def test_lista_de_exposicao_visual_congelada_e_contida_no_teste():
    """D-042: a lista de imagens de teste exibidas (EDA, auditorias de Opus e Codex) está congelada pelo SHA-256 e
    todas estão no teste oficial; serve só à análise de sensibilidade, nunca à seleção de modelos."""
    cfg = ds.ler_config()
    exp = cfg["avaliacao"]["exposicao_visual"]
    assert ds.sha256_arquivo(RAIZ / exp["arquivo"]) == exp["sha256"]
    lista = pd.read_csv(RAIZ / exp["arquivo"], dtype=str, keep_default_na=False)
    m = pd.read_csv(RAIZ / cfg["dados"]["caminhos"]["manifesto"], dtype=str, keep_default_na=False).set_index("caminho")
    assert len(lista) == exp["imagens"] and lista["caminho"].is_unique
    assert (m.loc[lista["caminho"], "split"] == "teste").all()
    assert (lista["fontes"] != "").all()


# --------------------------------------------------------------------------- pré-processamento (D-040)
def _jpeg(caminho: pathlib.Path, largura: int, altura: int, semente: int) -> pathlib.Path:
    """JPEG sintético sem pixels escuros, com uma "lesão" vermelha na faixa da borda esquerda."""
    from PIL import Image

    rng = np.random.default_rng(semente)
    yy, xx = np.mgrid[0:altura, 0:largura]
    rgb = np.stack([60 + 120 * xx / largura, 90 + 120 * yy / altura, np.full(xx.shape, 120.0)], axis=-1)
    rgb += rng.normal(0, 8, rgb.shape)
    rgb[:, : max(2, largura // 15)] = (230, 40, 40)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(rgb, 30, 250).astype(np.uint8)).save(caminho, quality=95)
    return caminho


def test_carregar_imagem_redimensiona_sem_recorte_nem_preenchimento(tmp_path):
    """D-040: mesma política para qualquer proporção; a lesão periférica sobrevive e não surgem faixas."""
    for largura, altura in ((400, 400), (300, 200), (191, 333)):
        img = ds.carregar_imagem(str(_jpeg(tmp_path / f"{largura}x{altura}.jpg", largura, altura, 1)), 64).numpy()
        assert img.shape == (64, 64, 3) and img.dtype == np.uint8
        assert img.min() >= 15, "preenchimento criaria faixas escuras"
        borda = img[:, :2].astype(int)
        assert (borda[..., 0] > 150).all() and (borda[..., 1] < 110).all(), "lesão da borda foi recortada"
    caminho = str(tmp_path / "300x200.jpg")
    assert np.array_equal(ds.carregar_imagem(caminho, 64).numpy(), ds.carregar_imagem(caminho, 64).numpy())


def _manifesto_sintetico(tmp_path, casos):
    linhas = []
    for n, (rotulo, split, status) in enumerate(casos):
        relativo = f"{rotulo}/img{n}.jpg"
        _jpeg(tmp_path / relativo, 260 + 20 * n, 220, n)
        linhas.append({"caminho": relativo, "rotulo": rotulo, "split": split if status == "incluida" else "",
                       "status": status, "bytes": str((tmp_path / relativo).stat().st_size),
                       "sha256": ds.sha256_arquivo(tmp_path / relativo)})
    return pd.DataFrame(linhas)


CASOS = [("a", "validacao", "incluida"), ("b", "validacao", "incluida"), ("a", "validacao", "excluida"),
         ("b", "treino", "incluida"), ("a", "treino", "incluida"), ("b", "treino", "incluida"), ("a", "teste", "incluida")]


def test_criar_dataset_usa_a_mesma_leitura_da_inferencia(tmp_path):
    """Consistência treino/inferência: cada elemento do tf.data é `carregar_imagem` do mesmo arquivo, em float32
    com pixels em [0, 255], e o rótulo é o índice inteiro da classe (entropia cruzada esparsa)."""
    classes = ["a", "b"]
    manifesto = _manifesto_sintetico(tmp_path, CASOS)
    for cache in (True, False):
        val = list(ds.criar_dataset(manifesto, "validacao", classes, 32, 8, 42, tmp_path, cache=cache)
                   .unbatch().as_numpy_iterator())
        esperadas = manifesto[(manifesto["status"] == "incluida") & (manifesto["split"] == "validacao")]
        assert len(val) == len(esperadas) == 2, "só imagens incluídas do conjunto pedido"
        for (imagem, rotulo), linha in zip(val, esperadas.itertuples()):
            assert imagem.dtype == np.float32 and imagem.min() >= 0 and imagem.max() <= 255
            assert np.array_equal(imagem, ds.carregar_imagem(str(tmp_path / linha.caminho), 32).numpy())
            assert int(rotulo) == classes.index(linha.rotulo)

    def ordem():
        dados = ds.criar_dataset(manifesto, "treino", classes, 32, 8, 42, tmp_path)
        return [int(r) for _, r in dados.unbatch().as_numpy_iterator()]

    assert ordem() == ordem(), "embaralhamento do treino reprodutível com a semente"
    with pytest.raises(ValueError, match="rótulos fora"):
        ds.criar_dataset(manifesto, "treino", ["a"], 32, 8, 42, tmp_path)
    (tmp_path / "b" / "img3.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="ausentes"):
        ds.criar_dataset(manifesto, "treino", classes, 32, 8, 42, tmp_path)


def test_teste_trancado_ate_a_avaliacao_final(tmp_path):
    """R-07: o conjunto de teste não é aberto sem liberação explícita (nenhuma predição no teste antes da hora)."""
    manifesto = _manifesto_sintetico(tmp_path, CASOS)
    with pytest.raises(PermissionError, match="avaliação final"):
        ds.criar_dataset(manifesto, "teste", ["a", "b"], 32, 8, 42, tmp_path)
    liberado = ds.criar_dataset(manifesto, "teste", ["a", "b"], 32, 8, 42, tmp_path, liberar_teste=True)
    assert len(list(liberado.unbatch().as_numpy_iterator())) == 1
    assert ds.ler_config()["avaliacao"]["teste_liberado"] is False, "o teste continua trancado no protocolo"


def test_pesos_de_classe_vem_so_do_treino(tmp_path):
    manifesto = _manifesto_sintetico(tmp_path, CASOS + [("b", "treino", "incluida")])
    pesos = ds.pesos_de_classe(manifesto, ["a", "b"])
    # treino: 1 "a" e 3 "b" → n/(k·n_c) = 4/(2·1) e 4/(2·3); validação e teste não entram
    assert pesos == pytest.approx({0: 2.0, 1: 4 / 6})
    with pytest.raises(ValueError, match="sem imagens"):
        ds.pesos_de_classe(manifesto, ["a", "b", "c"])


def test_verificar_imagens_detecta_ausente_alterada_e_tamanho(tmp_path):
    manifesto = _manifesto_sintetico(tmp_path, CASOS)
    assert ds.verificar_imagens(manifesto, tmp_path).empty
    (tmp_path / "b" / "img1.jpg").unlink()
    alterada = tmp_path / "b" / "img3.jpg"
    conteudo = bytearray(alterada.read_bytes()); conteudo[-3] ^= 0xFF; alterada.write_bytes(bytes(conteudo))
    with open(tmp_path / "a" / "img4.jpg", "ab") as f:
        f.write(b"x")
    problemas = dict(zip(*ds.verificar_imagens(manifesto, tmp_path).T.values))
    assert problemas == {"b/img1.jpg": "ausente", "b/img3.jpg": "sha256", "a/img4.jpg": "tamanho"}
    assert "a/img2.jpg" not in problemas, "excluídas não são exigidas"


def test_simetria_d4_gera_as_oito_simetrias_so_no_treino():
    """Augmentation do M2 e dos M3 (D-043): as 8 simetrias do quadrado, com frequências parecidas, pixels preservados
    exatamente e nenhum efeito fora do treino. Regressão: o RandomFlip("horizontal_and_vertical") do Keras 3.13.2
    usa um sorteio só para os dois eixos e não cobre as 8."""
    import keras

    x = np.arange(4 * 4 * 3, dtype="float32").reshape(1, 4, 4, 3)
    camada = ds.SimetriaD4Aleatoria(seed=7)
    assert np.array_equal(keras.ops.convert_to_numpy(camada(x, training=False)), x)
    lote = np.repeat(x, 800, axis=0)
    saidas = keras.ops.convert_to_numpy(camada(lote, training=True))
    simetrias = {np.rot90(m, k).tobytes() for m in (x[0], x[0][:, ::-1]) for k in range(4)}
    vistas = {s.tobytes() for s in saidas}
    assert len(simetrias) == 8 and vistas == simetrias, "exatamente as 8 simetrias do quadrado, sem interpolação"
    contagem = {v: sum(s.tobytes() == v for s in saidas) for v in vistas}
    assert min(contagem.values()) > 60, "todas as simetrias aparecem com frequência parecida (esperado: 100)"
    flip = keras.layers.RandomFlip("horizontal_and_vertical", seed=7)
    assert len({s.tobytes() for s in keras.ops.convert_to_numpy(flip(lote, training=True))}) == 2
    with pytest.raises(ValueError, match="quadrada"):
        ds.SimetriaD4Aleatoria()(np.zeros((1, 4, 6, 3), dtype="float32"))
    clone = keras.layers.deserialize(keras.layers.serialize(camada))
    assert type(clone).__name__ == "SimetriaD4Aleatoria" and clone.seed == 7


@pytest.mark.parametrize("arquitetura", ["EfficientNetV2S", "ConvNeXtTiny"])
def test_backbones_normalizam_internamente_pixels_0_255(arquitetura):
    """D-040/D-043: as implementações oficiais trazem a normalização (o modelo recebe [0, 255]), e
    `preprocess_input` não altera a entrada; normalizar antes seria normalizar duas vezes."""
    import keras

    construtor = getattr(keras.applications, arquitetura)
    modulo = {"EfficientNetV2S": keras.applications.efficientnet_v2, "ConvNeXtTiny": keras.applications.convnext}[arquitetura]
    x = np.linspace(0, 255, 2 * 32 * 32 * 3, dtype="float32").reshape(2, 32, 32, 3)
    assert np.array_equal(modulo.preprocess_input(x.copy()), x)
    base = construtor(include_top=False, weights=None, input_shape=(64, 64, 3), pooling="avg", include_preprocessing=True)
    primeira = base.layers[1]
    if arquitetura == "EfficientNetV2S":
        assert isinstance(primeira, keras.layers.Rescaling)
        assert primeira.scale == pytest.approx(1 / 128) and primeira.offset == pytest.approx(-1)   # [0, 255] → [-1, 1)
    else:
        assert isinstance(primeira, keras.layers.Normalization)
        media = np.asarray(primeira.mean).ravel()
        assert np.allclose(media, [0.485 * 255, 0.456 * 255, 0.406 * 255])   # média do ImageNet na escala 0–255
    keras.backend.clear_session()
