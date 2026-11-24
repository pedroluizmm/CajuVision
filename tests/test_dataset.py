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


def test_salvar_csv_usa_finais_de_linha_lf(tmp_path):
    caminho = tmp_path / "x.csv"
    sha = ds.salvar_csv(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}), caminho)
    assert b"\r\n" not in caminho.read_bytes() and sha == ds.sha256_arquivo(caminho)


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


# --------------------------------------------------------------------------- manifesto real
COLUNAS_MANIFESTO = {
    "file_id", "caminho", "rotulo_original", "rotulo", "bytes", "sha256", "sha256_pixels", "phash_d4",
    "formato", "modo", "largura", "altura", "grupo", "tamanho_grupo", "status", "motivo", "duplicata_de", "split",
}


@pytest.mark.skipif(not (RAIZ / "dados" / "manifest.csv").exists(), reason="manifesto ainda não gerado")
def test_manifesto_versionado_integro_e_consistente():
    cfg = ds.ler_config()
    caminho = RAIZ / cfg["dados"]["caminhos"]["manifesto"]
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
