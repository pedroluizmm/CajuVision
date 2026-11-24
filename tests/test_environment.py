"""Verificações da fundação do CajuVision (Fase 1).

Executar a partir da raiz do repositório:
    python -m pytest -v
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import pathlib
import re
import shutil
import subprocess
import sys

import pytest
import yaml

RAIZ = pathlib.Path(__file__).resolve().parents[1]

# SHA-256 do plano original no início do projeto (docs/METHODOLOGY.md §3). O PDF nunca deve mudar.
SHA256_PDF_PLANO = "54c086315618faeec523853aacc44e8e1340195071020ad49e26afe6b1b386b2"

# Pastas do subconjunto raw de caju, verificadas na API pública do Mendeley (docs/REFERENCES.md R01).
PASTAS_ORIGINAIS_CCMT = {"anthracnose", "gumosis", "healthy", "leaf miner", "red rust"}


def _versoes_fixadas(arquivo: pathlib.Path) -> dict[str, str]:
    """Lê as linhas `pacote==versão` de um arquivo de requisitos (ignora comentários e includes)."""
    fixadas = {}
    for linha in arquivo.read_text(encoding="utf-8").splitlines():
        linha = linha.split("#", 1)[0].strip()
        if m := re.fullmatch(r"([A-Za-z0-9_.\-]+)==(\S+)", linha):
            fixadas[m.group(1)] = m.group(2)
    return fixadas


def test_versao_do_python_documentada():
    assert sys.version_info[:2] == (3, 13), (
        f"O ambiente documentado usa Python 3.13 (local e Colab 2026.10); encontrado {sys.version.split()[0]}"
    )


def test_dependencias_fixadas_estao_instaladas_nas_versoes_exatas():
    fixadas = _versoes_fixadas(RAIZ / "requirements.txt")
    assert len(fixadas) >= 9, "requirements.txt deveria fixar as dependências principais com '=='"
    problemas = {}
    for pacote, esperada in fixadas.items():
        try:
            instalada = md.version(pacote)
        except md.PackageNotFoundError:
            instalada = "AUSENTE"
        if instalada != esperada:
            problemas[pacote] = f"esperada {esperada}, instalada {instalada}"
    assert not problemas, f"Ambiente diverge de requirements.txt: {problemas}"


def test_tensorflow_keras_executam_cnn_minima():
    import keras
    import numpy as np

    keras.utils.set_random_seed(0)
    modelo = keras.Sequential(
        [
            keras.Input(shape=(32, 32, 3)),
            keras.layers.Conv2D(4, 3, activation="relu"),
            keras.layers.MaxPooling2D(),
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dense(5, activation="softmax"),
        ]
    )
    lote = np.random.default_rng(0).random((2, 32, 32, 3), dtype=np.float32)
    saida = modelo.predict(lote, verbose=0)

    assert keras.config.backend() == "tensorflow"
    assert saida.shape == (2, 5)
    assert np.allclose(saida.sum(axis=1), 1.0, atol=1e-5)


def test_config_consistente_com_a_fonte_verificada():
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))

    classes = cfg["classes"]["ordem"]
    assert len(classes) == len(set(classes)) == 5
    assert classes == sorted(classes), "a ordem canônica das classes deve ser alfabética"

    mapeamento = cfg["classes"]["mapeamento_original"]
    assert set(mapeamento) == PASTAS_ORIGINAIS_CCMT
    assert sorted(mapeamento.values()) == classes
    assert set(cfg["classes"]["rotulos_pt"]) == set(classes)

    fonte = cfg["dados"]["fonte"]
    assert set(fonte["contagens_esperadas"]) == PASTAS_ORIGINAIS_CCMT
    assert sum(fonte["contagens_esperadas"].values()) == fonte["total_arquivos_subconjunto"] == 6549
    assert re.fullmatch(r"[0-9a-f]{64}", fonte["digest_listagem_canonica"])

    split = cfg["dados"]["split"]
    assert all(0 < split[k] < 1 for k in ("treino", "validacao", "teste"))
    assert split["treino"] + split["validacao"] + split["teste"] == pytest.approx(1.0)

    assert isinstance(cfg["semente"], int)


def test_pdf_do_plano_original_intacto():
    pdf = RAIZ / "CajuVision_Plano_de_Projeto.pdf"
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == SHA256_PDF_PLANO


@pytest.mark.skipif(
    shutil.which("git") is None or not (RAIZ / ".git").exists(),
    reason="Git indisponível ou repositório não inicializado",
)
def test_gitignore_protege_material_local_e_preserva_versionados():
    def ignorado(caminho: str) -> bool:
        r = subprocess.run(["git", "check-ignore", "-q", "--no-index", caminho], cwd=RAIZ)
        assert r.returncode in (0, 1), f"git check-ignore falhou para {caminho} (código {r.returncode})"
        return r.returncode == 0

    devem_ser_ignorados = [
        "referencias/artigos/qualquer.pdf",
        "referencias/projetos/cadi-ai/README.md",
        "dados/brutos/anthracnose/x.jpg",
        "dados/brutos/leaf miner/leaf miner1_.jpg",
        "dados/cache/x.npy",
        "dados/cache/verificacao_split_oficial/treino/a/x.JPG",
        "modelos/m1_baseline.keras",
        ".venv/Lib/site-packages/x.py",
        ".claude/settings.local.json",
    ]
    devem_ser_versionados = [
        "dados/manifest.csv",
        "modelos/m1_baseline.json",
        "resultados/metricas.csv",
        "resultados/auditoria/aquisicao.csv",
        "resultados/graficos/distribuicao_classes.png",
        "src/dataset.py",
        "src/audit.py",
        "tests/test_audit.py",
        "docs/REFERENCES.md",
        "config.yaml",
        "CajuVision.ipynb",
        "CajuVision_Plano_de_Projeto.pdf",
        ".gitattributes",
    ]
    assert [c for c in devem_ser_ignorados if not ignorado(c)] == []
    assert [c for c in devem_ser_versionados if ignorado(c)] == []


@pytest.mark.skipif(
    shutil.which("git") is None or not (RAIZ / ".git").exists(),
    reason="Git indisponível ou repositório não inicializado",
)
def test_gitattributes_normaliza_lf_e_preserva_binarios():
    def atributos(caminho: str) -> str:
        r = subprocess.run(["git", "check-attr", "text", "eol", "--", caminho], cwd=RAIZ,
                           capture_output=True, text=True, check=True)
        return r.stdout

    for texto in ("dados/manifest.csv", "src/dataset.py", "CajuVision.ipynb", "config.yaml"):
        assert "eol: lf" in atributos(texto), f"{texto} deveria ser extraído com LF"
    for binario in ("CajuVision_Plano_de_Projeto.pdf", "resultados/graficos/x.png", "dados/brutos/a/x.jpg"):
        assert "text: unset" in atributos(binario), f"{binario} deveria ser tratado como binário"
