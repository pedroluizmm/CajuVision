"""Predição e contrato de saída do CajuVision (AGENTS.md §8).

A saída é uma **classificação experimental para apoio à triagem**: não é diagnóstico agronômico nem recomendação de
tratamento. O escore softmax não é probabilidade calibrada de acerto (METHODOLOGY.md R-04).

Contrato:
- entrada: caminhos de imagens JPEG/PNG; cada uma passa por `dataset.carregar_imagem` na resolução do modelo, a
  mesma função do treino (D-040), e entra no modelo como float32 com pixels em [0, 255];
- metadados do modelo (`modelos/<id>.json`): pelo menos `id_modelo`, `classes` (ordem de saída), `rotulos_pt`,
  `resolucao` e `manifesto_sha256`;
- saída: uma linha por imagem com a classe de maior escore, o rótulo em português, os escores das cinco classes
  (somam 1) e o aviso de uso.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

AVISO = ("Classificação experimental para apoio à triagem; não é diagnóstico agronômico nem recomendação de "
         "tratamento. O escore não é probabilidade calibrada de acerto.")
CAMPOS_OBRIGATORIOS = ("id_modelo", "classes", "rotulos_pt", "resolucao", "manifesto_sha256")


def validar_metadados(metadados: dict) -> None:
    faltam = [c for c in CAMPOS_OBRIGATORIOS if c not in metadados]
    if faltam:
        raise ValueError(f"metadados do modelo sem os campos {faltam}")
    if sorted(metadados["rotulos_pt"]) != sorted(metadados["classes"]):
        raise ValueError("rotulos_pt deve ter exatamente as classes do modelo")
    if int(metadados["resolucao"]) <= 0:
        raise ValueError("resolução inválida")


def validar_contrato(modelo, metadados: dict) -> None:
    """Entrada (None, lado, lado, 3) e saída (None, n_classes) coerentes com os metadados."""
    validar_metadados(metadados)
    lado, n = int(metadados["resolucao"]), len(metadados["classes"])
    entrada, saida = tuple(modelo.input_shape), tuple(modelo.output_shape)
    if entrada[1:] != (lado, lado, 3):
        raise ValueError(f"entrada do modelo {entrada} difere da resolução dos metadados ({lado})")
    if saida[1:] != (n,):
        raise ValueError(f"saída do modelo {saida} difere do número de classes ({n})")


def carregar_modelo(caminho_modelo, caminho_metadados):
    """Carrega o `.keras` (sem compilar) e os metadados, registrando antes as camadas e métricas próprias."""
    import keras

    from . import dataset as ds
    from . import evaluation  # noqa: F401  (registra F1Macro)

    ds.SimetriaD4Aleatoria  # noqa: B018  (registra a camada de aumento de dados)
    metadados = json.loads(pathlib.Path(caminho_metadados).read_text(encoding="utf-8"))
    modelo = keras.models.load_model(caminho_modelo, compile=False)
    validar_contrato(modelo, metadados)
    return modelo, metadados


def prever(modelo, metadados: dict, caminhos, lote: int = 32) -> pd.DataFrame:
    """Classe prevista e escores para cada imagem, no contrato descrito no módulo."""
    from . import dataset as ds

    validar_contrato(modelo, metadados)
    lado, classes, rotulos = int(metadados["resolucao"]), list(metadados["classes"]), metadados["rotulos_pt"]
    caminhos = [str(c) for c in caminhos]
    escores = []
    for inicio in range(0, len(caminhos), lote):
        bloco = np.stack([ds.carregar_imagem(c, lado).numpy() for c in caminhos[inicio:inicio + lote]]).astype("float32")
        escores.append(np.asarray(modelo.predict(bloco, verbose=0), dtype="float64"))
    escores = np.concatenate(escores) if escores else np.zeros((0, len(classes)))
    if len(escores) and not np.allclose(escores.sum(axis=1), 1.0, atol=1e-3):
        raise ValueError("a saída do modelo não é uma distribuição softmax (as linhas não somam 1)")
    prevista = escores.argmax(axis=1) if len(escores) else np.zeros(0, dtype=int)
    saida = pd.DataFrame({
        "caminho": caminhos,
        "classe_prevista": [classes[k] for k in prevista],
        "rotulo_pt": [rotulos[classes[k]] for k in prevista],
        "escore_classe_prevista": escores[np.arange(len(escores)), prevista] if len(escores) else [],
    })
    for k, c in enumerate(classes):
        saida[f"escore_{c}"] = escores[:, k] if len(escores) else []
    saida["id_modelo"] = metadados["id_modelo"]
    saida["aviso"] = AVISO
    return saida
