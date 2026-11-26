"""Testes de src/inference.py — contrato de saída, recarga do modelo e mesmo pré-processamento do treino."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from src import dataset as ds
from src import inference

CLASSES = ["a", "b", "c"]
ROTULOS = {"a": "A", "b": "B", "c": "C"}


def _modelo(lado=16):
    import keras

    entrada = keras.Input((lado, lado, 3))
    x = ds.SimetriaD4Aleatoria(seed=1)(entrada)            # camada própria: precisa estar registrada para recarregar
    x = keras.layers.Rescaling(1 / 255)(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    saida = keras.layers.Dense(len(CLASSES), activation="softmax", dtype="float32")(x)
    return keras.Model(entrada, saida)


def test_contrato_recarga_e_mesmo_preprocessamento(tmp_path):
    modelo = _modelo()
    modelo.save(tmp_path / "m.keras")
    metadados = {"id_modelo": "teste", "classes": CLASSES, "rotulos_pt": ROTULOS, "resolucao": 16, "manifesto_sha256": "0" * 64}
    (tmp_path / "m.json").write_text(json.dumps(metadados), encoding="utf-8")
    caminhos = []
    for n in range(3):
        caminho = tmp_path / f"i{n}.jpg"
        Image.fromarray(np.full((40 + 10 * n, 30, 3), 40 * n + 20, dtype=np.uint8)).save(caminho)
        caminhos.append(caminho)
    carregado, meta = inference.carregar_modelo(tmp_path / "m.keras", tmp_path / "m.json")
    saida = inference.prever(carregado, meta, caminhos)
    assert list(saida.columns[:4]) == ["caminho", "classe_prevista", "rotulo_pt", "escore_classe_prevista"]
    escores = saida[[f"escore_{c}" for c in CLASSES]].to_numpy()
    assert np.allclose(escores.sum(axis=1), 1) and set(saida["classe_prevista"]) <= set(CLASSES)
    assert (saida["aviso"] == inference.AVISO).all() and "não é diagnóstico" in inference.AVISO
    entradas = np.stack([ds.carregar_imagem(str(c), 16).numpy() for c in caminhos]).astype("float32")
    assert np.allclose(escores, modelo.predict(entradas, verbose=0), atol=1e-6), "recarga idêntica; mesma leitura do treino"


def test_contrato_rejeita_metadados_incoerentes(tmp_path):
    modelo = _modelo()
    base = {"id_modelo": "t", "classes": CLASSES, "rotulos_pt": ROTULOS, "resolucao": 16, "manifesto_sha256": "0" * 64}
    for alteracao, mensagem in (({"resolucao": 32}, "resolução"), ({"classes": ["a", "b"], "rotulos_pt": {"a": "A", "b": "B"}}, "classes"),
                                ({"rotulos_pt": {"a": "A"}}, "rotulos_pt")):
        with pytest.raises(ValueError, match=mensagem):
            inference.validar_contrato(modelo, {**base, **alteracao})
    with pytest.raises(ValueError, match="campos"):
        inference.validar_metadados({"id_modelo": "t"})
