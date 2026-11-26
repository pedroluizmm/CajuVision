"""Testes de src/evaluation.py: definição do F1-macro e disponibilidade para os callbacks (D-039)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

keras = pytest.importorskip("keras")
from src import evaluation as ev  # noqa: E402


def _probabilidades(rotulos_previstos: np.ndarray, n: int, rng) -> np.ndarray:
    p = rng.random((len(rotulos_previstos), n)) * 0.5
    p[np.arange(len(rotulos_previstos)), rotulos_previstos] = 1.0
    return p / p.sum(axis=1, keepdims=True)


def test_f1_macro_acumula_todos_os_lotes_e_zera_classe_nunca_prevista():
    rng = np.random.default_rng(42)
    verdadeiro = rng.integers(0, 5, 300)
    previsto = np.where(rng.random(300) < 0.6, verdadeiro, rng.integers(0, 4, 300))
    previsto[previsto == 4] = 3                       # a classe 4 nunca é prevista
    esperado = ev.f1_macro(verdadeiro, previsto, 5)
    metrica = ev.F1Macro(5)
    for ini in range(0, 300, 32):                     # lotes de 32; o último tem 12
        metrica.update_state(np.eye(5)[verdadeiro[ini:ini + 32]], _probabilidades(previsto[ini:ini + 32], 5, rng))
    assert abs(float(metrica.result()) - esperado) < 1e-6
    media_lotes = np.mean([ev.f1_macro(verdadeiro[i:i + 32], previsto[i:i + 32], 5) for i in range(0, 300, 32)])
    assert abs(media_lotes - esperado) > 1e-3, "o caso de teste deve distinguir a média de lotes"
    metrica.reset_state()
    metrica.update_state(verdadeiro, _probabilidades(previsto, 5, rng))   # rótulos inteiros
    assert abs(float(metrica.result()) - esperado) < 1e-6


def test_f1_macro_usa_argmax_em_saida_degenerada():
    """Probabilidades uniformes: argmax = classe 0 para todos (o F1Score do Keras marcaria as 5 classes)."""
    verdadeiro = np.repeat(np.arange(5), [30, 10, 20, 25, 15])
    metrica = ev.F1Macro(5)
    metrica.update_state(np.eye(5)[verdadeiro], np.full((100, 5), 0.2))
    assert abs(float(metrica.result()) - ev.f1_macro(verdadeiro, np.zeros(100, int), 5)) < 1e-6


def test_f1_macro_compativel_com_xla_e_identico_ao_scikit_learn():
    """Regressão do benchmark em GPU (26/11): com jit_compile=True (o padrão "auto" do Keras em GPU), a versão com
    bincount falhava com "DenseBincount ... must be a compile-time constant". Agora o treino compila com XLA e o
    F1-macro da validação continua igual ao do scikit-learn, nos dois modos de compilação."""
    from src import dataset as ds

    rng = np.random.default_rng(3)
    x = rng.uniform(0, 255, (40, 8, 8, 3)).astype("float32")
    y = rng.integers(0, 5, 40)
    for jit in (True, False):
        keras.utils.set_random_seed(7)
        modelo = keras.Sequential([keras.Input((8, 8, 3)), ds.SimetriaD4Aleatoria(seed=1), keras.layers.Rescaling(1 / 255),
                                   keras.layers.Conv2D(4, 3, padding="same", activation="relu"), keras.layers.Flatten(),
                                   keras.layers.Dense(5, activation="softmax")])
        modelo.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=[ev.F1Macro(5)], jit_compile=jit)
        assert modelo.jit_compile is jit
        h = modelo.fit(x, y, validation_data=(x, y), epochs=2, batch_size=16, verbose=0)
        previsto = modelo.predict(x, verbose=0).argmax(1)
        assert h.history[ev.MONITOR_F1][-1] == pytest.approx(ev.f1_macro(y, previsto, 5), abs=1e-6), f"jit_compile={jit}"


def test_f1_macro_dentro_de_funcao_xla_com_rotulos_one_hot_e_inteiros():
    import tensorflow as tf

    rng = np.random.default_rng(4)
    y = rng.integers(0, 5, 70)
    p = rng.random((70, 5)).astype("float32")
    esperado = ev.f1_macro(y, p.argmax(1), 5)
    for rotulos in (y.astype("int32"), np.eye(5, dtype="float32")[y]):
        metrica = ev.F1Macro(5)

        @tf.function(jit_compile=True)
        def atualizar(a, b):
            metrica.update_state(a, b)

        for inicio in range(0, 70, 32):   # lotes de tamanhos diferentes, como o último lote de uma época
            atualizar(rotulos[inicio:inicio + 32], p[inicio:inicio + 32])
        assert float(metrica.result()) == pytest.approx(esperado, abs=1e-6)


def test_bootstrap_diferenca_f1_reamostra_grupos_e_detecta_diferenca_real():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    grupos = np.repeat(np.arange(100), 3)                      # 100 grupos de 3 imagens
    ruim = np.where(rng.random(300) < 0.5, rng.integers(0, 3, 300), y)
    igual = ev.bootstrap_diferenca_f1(y, y, y, grupos, 3, reamostragens=300)
    assert igual["diferenca"] == 0 and igual["ic_inferior"] == igual["ic_superior"] == 0 and igual["grupos"] == 100
    r = ev.bootstrap_diferenca_f1(y, y, ruim, grupos, 3, reamostragens=500)
    assert r["diferenca"] == pytest.approx(1 - ev.f1_macro(y, ruim, 3)) and r["ic_inferior"] > 0
    assert r == ev.bootstrap_diferenca_f1(y, y, ruim, grupos, 3, reamostragens=500), "reprodutível com a semente"
    with pytest.raises(ValueError):
        ev.bootstrap_diferenca_f1(y, y, ruim[:-1], grupos, 3)


def test_metricas_por_classe_incluem_classe_nunca_prevista():
    m = ev.metricas_por_classe([0, 0, 1, 2], [0, 0, 0, 0], ["a", "b", "c"])
    assert m["recall"].tolist() == [1.0, 0.0, 0.0] and m["suporte"].tolist() == [2, 1, 1]


def test_val_f1_macro_disponivel_para_checkpoint_e_early_stopping(tmp_path):
    """O monitor existe em toda época antes dos callbacks; o checkpoint salvo é o de maior F1 da validação."""
    keras.utils.set_random_seed(42)
    rng = np.random.default_rng(0)
    centros = rng.normal(0, 1, (5, 8))

    def amostras(n):
        y = rng.integers(0, 5, n)
        return (centros[y] + rng.normal(0, 1.2, (n, 8))).astype("float32"), np.eye(5, dtype="float32")[y]

    (xt, yt), (xv, yv) = amostras(400), amostras(150)
    modelo = keras.Sequential([keras.Input((8,)), keras.layers.Dense(5, activation="softmax")])
    modelo.compile(optimizer=keras.optimizers.Adam(0.05), loss="categorical_crossentropy", metrics=[ev.F1Macro(5)])
    destino = tmp_path / "melhor.keras"
    callbacks = [keras.callbacks.ModelCheckpoint(destino, monitor=ev.MONITOR_F1, mode="max", save_best_only=True),
                 keras.callbacks.EarlyStopping(monitor=ev.MONITOR_F1, mode="max", patience=2)]
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        historico = modelo.fit(xt, yt, validation_data=(xv, yv), epochs=12, batch_size=32,
                               callbacks=callbacks, verbose=0)
    assert not [a for a in avisos if ev.MONITOR_F1 in str(a.message)], "monitor ausente para algum callback"
    h = historico.history
    assert len(h[ev.MONITOR_F1]) == len(h["val_loss"]) == len(h["loss"]) >= 1
    melhor = keras.models.load_model(destino)
    f1_checkpoint = ev.f1_macro(yv.argmax(1), melhor.predict(xv, verbose=0).argmax(1), 5)
    assert abs(f1_checkpoint - max(h[ev.MONITOR_F1])) < 1e-6
