"""Métricas de avaliação do CajuVision (AGENTS.md §8; docs/METHODOLOGY.md D-039).

F1-macro: média simples do F1 das cinco classes, calculada sobre **todas** as predições do conjunto
(nunca a média de lotes). A classe prevista é o argmax. Divisão por zero vale 0: uma classe sem acertos
tem F1 0, inclusive quando nunca é prevista. Duas implementações da mesma definição:
- `F1Macro`: métrica Keras que acumula a matriz de confusão. Entra no `compile`, então o Keras a
  calcula na validação **antes** de chamar os callbacks; `val_f1_macro` já está nos logs quando
  `ModelCheckpoint` e `EarlyStopping` o consultam.
- `f1_macro`: scikit-learn, para os números reportados.
O `F1Score` embutido no Keras não foi usado: com `threshold=None`, ele marca como positivas todas as
classes empatadas no máximo, em vez de aplicar o argmax. Com saídas uniformes, daria 0,33 em vez de 0,08
(METHODOLOGY §4.5).
"""

from __future__ import annotations

import keras
from keras import ops

NOME_F1 = "f1_macro"
MONITOR_F1 = "val_" + NOME_F1   # chave nos logs do Keras usada pelos callbacks (modo "max")


def f1_macro(y_verdadeiro, y_previsto, n_classes: int) -> float:
    """F1-macro de rótulos inteiros (scikit-learn), com todas as `n_classes` e `zero_division=0`."""
    from sklearn.metrics import f1_score

    return float(f1_score(y_verdadeiro, y_previsto, labels=list(range(n_classes)), average="macro",
                          zero_division=0.0))


@keras.saving.register_keras_serializable(package="cajuvision")
class F1Macro(keras.metrics.Metric):
    """F1-macro acumulado sobre todos os lotes de uma época ou avaliação (definição do módulo).

    Aceita rótulos one-hot ou inteiros. `sample_weight` é ignorado: a métrica nunca é ponderada,
    nem quando o treino usa pesos de classe.
    """

    def __init__(self, n_classes: int = 5, name: str = NOME_F1, **kwargs):
        super().__init__(name=name, **kwargs)
        self.n_classes = int(n_classes)
        self._direction = "up"
        self.matriz = self.add_variable(shape=(self.n_classes, self.n_classes), initializer="zeros",
                                        dtype="float32", name="matriz_confusao")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true, y_pred = ops.convert_to_tensor(y_true), ops.convert_to_tensor(y_pred)
        previsto = ops.reshape(ops.argmax(y_pred, axis=-1), (-1,))
        if len(y_true.shape) == len(y_pred.shape) and y_true.shape[-1] == self.n_classes:
            verdadeiro = ops.reshape(ops.argmax(y_true, axis=-1), (-1,))
        else:
            verdadeiro = ops.reshape(y_true, (-1,))
        # Matriz de confusão do lote como one-hot(real)ᵀ · one-hot(previsto): todos os formatos são fixos (k × k), o
        # que funciona com e sem XLA. A versão anterior usava `bincount`, cujo tamanho de saída depende dos dados e
        # que o XLA rejeita ("must be a compile-time constant"): falhou no benchmark em GPU de 26/11/2026. As contagens
        # são exatas em float32 (inteiros muito abaixo de 2^24).
        real = ops.one_hot(ops.cast(verdadeiro, "int32"), self.n_classes, dtype="float32")
        prev = ops.one_hot(ops.cast(previsto, "int32"), self.n_classes, dtype="float32")
        self.matriz.assign_add(ops.matmul(ops.transpose(real), prev))

    def result(self):
        acertos = ops.diagonal(self.matriz)
        falsos_positivos = ops.sum(self.matriz, axis=0) - acertos
        falsos_negativos = ops.sum(self.matriz, axis=1) - acertos
        denominador = 2.0 * acertos + falsos_positivos + falsos_negativos
        f1 = ops.where(denominador > 0, 2.0 * acertos / ops.maximum(denominador, 1.0), 0.0)
        return ops.mean(f1)

    def reset_state(self):
        self.matriz.assign(ops.zeros((self.n_classes, self.n_classes), dtype="float32"))

    def get_config(self):
        return {**super().get_config(), "n_classes": self.n_classes}


# --------------------------------------------------------------------------- seleção entre modelos (validação)
def metricas_por_classe(y_verdadeiro, y_previsto, classes: list[str]):
    """Precisão, recall, F1 e suporte por classe (scikit-learn, todas as classes, divisão por zero = 0)."""
    import pandas as pd
    from sklearn.metrics import precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(y_verdadeiro, y_previsto, labels=list(range(len(classes))),
                                                 zero_division=0.0)
    return pd.DataFrame({"classe": classes, "precisao": p, "recall": r, "f1": f, "suporte": s})


def _f1_macro_de_matrizes(matrizes):
    """F1-macro de um lote de matrizes de confusão (…, k, k), com divisão por zero = 0."""
    import numpy as np

    acertos = np.diagonal(matrizes, axis1=-2, axis2=-1)
    denominador = 2 * acertos + (matrizes.sum(axis=-2) - acertos) + (matrizes.sum(axis=-1) - acertos)
    f1 = np.divide(2 * acertos, denominador, out=np.zeros_like(denominador, dtype=float), where=denominador > 0)
    return f1.mean(axis=-1)


def bootstrap_diferenca_f1(y_verdadeiro, previsto_a, previsto_b, grupos, n_classes: int, reamostragens: int = 2000,
                           semente: int = 42, nivel: float = 0.95) -> dict:
    """Diferença pareada de F1-macro (A − B) **na validação**, com intervalo por bootstrap de **grupos** (R-05).

    Os dois modelos são avaliados nas mesmas imagens. Cada réplica sorteia grupos com reposição, e um grupo leva
    todas as suas imagens, porque imagens do mesmo grupo não são independentes. Devolve a diferença observada e o
    intervalo percentil. Ferramenta de seleção entre modelos (D-045): nunca é aplicada ao teste antes da abertura única.
    """
    import numpy as np

    y, a, b = (np.asarray(v, dtype=int) for v in (y_verdadeiro, previsto_a, previsto_b))
    grupos = np.asarray(grupos)
    if not len(y) == len(a) == len(b) == len(grupos):
        raise ValueError("entradas com tamanhos diferentes")
    _, indice_grupo = np.unique(grupos, return_inverse=True)
    n_grupos, k = int(indice_grupo.max()) + 1, int(n_classes)
    # matriz de confusão de cada grupo, para cada modelo: (G, k, k)
    conf = np.zeros((2, n_grupos, k, k))
    for m, previsto in enumerate((a, b)):
        np.add.at(conf[m], (indice_grupo, y, previsto), 1)
    observada = float(_f1_macro_de_matrizes(conf.sum(axis=1))[0] - _f1_macro_de_matrizes(conf.sum(axis=1))[1])
    rng = np.random.default_rng(semente)
    pesos = np.stack([np.bincount(rng.integers(0, n_grupos, n_grupos), minlength=n_grupos) for _ in range(reamostragens)])
    replicas = np.einsum("rg,mgij->mrij", pesos, conf)               # (2, R, k, k)
    diferencas = _f1_macro_de_matrizes(replicas[0]) - _f1_macro_de_matrizes(replicas[1])
    alfa = (1 - nivel) / 2
    return {"diferenca": observada, "ic_inferior": float(np.quantile(diferencas, alfa)),
            "ic_superior": float(np.quantile(diferencas, 1 - alfa)), "reamostragens": int(reamostragens),
            "grupos": n_grupos, "nivel": nivel}
