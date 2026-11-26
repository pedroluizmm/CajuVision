"""Infraestrutura de execução do CajuVision: ambiente, pacotes para o Colab, persistência, retomada e custo.

A construção, a compilação e o treinamento das CNNs ficam visíveis no notebook (AGENTS.md §8; D-008).
Este módulo reúne só infraestrutura (docs/METHODOLOGY.md D-046):
- identificação do ambiente (plataforma, GPU, memória e versões);
- pacotes compactados de código e de imagens para o runtime remoto, com SHA-256 e verificação na extração;
- diretórios de execução com identificador único, que nunca sobrescrevem execuções anteriores;
- callbacks de retomada (estado do `EarlyStopping` e do `ModelCheckpoint`, que o `BackupAndRestore` não guarda)
  e de medição de custo computacional;
- execução de um notebook em kernel separado (Colab ou local), gravando as saídas a cada célula.

Linha de comando (na raiz do repositório):
    python -m src.execucao empacotar      # gera colab/pacotes/ (código + imagens + pacotes.json)
    python -m src.execucao ambiente       # imprime o ambiente detectado
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import pathlib
import platform
import secrets
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
TIPOS_EXECUCAO = ("smoke", "benchmark", "treino")
DATA_FIXA_ZIP = (1980, 1, 1, 0, 0, 0)   # carimbo fixo: o mesmo conteúdo gera o mesmo pacote (SHA-256 reprodutível)

# Arquivos do pacote de código para o runtime remoto (o que o notebook lê, mais licenças e dependências).
CONTEUDO_PACOTE_CODIGO = [
    "CajuVision.ipynb", "config.yaml", "requirements.txt", "src", "dados/manifest.csv", "docs/THIRD_PARTY_NOTICES.md",
    "resultados/graficos", "resultados/auditoria/inspecao", "resultados/auditoria/*.csv",
    "resultados/auditoria/historico/v1/diagnostico_atalhos.csv",
    "resultados/auditoria/revisao_v2/adjudicacao_pares.csv", "resultados/auditoria/revisao_v2/opcoes_manifesto_v2.csv",
    "resultados/auditoria/revisao_v2/revisao_codex_p1p2.csv", "resultados/benchmark",
]
NOMES_PACOTES = {"codigo": "CajuVision_codigo.zip", "imagens": "CajuVision_imagens.zip", "registro": "pacotes.json"}


def agora_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def sha256_arquivo(caminho, bloco: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for parte in iter(lambda: f.read(bloco), b""):
            h.update(parte)
    return h.hexdigest()


def gravar_json(caminho, dados) -> None:
    """Gravação atômica (arquivo temporário + replace): uma queda no meio nunca deixa JSON truncado."""
    caminho = pathlib.Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(caminho.name + ".tmp")
    temporario.write_text(json.dumps(dados, ensure_ascii=False, indent=1, default=_json_padrao), encoding="utf-8",
                          newline="\n")   # LF também no Windows (.gitattributes)
    os.replace(temporario, caminho)


def ler_json(caminho, padrao=None):
    caminho = pathlib.Path(caminho)
    return json.loads(caminho.read_text(encoding="utf-8")) if caminho.exists() else padrao


def _json_padrao(valor):
    try:
        import numpy as np

        if isinstance(valor, np.generic):
            return valor.item()
    except ImportError:
        pass
    if isinstance(valor, pathlib.Path):
        return str(valor)
    raise TypeError(f"valor não serializável: {type(valor)}")


def _numero(valor):
    """float JSON-compatível (None para ausente, infinito ou NaN)."""
    try:
        valor = float(valor)
    except (TypeError, ValueError):
        return None
    return valor if valor == valor and abs(valor) != float("inf") else None


# --------------------------------------------------------------------------- ambiente
def plataforma() -> str:
    """`colab`, `kaggle` ou `local`, pelas variáveis de ambiente que cada serviço define."""
    if any(v in os.environ for v in ("COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION", "COLAB_GPU")):
        return "colab"
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    return "local"


def memoria_ram() -> dict:
    """RAM total e disponível do sistema e RSS do processo atual, em MB (None se não for possível medir)."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        return {"total_mb": vm.total / 2**20, "disponivel_mb": vm.available / 2**20,
                "processo_mb": psutil.Process().memory_info().rss / 2**20}
    except ImportError:
        info = {"total_mb": None, "disponivel_mb": None, "processo_mb": None}
        if pathlib.Path("/proc/meminfo").exists():
            campos = dict(l.split(":", 1) for l in pathlib.Path("/proc/meminfo").read_text().splitlines() if ":" in l)
            info["total_mb"] = int(campos["MemTotal"].split()[0]) / 1024
            info["disponivel_mb"] = int(campos.get("MemAvailable", "0 kB").split()[0]) / 1024
            status = dict(l.split(":", 1) for l in pathlib.Path("/proc/self/status").read_text().splitlines() if ":" in l)
            info["processo_mb"] = int(status["VmRSS"].split()[0]) / 1024
        return info


def gpus_nvidia_smi() -> list[dict]:
    """Consulta o `nvidia-smi` (nome, VRAM total e usada, driver, capacidade). Lista vazia se não houver."""
    if not shutil.which("nvidia-smi"):
        return []
    campos = ["name", "memory.total", "memory.used", "driver_version", "compute_cap"]
    try:
        saida = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(campos)}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    gpus = []
    for linha in saida.strip().splitlines():
        valores = [v.strip() for v in linha.split(",")]
        if len(valores) == len(campos):
            gpus.append({"nome": valores[0], "vram_total_mb": _numero(valores[1]), "vram_usada_mb": _numero(valores[2]),
                         "driver": valores[3], "capacidade_computacional": valores[4]})
    return gpus


def informacoes_ambiente(raiz: pathlib.Path = RAIZ) -> dict:
    """Ambiente efetivo da execução: medido, nunca presumido (a GPU escolhida na interface pode não estar ativa)."""
    import numpy as np
    import tensorflow as tf
    import keras

    construcao = tf.sysconfig.get_build_info()
    gpus_tf = []
    for gpu in tf.config.list_physical_devices("GPU"):
        detalhes = tf.config.experimental.get_device_details(gpu)
        gpus_tf.append({"dispositivo": gpu.name, "nome": detalhes.get("device_name"),
                        "capacidade_computacional": detalhes.get("compute_capability")})
    disco = shutil.disk_usage(raiz)
    return {
        "registrado_em": agora_utc().isoformat(timespec="seconds"),
        "plataforma": plataforma(), "sistema": platform.platform(), "processador": platform.processor() or platform.machine(),
        "cpus_logicas": os.cpu_count(), "ram": memoria_ram(),
        "disco": {"total_gb": disco.total / 2**30, "livre_gb": disco.free / 2**30, "caminho": str(raiz)},
        "python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__, "numpy": np.__version__,
        "cuda_compilado": construcao.get("cuda_version"), "cudnn_compilado": construcao.get("cudnn_version"),
        "gpus_tensorflow": gpus_tf, "gpus_nvidia_smi": gpus_nvidia_smi(),
        "politica_precisao": keras.mixed_precision.global_policy().name,
    }


def memoria_gpu() -> dict | None:
    """Memória da GPU 0 alocada pelo TensorFlow (atual e pico desde o último `reiniciar_pico_gpu`), em MB."""
    import tensorflow as tf

    if not tf.config.list_physical_devices("GPU"):
        return None
    info = tf.config.experimental.get_memory_info("GPU:0")
    return {"atual_mb": info["current"] / 2**20, "pico_mb": info["peak"] / 2**20}


def reiniciar_pico_gpu() -> None:
    import tensorflow as tf

    if tf.config.list_physical_devices("GPU"):
        tf.config.experimental.reset_memory_stats("GPU:0")


def liberar_memoria() -> None:
    """Entre modelos: descarta o grafo Keras e coleta lixo (o TensorFlow mantém o pool da GPU reservado)."""
    import gc

    import keras

    keras.backend.clear_session()
    gc.collect()


# --------------------------------------------------------------------------- execuções
def novo_id_execucao(tipo: str, agora: dt.datetime | None = None) -> str:
    """Identificador único e legível: `<tipo>_<AAAAMMDDTHHMMSSZ>_<4 hex>`."""
    if tipo not in TIPOS_EXECUCAO:
        raise ValueError(f"tipo de execução inválido: {tipo!r} (use {TIPOS_EXECUCAO})")
    agora = agora or agora_utc()
    return f"{tipo}_{agora.strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(2)}"


def abrir_execucao(base, tipo: str, id_existente: str | None = None) -> tuple[str, pathlib.Path]:
    """Cria a pasta de uma execução nova ou reabre uma existente para retomada. Nunca reaproveita outra execução.

    - sem `id_existente`: cria `<base>/<id novo>`; falha se já existir (sem sobrescrita silenciosa);
    - com `id_existente`: a pasta precisa existir e o tipo precisa coincidir. Um checkpoint de benchmark
      nunca vira ponto de partida de um treino definitivo.
    """
    base = pathlib.Path(base)
    if id_existente:
        if not id_existente.startswith(tipo + "_"):
            raise ValueError(f"a execução {id_existente!r} não é do tipo {tipo!r}")
        pasta = base / id_existente
        if not pasta.is_dir():
            raise FileNotFoundError(f"execução para retomar não encontrada: {pasta}")
        return id_existente, pasta
    id_novo = novo_id_execucao(tipo)
    pasta = base / id_novo
    pasta.mkdir(parents=True, exist_ok=False)
    return id_novo, pasta


def zerar_epoca_inicial(modelo) -> None:
    """Chame antes de cada `fit` de uma nova fase no mesmo objeto de modelo.

    No Keras 3.13.2, o `BackupAndRestore` grava a época retomada em `modelo._initial_epoch`, e o `fit` usa
    `self._initial_epoch or initial_epoch`; o atributo só é zerado no construtor. Depois de uma fase retomada, o
    `fit` seguinte (ex.: o fine-tuning) começaria na época da fase anterior e poderia não treinar nada. Achado do
    smoke test de 26/11/2026; o `BackupAndRestore` da nova fase volta a definir o atributo se houver backup dela.
    """
    if hasattr(modelo, "_initial_epoch"):
        modelo._initial_epoch = None


def historico_sem_repeticoes(caminho_csv):
    """Lê o CSVLogger de uma fase. Se a sessão caiu e uma época foi refeita, fica a última linha de cada época."""
    import pandas as pd

    caminho_csv = pathlib.Path(caminho_csv)
    if not caminho_csv.exists() or caminho_csv.stat().st_size == 0:
        return pd.DataFrame()
    historico = pd.read_csv(caminho_csv)
    return historico.drop_duplicates("epoch", keep="last").sort_values("epoch").reset_index(drop=True)


# --------------------------------------------------------------------------- callbacks
def _callbacks():
    import keras

    class EstadoDosCallbacks(keras.callbacks.Callback):
        """Persiste o que o `BackupAndRestore` não guarda: o estado do `EarlyStopping` (espera, melhor valor e
        época) e o melhor valor do `ModelCheckpoint`. Assim a retomada não reinicia a paciência nem deixa um
        checkpoint pior sobrescrever o melhor. Também marca a fase como concluída no fim do `fit`.

        Ordem nos callbacks: depois de `ModelCheckpoint` e `EarlyStopping` (para ler o estado já atualizado
        na época) e antes de `BackupAndRestore`.
        """

        def __init__(self, caminho, parada, checkpoint, descricao: dict | None = None):
            super().__init__()
            self.caminho = pathlib.Path(caminho)
            self.parada, self.checkpoint = parada, checkpoint
            self.estado = ler_json(self.caminho, {}) or {}
            self.estado.setdefault("descricao", descricao or {})
            self.estado.setdefault("retomadas", 0)
            self.retomou = False

        def on_train_begin(self, logs=None):
            if "epocas_concluidas" in self.estado:   # há estado de uma sessão anterior
                p = self.estado["parada"]
                self.parada.wait, self.parada.best_epoch = int(p["espera"]), int(p["melhor_epoca"])
                if p["melhor"] is not None:
                    self.parada.best = float(p["melhor"])
                if self.estado["checkpoint_melhor"] is not None:
                    self.checkpoint.best = float(self.estado["checkpoint_melhor"])
                self.estado["retomadas"] += 1
                self.retomou = True
            self.estado["concluida"] = False
            gravar_json(self.caminho, self.estado)

        def on_epoch_end(self, epoch, logs=None):
            self.estado.update({
                "epocas_concluidas": epoch + 1,
                "parada": {"espera": int(self.parada.wait), "melhor": _numero(self.parada.best),
                           "melhor_epoca": int(self.parada.best_epoch)},
                "checkpoint_melhor": _numero(self.checkpoint.best),
                "ultima_epoca": {k: _numero(v) for k, v in (logs or {}).items()},
                "atualizado_em": agora_utc().isoformat(timespec="seconds"),
            })
            gravar_json(self.caminho, self.estado)

        def on_train_end(self, logs=None):
            self.estado["concluida"] = True
            self.estado["parada_antecipada"] = bool(self.parada.stopped_epoch)
            gravar_json(self.caminho, self.estado)

    class MedidorDeCusto(keras.callbacks.Callback):
        """Custo computacional por época, **medido**: duração total, de treino e de validação; tempo até o fim do
        primeiro lote (inclui traçado e compilação na primeira época); vazão em imagens/s; RSS do processo; pico de
        VRAM alocada pelo TensorFlow na época. Acumula registros entre retomadas no mesmo arquivo JSON."""

        def __init__(self, caminho, imagens_por_epoca: int, rotulo: str = ""):
            super().__init__()
            self.caminho, self.imagens, self.rotulo = pathlib.Path(caminho), int(imagens_por_epoca), rotulo
            self.registros = ler_json(self.caminho, []) or []

        def on_epoch_begin(self, epoch, logs=None):
            reiniciar_pico_gpu()
            self.t_epoca, self.t_val, self.dur_val, self.t_lote1 = time.perf_counter(), None, None, None

        def on_train_batch_end(self, batch, logs=None):
            if self.t_lote1 is None:
                self.t_lote1 = time.perf_counter() - self.t_epoca

        def on_test_begin(self, logs=None):
            self.t_val = time.perf_counter()

        def on_test_end(self, logs=None):
            self.dur_val = time.perf_counter() - self.t_val

        def on_epoch_end(self, epoch, logs=None):
            fim = time.perf_counter()
            treino = (self.t_val or fim) - self.t_epoca
            gpu, ram = memoria_gpu(), memoria_ram()
            # Este callback é o último da lista: a duração inclui os salvamentos de checkpoint e backup da época.
            self.registros.append({
                "rotulo": self.rotulo, "epoca": epoch + 1, "duracao_s": fim - self.t_epoca, "treino_s": treino,
                "validacao_s": self.dur_val, "callbacks_e_checkpoints_s": fim - self.t_epoca - treino - (self.dur_val or 0),
                "primeiro_lote_s": self.t_lote1, "imagens_treino": self.imagens,
                "vazao_treino_img_s": self.imagens / treino if treino > 0 else None,
                "ram_processo_mb": ram["processo_mb"], "ram_disponivel_mb": ram["disponivel_mb"],
                "vram_pico_mb": gpu["pico_mb"] if gpu else None, "vram_atual_mb": gpu["atual_mb"] if gpu else None,
                "metricas": {k: _numero(v) for k, v in (logs or {}).items()},
                "registrado_em": agora_utc().isoformat(timespec="seconds"),
            })
            gravar_json(self.caminho, self.registros)

    class InterrupcaoSimulada(keras.callbacks.Callback):
        """Só para smoke tests: interrompe o `fit` no início de uma época, como uma sessão que cai."""

        def __init__(self, epoca: int):
            super().__init__()
            self.epoca = epoca

        def on_epoch_begin(self, epoch, logs=None):
            if epoch == self.epoca:
                raise ErroDeInterrupcaoSimulada(f"interrupção simulada no início da época {epoch + 1}")

    return EstadoDosCallbacks, MedidorDeCusto, InterrupcaoSimulada


class ErroDeInterrupcaoSimulada(RuntimeError):
    """Lançado por `InterrupcaoSimulada` (smoke tests da retomada)."""


def __getattr__(nome):
    # Os callbacks dependem do Keras; são definidos no primeiro acesso para manter a linha de comando leve.
    if nome in ("EstadoDosCallbacks", "MedidorDeCusto", "InterrupcaoSimulada"):
        classes = dict(zip(("EstadoDosCallbacks", "MedidorDeCusto", "InterrupcaoSimulada"), _callbacks()))
        globals().update(classes)
        return classes[nome]
    raise AttributeError(f"module {__name__!r} has no attribute {nome!r}")


# --------------------------------------------------------------------------- metadados e smoke tests
def metadados_modelo(id_modelo: str, parametros: dict, classes: list[str], rotulos_pt: dict, manifesto_sha256: str,
                     modelo, pesos_pre_treinados: dict | None = None, extra: dict | None = None) -> dict:
    """Metadados de um modelo (D-009; contrato de `src/inference.py`). Pesos `.keras` não são versionados; este JSON é."""
    import keras

    return {
        "id_modelo": id_modelo, "nome": parametros.get("nome", id_modelo), "arquitetura": parametros.get("arquitetura", "CNN própria"),
        "classes": list(classes), "rotulos_pt": {c: rotulos_pt[c] for c in classes}, "resolucao": int(parametros["resolucao"]),
        "entrada": "RGB float32 com pixels em [0, 255]; redimensionamento direto (D-040); normalização dentro do modelo",
        "parametros_totais": int(modelo.count_params()),
        "parametros_treinaveis": int(sum(int(np.prod(w.shape)) for w in modelo.trainable_weights)),
        "manifesto_sha256": manifesto_sha256, "pesos_pre_treinados": pesos_pre_treinados,
        "keras": keras.__version__, "politica_precisao": keras.mixed_precision.global_policy().name,
        "aviso": "Classificação experimental para apoio à triagem; não é diagnóstico agronômico.",
        "gerado_em": agora_utc().isoformat(timespec="seconds"), **(extra or {}),
    }


def _contar(pesos) -> int:
    return int(sum(int(np.prod(w.shape)) for w in pesos))


def verificar_modelo(id_modelo: str, construir, treinar_fase, liberar_ultimo_estagio, parametros: dict, treino, validacao,
                     amostra_validacao, dir_imagens, imagens_treino: int, pasta, classes: list[str], rotulos_pt: dict,
                     manifesto_sha256: str, epocas: int = 2) -> dict:
    """Smoke test de um modelo em CPU com amostra pequena (verificação técnica; **não** produz métricas científicas).

    Usa as funções visíveis do notebook (`construir`, `treinar_fase`, `liberar_ultimo_estagio`) e confere:
    construção e formatos; normalização única; faixa dos pixels; softmax; ordem das classes no `tf.data`; perda finita;
    atualização dos pesos treináveis e congelamento da backbone (BatchNorm incluída); callbacks; interrupção e
    retomada; fine-tuning parcial (M3); salvamento, recarga, metadados e inferência.
    """
    import keras

    from . import inference

    interrupcao = __getattr__("InterrupcaoSimulada")
    pasta = pathlib.Path(pasta) / id_modelo
    r = {"modelo": id_modelo, "resolucao": int(parametros["resolucao"])}
    t0 = time.perf_counter()
    modelo, base = construir(id_modelo)
    r["construcao_s"] = time.perf_counter() - t0
    lado = int(parametros["resolucao"])
    r["entrada_saida_ok"] = (tuple(modelo.input_shape) == (None, lado, lado, 3)
                             and tuple(modelo.output_shape) == (None, len(classes)))
    r["parametros_totais"], r["parametros_treinaveis"] = int(modelo.count_params()), _contar(modelo.trainable_weights)
    normalizacoes = [c for c in modelo.layers if isinstance(c, (keras.layers.Rescaling, keras.layers.Normalization))]
    if base is None:
        r["normalizacao_unica_ok"] = len(normalizacoes) == 1 and normalizacoes[0].scale == 1 / 255
    else:
        interna = [c for c in base.layers if isinstance(c, (keras.layers.Rescaling, keras.layers.Normalization))]
        r["normalizacao_unica_ok"] = not normalizacoes and len(interna) == 1 and base.layers[1] is interna[0]
    # ordem das classes e faixa dos pixels (a validação mantém a ordem do manifesto)
    rotulos_ds = [int(v) for _, v in validacao.unbatch().as_numpy_iterator()]
    r["ordem_classes_ok"] = rotulos_ds == [classes.index(c) for c in amostra_validacao["rotulo"]]
    x, _ = next(iter(validacao))
    x = np.asarray(x)
    r["pixels_min"], r["pixels_max"] = float(x.min()), float(x.max())
    r["faixa_0_255_ok"] = x.dtype == np.float32 and 0 <= x.min() and x.max() <= 255 and x.max() > 1
    p = np.asarray(modelo.predict(x, verbose=0), dtype="float64")
    r["softmax_ok"] = bool(np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1, atol=1e-3))
    # treino com interrupção simulada (depois da 1ª época) e retomada em uma instância nova
    fase = parametros.get("fase_unica") or parametros["fase_extracao"]
    pasta1 = pasta / ("fase_unica" if base is None else "fase1_extracao")
    treinaveis0 = [np.array(w) for w in modelo.trainable_weights]
    congelados0 = [np.array(w) for w in base.weights] if base is not None else []
    try:
        treinar_fase(modelo, pasta1, treino, validacao, epocas, fase["taxa"], fase["paciencia"], imagens_treino,
                     extras=[interrupcao(1)])
        r["interrupcao_simulada"] = False
    except ErroDeInterrupcaoSimulada:
        r["interrupcao_simulada"] = True
    passos_1a_epoca = int(modelo.optimizer.iterations)
    r["pesos_treinaveis_mudaram_ok"] = any(not np.array_equal(a, np.array(b))
                                           for a, b in zip(treinaveis0, modelo.trainable_weights))
    if base is not None:   # backbone congelada, inclusive médias móveis da BatchNorm (training=False)
        r["backbone_congelada_ok"] = all(np.array_equal(a, np.array(b)) for a, b in zip(congelados0, base.weights))
    liberar_memoria()
    modelo, base = construir(id_modelo)
    estado = treinar_fase(modelo, pasta1, treino, validacao, epocas, fase["taxa"], fase["paciencia"], imagens_treino)
    historico = historico_sem_repeticoes(pasta1 / "historico.csv")
    r["retomada_ok"] = bool(r["interrupcao_simulada"] and estado["concluida"] and estado["retomadas"] == 1
                            and historico["epoch"].tolist() == list(range(epocas))
                            and int(modelo.optimizer.iterations) == epocas * passos_1a_epoca)
    r["perda_finita_ok"] = bool(np.isfinite(historico[["loss", "val_loss"]].to_numpy()).all())
    r["val_f1_macro_registrado"] = "val_f1_macro" in historico.columns
    r["checkpoint_ok"] = (pasta1 / "melhor.weights.h5").is_file() and (pasta1 / "custo.json").is_file()
    melhor = pasta1 / "melhor.weights.h5"
    if base is not None:   # fase 2: fine-tuning parcial a partir do melhor da fase 1
        modelo.load_weights(melhor)
        ajuste = parametros["fase_ajuste"]
        liberar_ultimo_estagio(base, ajuste["primeira_camada"])
        r["parametros_treinaveis_ajuste"] = _contar(modelo.trainable_weights)
        r["batchnorm_congelada_ok"] = all(not c.trainable for c in base.layers if isinstance(c, keras.layers.BatchNormalization))
        inicio = next(k for k, c in enumerate(base.layers) if c.name.startswith(ajuste["primeira_camada"]))
        antes = {c.name: [np.array(w) for w in c.weights] for c in base.layers if c.weights}
        pasta2 = pasta / "fase2_ajuste"
        estado2 = treinar_fase(modelo, pasta2, treino, validacao, 1, ajuste["taxa"], ajuste["paciencia"], imagens_treino,
                               melhor_anterior=estado["checkpoint_melhor"])
        mudou = {c.name: any(not np.array_equal(a, np.array(b)) for a, b in zip(antes[c.name], c.weights))
                 for c in base.layers if c.weights}
        posicao = {c.name: k for k, c in enumerate(base.layers)}
        bn = {c.name for c in base.layers if isinstance(c, keras.layers.BatchNormalization)}
        r["ajuste_so_ultimo_estagio_ok"] = (not any(m for n, m in mudou.items() if posicao[n] < inicio)
                                            and any(m for n, m in mudou.items() if posicao[n] >= inicio and n not in bn)
                                            and not any(mudou[n] for n in bn))
        r["ajuste_concluido"] = bool(estado2["concluida"])
        if (pasta2 / "melhor.weights.h5").is_file():
            melhor = pasta2 / "melhor.weights.h5"
    # salvamento, recarga, metadados e inferência (imagens de validação; o teste nunca é usado)
    modelo.load_weights(melhor)
    t0 = time.perf_counter()
    modelo.save(pasta / "modelo_smoke.keras")
    r["salvamento_keras_s"], r["arquivo_keras_mb"] = time.perf_counter() - t0, (pasta / "modelo_smoke.keras").stat().st_size / 2**20
    gravar_json(pasta / "modelo_smoke.json", metadados_modelo(id_modelo, parametros, classes, rotulos_pt, manifesto_sha256,
                                                              modelo, extra={"execucao": "smoke"}))
    caminhos = [str(pathlib.Path(dir_imagens) / c) for c in amostra_validacao["caminho"].head(4)]
    entradas = np.stack([np.asarray(x[k]) for k in range(len(caminhos))])
    esperado = np.asarray(modelo.predict(entradas, verbose=0), dtype="float64")
    recarregado, meta = inference.carregar_modelo(pasta / "modelo_smoke.keras", pasta / "modelo_smoke.json")
    previsto = inference.prever(recarregado, meta, caminhos)
    escores = previsto[[f"escore_{c}" for c in classes]].to_numpy()
    r["recarga_e_inferencia_ok"] = bool(np.allclose(escores, esperado, atol=1e-4) and len(previsto) == len(caminhos))
    r["ram_processo_mb"] = memoria_ram()["processo_mb"]
    del recarregado
    liberar_memoria()
    r["aprovado"] = all(v for k, v in r.items() if k.endswith("_ok"))
    return r


# --------------------------------------------------------------------------- benchmark: consolidação
def resumir_custo_fase(registros: list[dict], lote: int, imagens_por_epoca_completa: int, epocas_max: int,
                       passos_medidos: int | None = None) -> dict:
    """Resume os registros do `MedidorDeCusto` de uma fase. Campos `medido_*` vêm das épocas executadas;
    `estimado_*` extrapolam para o treino definitivo (limite superior: todas as épocas máximas, sem parada antecipada).

    - fase completa (M1/M2 e extração de características dos M3): época 1 (inclui leitura das imagens, cache e
      compilação) e média das épocas seguintes;
    - fase com `passos_medidos` (fine-tuning curto dos M3): tempo por passo estável, sem o primeiro lote
      (compilação), extrapolado para uma época completa, mais a validação medida.
    """
    if not registros:
        return {}
    r1 = registros[0]
    vram = [r["vram_pico_mb"] for r in registros if r.get("vram_pico_mb") is not None]
    ram = [r["ram_processo_mb"] for r in registros if r.get("ram_processo_mb") is not None]
    validacoes = [r["validacao_s"] for r in registros if r["validacao_s"] is not None]
    salvamentos = [r["callbacks_e_checkpoints_s"] for r in registros if r.get("callbacks_e_checkpoints_s") is not None]
    resumo = {"medido_epocas": len(registros), "medido_epoca1_s": r1["duracao_s"], "medido_primeiro_lote_s": r1["primeiro_lote_s"],
              "medido_validacao_s": float(np.mean(validacoes)) if validacoes else None,
              "medido_checkpoints_por_epoca_s": float(np.mean(salvamentos)) if salvamentos else None,
              "medido_vram_pico_mb": max(vram) if vram else None, "medido_ram_processo_max_mb": max(ram) if ram else None}
    passos_epoca = int(np.ceil(imagens_por_epoca_completa / lote))
    if passos_medidos:
        estavel = (r1["treino_s"] - r1["primeiro_lote_s"]) / max(1, passos_medidos - 1)
        resumo.update(medido_passos=passos_medidos, medido_passo_s=estavel, medido_vazao_img_s=lote / estavel,
                      estimado_epoca_s=estavel * passos_epoca + (resumo["medido_validacao_s"] or 0))
        resumo["estimado_total_s"] = r1["primeiro_lote_s"] + epocas_max * resumo["estimado_epoca_s"]
    else:
        seguintes = registros[1:] or registros
        resumo.update(medido_epoca_seguinte_s=float(np.mean([r["duracao_s"] for r in seguintes])),
                      medido_vazao_img_s=float(np.mean([r["vazao_treino_img_s"] for r in seguintes])))
        resumo["estimado_total_s"] = r1["duracao_s"] + (epocas_max - 1) * resumo["medido_epoca_seguinte_s"]
    return resumo


# --------------------------------------------------------------------------- pacotes para o runtime remoto
def _membros_codigo(raiz: pathlib.Path) -> list[pathlib.Path]:
    arquivos = set()
    for item in CONTEUDO_PACOTE_CODIGO:
        for caminho in (sorted(raiz.glob(item)) if any(c in item for c in "*?[") else [raiz / item]):
            if caminho.is_dir():
                arquivos.update(p for p in caminho.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
            elif caminho.is_file():
                arquivos.add(caminho)
    return sorted(arquivos)


def _zip_deterministico(destino: pathlib.Path, membros: list[tuple[str, pathlib.Path]], comprimir: bool) -> None:
    with zipfile.ZipFile(destino, "x") as z:
        for nome, origem in sorted(membros):
            info = zipfile.ZipInfo(nome, date_time=DATA_FIXA_ZIP)
            info.compress_type = zipfile.ZIP_DEFLATED if comprimir else zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            with open(origem, "rb") as f:
                z.writestr(info, f.read())


def verificar_pacote_imagens(caminho_zip, manifesto) -> list[str]:
    """Confere um `CajuVision_imagens.zip` contra o manifesto: exatamente as imagens incluídas, cada uma com o tamanho
    e o SHA-256 do manifesto. Devolve a lista de problemas (vazia se íntegro)."""
    incluidas = manifesto[manifesto["status"] == "incluida"].set_index("caminho")
    esperados = {f"dados/brutos/{c}" for c in incluidas.index}
    problemas = []
    with zipfile.ZipFile(caminho_zip) as z:
        nomes = set(z.namelist())
        problemas += [f"ausente: {n}" for n in sorted(esperados - nomes)[:10]]
        problemas += [f"inesperado: {n}" for n in sorted(nomes - esperados)[:10]]
        for nome in sorted(nomes & esperados):
            linha = incluidas.loc[nome[len("dados/brutos/"):]]
            dados = z.read(nome)
            if len(dados) != int(linha["bytes"]) or hashlib.sha256(dados).hexdigest() != linha["sha256"]:
                problemas.append(f"conteúdo divergente: {nome}")
    return problemas


def criar_pacotes(manifesto, dir_brutos, destino, raiz: pathlib.Path = RAIZ, reaproveitar_imagens: bool = False) -> dict:
    """Gera os pacotes do runtime remoto em `destino`:
    - `CajuVision_codigo.zip`: notebook, configuração, `src/`, manifesto oficial e artefatos que o notebook lê
      (comprimido);
    - `CajuVision_imagens.zip`: só as imagens **incluídas** do manifesto, em `dados/brutos/<pasta>/<arquivo>`, sem
      compressão (JPEG já é comprimido). Cada imagem é conferida contra o manifesto antes de entrar;
    - `pacotes.json`: tamanho e SHA-256 de cada pacote, SHA-256 do manifesto e procedência (commit e alterações
      locais).
    Membros em ordem fixa e com data fixa: o mesmo conteúdo gera os mesmos SHA-256. Não inclui `referencias/`,
    imagens excluídas ou isoladas, históricos de manifesto, testes nem documentos internos.

    Nada é sobrescrito: sem `reaproveitar_imagens`, a pasta precisa estar vazia. Com `reaproveitar_imagens=True`
    (atualização só do código), o `CajuVision_imagens.zip` já presente é conferido membro a membro contra o manifesto
    e mantido; o código e o `pacotes.json` anteriores vão para `anteriores/<carimbo>/`.
    """
    from . import dataset as ds

    destino = pathlib.Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    caminhos = {k: destino / v for k, v in NOMES_PACOTES.items()}
    if reaproveitar_imagens:
        if not caminhos["imagens"].is_file():
            raise FileNotFoundError(f"não há {NOMES_PACOTES['imagens']} em {destino} para reaproveitar")
        problemas = verificar_pacote_imagens(caminhos["imagens"], manifesto)
        if problemas:
            raise ValueError(f"o pacote de imagens existente não confere com o manifesto: {problemas[:5]}")
        antigos = [p for p in (caminhos["codigo"], caminhos["registro"], destino / "celula_colab.py") if p.exists()]
        if antigos:
            anterior = ler_json(caminhos["registro"], {}) or {}
            carimbo = (anterior.get("criado_em") or agora_utc().isoformat()).replace(":", "").replace("-", "")[:15] + "Z"
            pasta_antiga = destino / "anteriores" / carimbo
            pasta_antiga.mkdir(parents=True, exist_ok=False)
            for p in antigos:
                shutil.move(str(p), str(pasta_antiga / p.name))
        outros = [p.name for p in destino.iterdir() if p.name not in (NOMES_PACOTES["imagens"], "anteriores")]
        if outros:
            raise FileExistsError(f"arquivos inesperados em {destino}: {outros}")
    else:
        if any(destino.iterdir()):
            raise FileExistsError(f"a pasta de destino não está vazia (pacotes anteriores nunca são sobrescritos): {destino}")
        problemas = ds.verificar_imagens(manifesto, dir_brutos)
        if len(problemas):
            raise ValueError(f"{len(problemas)} imagens não conferem com o manifesto: {problemas.head().to_dict('records')}")
        incluidas = manifesto[manifesto["status"] == "incluida"]
        imagens = [(f"dados/brutos/{c}", ds.caminho_seguro(dir_brutos, c)) for c in incluidas["caminho"]]
        _zip_deterministico(caminhos["imagens"], imagens, comprimir=False)
    codigo = [(p.relative_to(raiz).as_posix(), p) for p in _membros_codigo(raiz)]
    _zip_deterministico(caminhos["codigo"], codigo, comprimir=True)

    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(raiz), *args], capture_output=True, text=True, timeout=30).stdout.strip()
        except (subprocess.SubprocessError, OSError):
            return ""

    def membros(p):
        with zipfile.ZipFile(p) as z:
            return len(z.namelist())

    registro = {
        "criado_em": agora_utc().isoformat(timespec="seconds"),
        "manifesto_sha256": ds.sha256_arquivo(raiz / "dados" / "manifest.csv"),
        "imagens_incluidas": int((manifesto["status"] == "incluida").sum()),
        "imagens_reaproveitadas": bool(reaproveitar_imagens),
        "commit_base": git("rev-parse", "HEAD"),
        "alteracoes_nao_commitadas": len([l for l in git("status", "--porcelain").splitlines() if l.strip()]),
        "pacotes": {k: {"arquivo": p.name, "bytes": p.stat().st_size, "sha256": sha256_arquivo(p),
                        "membros": membros(p)} for k, p in caminhos.items() if k != "registro"},
        "licenca_imagens": "CCMT, Mensah et al. (2023), Mendeley Data v1, DOI 10.17632/bwh3zbpkpv.1, CC BY 4.0; "
                           "uso no projeto acadêmico, sem redistribuição pública (docs/THIRD_PARTY_NOTICES.md)",
    }
    gravar_json(caminhos["registro"], registro)
    executor = raiz / "colab" / "CajuVision_colab.ipynb"
    if executor.is_file():   # célula única para o Colab, com os SHA-256 desta geração embutidos
        texto = (_CELULA_COLAB.replace("<<CRIADO_EM>>", registro["criado_em"])
                 .replace("<<SHA_REGISTRO>>", sha256_arquivo(caminhos["registro"]))
                 .replace("<<SHA_EXECUTOR>>", sha256_arquivo(executor)))
        (destino / "celula_colab.py").write_text(texto, encoding="utf-8", newline="\n")
        registro["celula_colab"] = str(destino / "celula_colab.py")
    return registro


_CELULA_COLAB = r'''# CajuVision — atualiza os pacotes e roda o benchmark NESTA sessão do Colab (a GPU continua conectada).
# Gerada por `python -m src.execucao empacotar` em <<CRIADO_EM>>. Antes, envie para /content (painel Arquivos):
#   pacotes.json, CajuVision_codigo.zip e CajuVision_colab.ipynb (o CajuVision_imagens.zip já está lá).
import hashlib, json, os, pathlib, shutil, subprocess, sys

ESPERADO = {"pacotes.json": "<<SHA_REGISTRO>>", "CajuVision_colab.ipynb": "<<SHA_EXECUTOR>>"}
BASE = pathlib.Path("/content") if pathlib.Path("/content").is_dir() else pathlib.Path.cwd()
LUGARES = [BASE, BASE / "pacotes", BASE / "drive" / "MyDrive" / "CajuVision" / "pacotes"]


def sha256(caminho, bloco=1 << 22):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for parte in iter(lambda: f.read(bloco), b""):
            h.update(parte)
    return h.hexdigest()


def achar(padrao, sha, tamanho=None):
    """Arquivo com o SHA-256 esperado (aceita nomes como 'pacotes (1).json' criados pelo envio)."""
    for lugar in LUGARES:
        for p in sorted(lugar.glob(padrao)) if lugar.is_dir() else []:
            if p.is_file() and (tamanho is None or p.stat().st_size == tamanho) and sha256(p) == sha:
                return p
    raise FileNotFoundError(f"nenhum '{padrao}' com SHA-256 {sha[:12]}… em {[str(l) for l in LUGARES]}: envie a versão nova")


registro_p = achar("pacotes*.json", ESPERADO["pacotes.json"])
executor = achar("CajuVision_colab*.ipynb", ESPERADO["CajuVision_colab.ipynb"])
registro = json.loads(registro_p.read_text(encoding="utf-8"))
pasta = BASE / ("pacotes_" + registro["criado_em"].replace(":", "").replace("-", "")[:15])   # pasta limpa desta versão
pasta.mkdir(exist_ok=True)
for chave in ("codigo", "imagens"):
    info = registro["pacotes"][chave]
    origem = achar(info["arquivo"].replace(".zip", "*.zip"), info["sha256"], info["bytes"])
    alvo = pasta / info["arquivo"]
    if not (alvo.exists() and alvo.stat().st_size == info["bytes"] and sha256(alvo) == info["sha256"]):
        alvo.unlink(missing_ok=True)
        try:
            os.link(origem, alvo)          # sem copiar 395 MB quando está no mesmo disco
        except OSError:
            shutil.copy2(origem, alvo)
    print(f"{info['arquivo']}: SHA-256 conferido ({info['sha256'][:12]}…), origem {origem}")
shutil.copy2(registro_p, pasta / "pacotes.json")
# Drive: reaproveita a montagem existente; só pede autorização se ainda não estiver montado
if not os.path.ismount("/content/drive") and pathlib.Path("/content").is_dir():
    from google.colab import drive
    drive.mount("/content/drive")
# A GPU precisa estar livre neste kernel: o notebook roda num kernel filho
if shutil.which("nvidia-smi"):
    uso = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    if any(linha.split(",")[0].strip() == str(os.getpid()) for linha in uso.splitlines() if linha.strip()):
        raise RuntimeError("Este kernel está ocupando memória da GPU (TensorFlow usado nesta sessão). Use "
                           "'Ambiente de execução > Reiniciar sessão' (a GPU e os arquivos continuam) e rode esta célula de novo.")
PARAMETROS_CAJUVISION = {"EXECUCAO": "benchmark", "PASTA_PACOTES": str(pasta), "NOVA_EXECUCAO": True, "USAR_DRIVE": True}
for celula in json.loads(executor.read_text(encoding="utf-8"))["cells"]:
    if celula["cell_type"] == "code":
        exec(compile("".join(celula["source"]), f"{executor.name}:{celula.get('id')}", "exec"), globals())
'''


def extrair_pacote(caminho_zip, destino, sha256_esperado: str | None = None) -> int:
    """Extrai um pacote depois de conferir seu SHA-256 e recusar caminhos absolutos ou com `..`. Devolve o número
    de membros extraídos."""
    caminho_zip, destino = pathlib.Path(caminho_zip), pathlib.Path(destino)
    if sha256_esperado and sha256_arquivo(caminho_zip) != sha256_esperado:
        raise ValueError(f"SHA-256 de {caminho_zip.name} não confere com o registro: pacote corrompido ou trocado")
    with zipfile.ZipFile(caminho_zip) as z:
        nomes = z.namelist()
        for nome in nomes:
            partes = pathlib.PurePosixPath(nome).parts
            if nome.startswith(("/", "\\")) or ".." in partes or ":" in nome:
                raise ValueError(f"caminho inseguro no pacote: {nome}")
        z.extractall(destino)
    return len(nomes)


# --------------------------------------------------------------------------- execução de notebook em kernel separado
def executar_notebook(entrada, saida, cwd, ambiente: dict | None = None, tempo_max_celula: int = 6 * 3600,
                      progresso=print) -> int:
    """Executa as células de código de um `.ipynb` num kernel novo (`jupyter_client`), grava as saídas reais e salva
    o notebook **depois de cada célula** (uma queda de sessão preserva o que já rodou). Para na primeira célula com
    erro. Devolve 0 (sucesso) ou 1 (erro). `ambiente` acrescenta variáveis de ambiente ao kernel.
    """
    import queue

    from jupyter_client.manager import start_new_kernel

    entrada, saida = pathlib.Path(entrada), pathlib.Path(saida)
    nb = json.loads(entrada.read_text(encoding="utf-8"))
    env = {**os.environ, **(ambiente or {})}
    km, kc = start_new_kernel(kernel_name="python3", cwd=str(cwd), env=env)
    status = 0

    def salvar():
        saida.parent.mkdir(parents=True, exist_ok=True)
        temporario = saida.with_name(saida.name + ".tmp")
        temporario.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        os.replace(temporario, saida)

    try:
        info = kc.kernel_info(reply=True)["content"]
        nb.setdefault("metadata", {})["language_info"] = info.get("language_info", {})
        for n, cel in enumerate(nb["cells"], start=1):
            if cel["cell_type"] != "code":
                continue
            inicio = time.monotonic()
            msg_id = kc.execute("".join(cel["source"]), store_history=True)
            saidas, erro = [], False
            while True:
                try:
                    msg = kc.get_iopub_msg(timeout=tempo_max_celula)
                except queue.Empty as exc:
                    raise TimeoutError(f"célula {n} excedeu {tempo_max_celula} s") from exc
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                tipo, conteudo = msg["msg_type"], msg["content"]
                if tipo == "status" and conteudo["execution_state"] == "idle":
                    break
                if tipo == "stream":
                    if saidas and saidas[-1]["output_type"] == "stream" and saidas[-1]["name"] == conteudo["name"]:
                        saidas[-1]["text"] += conteudo["text"]
                    else:
                        saidas.append({"output_type": "stream", "name": conteudo["name"], "text": conteudo["text"]})
                elif tipo in ("display_data", "execute_result"):
                    item = {"output_type": tipo, "data": conteudo["data"], "metadata": conteudo.get("metadata", {})}
                    if tipo == "execute_result":
                        item["execution_count"] = conteudo["execution_count"]
                    saidas.append(item)
                elif tipo == "error":
                    erro = True
                    saidas.append({"output_type": "error", "ename": conteudo["ename"], "evalue": conteudo["evalue"],
                                   "traceback": conteudo["traceback"]})
                elif tipo == "clear_output":
                    saidas = []
            resposta = kc.get_shell_msg(timeout=120)
            for s in saidas:   # formato nbformat: textos em listas de linhas
                if s["output_type"] == "stream":
                    s["text"] = s["text"].splitlines(keepends=True)
                if "data" in s:
                    s["data"] = {k: (v.splitlines(keepends=True) if isinstance(v, str) and not k.startswith("image/") else v)
                                 for k, v in s["data"].items()}
            cel["outputs"], cel["execution_count"] = saidas, resposta["content"].get("execution_count")
            salvar()
            progresso(f"célula {n:3d} ({time.monotonic() - inicio:7.1f} s){' ERRO' if erro else ''}")
            if erro:
                status = 1
                break
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)
    salvar()
    return status


# --------------------------------------------------------------------------- linha de comando
def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Infraestrutura de execução do CajuVision")
    sub = parser.add_subparsers(dest="comando", required=True)
    emp = sub.add_parser("empacotar", help="gera os pacotes de código e imagens para o runtime remoto")
    emp.add_argument("--destino", default="colab/pacotes")
    emp.add_argument("--reaproveitar-imagens", action="store_true",
                     help="atualiza só o código: confere e mantém o CajuVision_imagens.zip do destino")
    sub.add_parser("ambiente", help="imprime o ambiente detectado")
    args = parser.parse_args()
    if args.comando == "ambiente":
        print(json.dumps(informacoes_ambiente(), ensure_ascii=False, indent=1, default=_json_padrao))
        return 0
    import pandas as pd

    from . import dataset as ds

    cfg = ds.ler_config()
    caminho_manifesto = RAIZ / cfg["dados"]["caminhos"]["manifesto"]
    if ds.sha256_arquivo(caminho_manifesto) != cfg["dados"]["manifesto_sha256"]:
        print("ERRO: dados/manifest.csv difere do SHA-256 registrado em config.yaml", file=sys.stderr)
        return 1
    manifesto = pd.read_csv(caminho_manifesto, dtype=str, keep_default_na=False)
    registro = criar_pacotes(manifesto, RAIZ / cfg["dados"]["caminhos"]["brutos"], RAIZ / args.destino,
                             reaproveitar_imagens=args.reaproveitar_imagens)
    print(json.dumps(registro, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
