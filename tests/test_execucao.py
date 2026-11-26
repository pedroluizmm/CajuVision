"""Testes de src/execucao.py — infraestrutura de execução remota, persistência, retomada e custo (sem GPU, sem rede)."""

from __future__ import annotations

import json
import types
import zipfile

import numpy as np
import pandas as pd
import pytest

from src import dataset as ds
from src import execucao as ex


def test_execucoes_tem_id_unico_e_nunca_sobrescrevem(tmp_path):
    id1, pasta1 = ex.abrir_execucao(tmp_path, "benchmark")
    id2, _ = ex.abrir_execucao(tmp_path, "benchmark")
    assert id1.startswith("benchmark_") and pasta1.is_dir() and id1 != id2
    assert ex.abrir_execucao(tmp_path, "benchmark", id1) == (id1, pasta1), "retomada reabre a mesma execução"
    with pytest.raises(ValueError, match="não é do tipo"):
        ex.abrir_execucao(tmp_path, "treino", id1)   # um benchmark nunca vira ponto de partida de treino definitivo
    with pytest.raises(FileNotFoundError):
        ex.abrir_execucao(tmp_path, "benchmark", "benchmark_inexistente")
    with pytest.raises(ValueError):
        ex.novo_id_execucao("outro")


def test_json_atomico_e_historico_sem_epocas_repetidas(tmp_path):
    ex.gravar_json(tmp_path / "a.json", {"x": np.float32(1.5), "infinito": ex._numero(float("inf"))})
    assert ex.ler_json(tmp_path / "a.json") == {"x": 1.5, "infinito": None}
    assert not list(tmp_path.glob("*.tmp"))
    # sessão caiu depois de registrar a época 1 e antes do backup: a época 1 foi refeita
    (tmp_path / "h.csv").write_text("epoch,loss\n0,1.0\n1,0.9\n1,0.8\n2,0.7\n", encoding="utf-8")
    h = ex.historico_sem_repeticoes(tmp_path / "h.csv")
    assert h["epoch"].tolist() == [0, 1, 2] and h.loc[1, "loss"] == pytest.approx(0.8)


def test_estado_dos_callbacks_restaura_paciencia_e_melhor_checkpoint(tmp_path):
    """O BackupAndRestore não guarda o EarlyStopping nem o melhor valor do ModelCheckpoint; este callback guarda."""
    parada = types.SimpleNamespace(wait=0, best=0.5, best_epoch=0, stopped_epoch=0)
    checkpoint = types.SimpleNamespace(best=0.5)
    estado = ex.EstadoDosCallbacks(tmp_path / "estado.json", parada, checkpoint)
    parada.wait, parada.best, parada.best_epoch, checkpoint.best = 2, 0.81, 4, 0.81
    estado.on_epoch_end(6, {"val_f1_macro": 0.7})
    novo_p = types.SimpleNamespace(wait=0, best=-np.inf, best_epoch=0, stopped_epoch=0)
    novo_c = types.SimpleNamespace(best=-np.inf)
    retomado = ex.EstadoDosCallbacks(tmp_path / "estado.json", novo_p, novo_c)
    retomado.on_train_begin()
    assert (novo_p.wait, novo_p.best, novo_p.best_epoch, novo_c.best) == (2, 0.81, 4, 0.81) and retomado.retomou
    retomado.on_train_end()
    salvo = ex.ler_json(tmp_path / "estado.json")
    assert salvo["concluida"] and salvo["retomadas"] == 1 and salvo["epocas_concluidas"] == 7


def _modelo_minimo():
    import keras

    from src import evaluation as ev

    entrada = keras.Input((4,))
    saida = keras.layers.Dense(3, activation="softmax")(keras.layers.Dense(8, activation="relu")(entrada))
    modelo = keras.Model(entrada, saida)
    modelo.compile(optimizer=keras.optimizers.Adam(0.05), loss="sparse_categorical_crossentropy", metrics=[ev.F1Macro(3)])
    return modelo


def test_retomada_continua_epoca_otimizador_e_registros(tmp_path):
    """Sessão interrompida no início da 4ª época: a retomada continua da época 4, com o otimizador restaurado
    (contador de passos), sem repetir épocas no histórico e acumulando o custo medido."""
    import keras

    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(60, 4)).astype("float32"), rng.integers(0, 3, 60)
    xv, yv = rng.normal(size=(30, 4)).astype("float32"), rng.integers(0, 3, 30)

    def callbacks():
        checkpoint = keras.callbacks.ModelCheckpoint(tmp_path / "melhor.weights.h5", monitor="val_f1_macro", mode="max",
                                                     save_best_only=True, save_weights_only=True)
        parada = keras.callbacks.EarlyStopping(monitor="val_f1_macro", mode="max", patience=50)
        return [checkpoint, parada, keras.callbacks.CSVLogger(tmp_path / "historico.csv", append=True),
                ex.EstadoDosCallbacks(tmp_path / "estado.json", parada, checkpoint),
                keras.callbacks.BackupAndRestore(tmp_path / "retomada", double_checkpoint=True),
                ex.MedidorDeCusto(tmp_path / "custo.json", len(x))]

    keras.utils.set_random_seed(1)
    modelo = _modelo_minimo()
    with pytest.raises(ex.ErroDeInterrupcaoSimulada):
        modelo.fit(x, y, validation_data=(xv, yv), epochs=6, batch_size=20, verbose=0,
                   callbacks=callbacks() + [ex.InterrupcaoSimulada(3)])
    antes = ex.ler_json(tmp_path / "estado.json")
    assert antes["epocas_concluidas"] == 3 and not antes["concluida"] and int(modelo.optimizer.iterations) == 9

    keras.utils.set_random_seed(99)          # "nova sessão": modelo e callbacks novos
    retomado = _modelo_minimo()
    h = retomado.fit(x, y, validation_data=(xv, yv), epochs=6, batch_size=20, verbose=0, callbacks=callbacks())
    assert h.epoch == [3, 4, 5], "continua da época interrompida"
    assert int(retomado.optimizer.iterations) == 18, "o estado do otimizador foi restaurado (9 passos + 9 novos)"
    depois = ex.ler_json(tmp_path / "estado.json")
    assert depois["concluida"] and depois["retomadas"] == 1 and depois["epocas_concluidas"] == 6
    assert depois["checkpoint_melhor"] >= antes["checkpoint_melhor"], "o melhor valor nunca regride"
    assert ex.historico_sem_repeticoes(tmp_path / "historico.csv")["epoch"].tolist() == list(range(6))
    custo = ex.ler_json(tmp_path / "custo.json")
    assert [r["epoca"] for r in custo] == [1, 2, 3, 4, 5, 6]
    assert all(r["vazao_treino_img_s"] > 0 and r["validacao_s"] is not None for r in custo)
    assert not (tmp_path / "retomada" / "latest.weights.h5").exists(), "backup temporário apagado ao concluir"


def test_nova_fase_depois_de_retomada_treina_todas_as_epocas(tmp_path):
    """Regressão (smoke test de 26/11): o BackupAndRestore deixa `_initial_epoch` no modelo; sem zerar, o fit da
    fase seguinte começaria na época da fase anterior e não treinaria nada."""
    import keras

    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(40, 4)).astype("float32"), rng.integers(0, 3, 40)
    keras.utils.set_random_seed(3)
    modelo = _modelo_minimo()
    with pytest.raises(ex.ErroDeInterrupcaoSimulada):
        modelo.fit(x, y, epochs=3, batch_size=20, verbose=0,
                   callbacks=[keras.callbacks.BackupAndRestore(tmp_path / "f1"), ex.InterrupcaoSimulada(2)])
    retomado = _modelo_minimo()
    retomado.fit(x, y, epochs=3, batch_size=20, verbose=0, callbacks=[keras.callbacks.BackupAndRestore(tmp_path / "f1")])
    assert retomado._initial_epoch == 2, "comportamento do Keras 3.13 que motivou a correção"
    sem_correcao = retomado.fit(x, y, epochs=1, batch_size=20, verbose=0)
    assert sem_correcao.epoch == [], "sem zerar, a nova fase não treina"
    ex.zerar_epoca_inicial(retomado)
    assert retomado.fit(x, y, epochs=1, batch_size=20, verbose=0).epoch == [0]


def test_resumo_de_custo_separa_medido_de_estimado():
    def registro(epoca, duracao, treino, val, lote1, vazao, vram):
        return {"epoca": epoca, "duracao_s": duracao, "treino_s": treino, "validacao_s": val, "primeiro_lote_s": lote1,
                "callbacks_e_checkpoints_s": duracao - treino - val, "vazao_treino_img_s": vazao,
                "ram_processo_mb": 900.0, "vram_pico_mb": vram}

    completa = ex.resumir_custo_fase([registro(1, 50, 40, 6, 20, 100, 3000), registro(2, 20, 12, 5, 1, 380, 2500),
                                      registro(3, 22, 14, 5, 1, 330, 2600)], lote=32, imagens_por_epoca_completa=4617,
                                     epocas_max=30)
    assert completa["medido_epoca1_s"] == 50 and completa["medido_epoca_seguinte_s"] == 21
    assert completa["estimado_total_s"] == 50 + 29 * 21 and completa["medido_vram_pico_mb"] == 3000
    assert completa["medido_checkpoints_por_epoca_s"] == pytest.approx((4 + 3 + 3) / 3)
    curta = ex.resumir_custo_fase([registro(1, 40, 31, 8, 7.4, 60, 9000)], lote=32, imagens_por_epoca_completa=4617,
                                  epocas_max=20, passos_medidos=60)
    passo = (31 - 7.4) / 59
    assert curta["medido_passo_s"] == pytest.approx(passo) and curta["medido_vazao_img_s"] == pytest.approx(32 / passo)
    assert curta["estimado_epoca_s"] == pytest.approx(passo * 145 + 8)      # 4.617 / 32 → 145 passos + validação
    assert ex.resumir_custo_fase([], 32, 10, 1) == {}


def _repositorio_minimo(raiz, brutos):
    for relativo, conteudo in {"CajuVision.ipynb": "{}", "config.yaml": "x: 1\n", "requirements.txt": "x\n",
                               "src/a.py": "A = 1\n", "src/__pycache__/a.cpython-313.pyc": "lixo",
                               "docs/THIRD_PARTY_NOTICES.md": "licenças\n", "resultados/graficos/g.png": "png",
                               "docs/INTERNO.md": "fora do pacote\n"}.items():
        (raiz / relativo).parent.mkdir(parents=True, exist_ok=True)
        (raiz / relativo).write_text(conteudo, encoding="utf-8")
    linhas = []
    for n, (rotulo, status) in enumerate([("a", "incluida"), ("b", "incluida"), ("a", "excluida")]):
        arquivo = brutos / rotulo / f"{rotulo}{n}_.jpg"
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        arquivo.write_bytes(bytes([n]) * (100 + n))
        linhas.append({"caminho": f"{rotulo}/{rotulo}{n}_.jpg", "rotulo": rotulo, "status": status,
                       "bytes": str(arquivo.stat().st_size), "sha256": ds.sha256_arquivo(arquivo)})
    manifesto = pd.DataFrame(linhas)
    (raiz / "dados").mkdir(exist_ok=True)
    manifesto.to_csv(raiz / "dados" / "manifest.csv", index=False)
    return manifesto


def test_pacotes_reprodutiveis_conferidos_e_seguros(tmp_path):
    raiz, brutos = tmp_path / "raiz", tmp_path / "brutos"
    manifesto = _repositorio_minimo(raiz, brutos)
    r1 = ex.criar_pacotes(manifesto, brutos, tmp_path / "p1", raiz)
    r2 = ex.criar_pacotes(manifesto, brutos, tmp_path / "p2", raiz)
    assert {k: v["sha256"] for k, v in r1["pacotes"].items()} == {k: v["sha256"] for k, v in r2["pacotes"].items()}
    with zipfile.ZipFile(tmp_path / "p1" / "CajuVision_imagens.zip") as z:
        assert sorted(z.namelist()) == ["dados/brutos/a/a0_.jpg", "dados/brutos/b/b1_.jpg"], "só as incluídas"
    with zipfile.ZipFile(tmp_path / "p1" / "CajuVision_codigo.zip") as z:
        nomes = z.namelist()
    assert "src/a.py" in nomes and "dados/manifest.csv" in nomes and "CajuVision.ipynb" in nomes
    assert not any("__pycache__" in n for n in nomes) and "docs/INTERNO.md" not in nomes
    with pytest.raises(FileExistsError):
        ex.criar_pacotes(manifesto, brutos, tmp_path / "p1", raiz)
    # extração conferida
    sha = r1["pacotes"]["imagens"]["sha256"]
    with pytest.raises(ValueError, match="não confere"):
        ex.extrair_pacote(tmp_path / "p1" / "CajuVision_imagens.zip", tmp_path / "x", "0" * 64)
    assert ex.extrair_pacote(tmp_path / "p1" / "CajuVision_imagens.zip", tmp_path / "x", sha) == 2
    assert ds.verificar_imagens(manifesto, tmp_path / "x" / "dados" / "brutos").empty
    # imagem alterada não entra no pacote; caminho inseguro não é extraído
    (brutos / "a" / "a0_.jpg").write_bytes(b"alterada")
    with pytest.raises(ValueError, match="não conferem"):
        ex.criar_pacotes(manifesto, brutos, tmp_path / "p3", raiz)
    with zipfile.ZipFile(tmp_path / "mal.zip", "w") as z:
        z.writestr("../fora.txt", "x")
    with pytest.raises(ValueError, match="inseguro"):
        ex.extrair_pacote(tmp_path / "mal.zip", tmp_path / "y")


def test_atualizacao_so_do_codigo_reaproveita_imagens_conferidas(tmp_path):
    """Atualização de 26/11: o código e o pacotes.json são refeitos, o pacote de imagens é conferido membro a membro e
    mantido (sem reenviar 395 MB), e a versão anterior vai para anteriores/. A célula única leva os SHA-256 novos."""
    raiz, brutos, destino = tmp_path / "raiz", tmp_path / "brutos", tmp_path / "pacotes"
    manifesto = _repositorio_minimo(raiz, brutos)
    (raiz / "colab").mkdir()
    (raiz / "colab" / "CajuVision_colab.ipynb").write_text('{"cells": []}', encoding="utf-8")
    r1 = ex.criar_pacotes(manifesto, brutos, destino, raiz)
    assert (destino / "celula_colab.py").is_file()
    (raiz / "src" / "a.py").write_text("A = 2\n", encoding="utf-8")            # mudança só no código
    r2 = ex.criar_pacotes(manifesto, brutos, destino, raiz, reaproveitar_imagens=True)
    assert r2["imagens_reaproveitadas"] and r2["pacotes"]["imagens"] == r1["pacotes"]["imagens"]
    assert r2["pacotes"]["codigo"]["sha256"] != r1["pacotes"]["codigo"]["sha256"]
    anteriores = list((destino / "anteriores").iterdir())
    assert len(anteriores) == 1 and sorted(p.name for p in anteriores[0].iterdir()) == [
        "CajuVision_codigo.zip", "celula_colab.py", "pacotes.json"], "versão anterior preservada, não sobrescrita"
    celula = (destino / "celula_colab.py").read_text(encoding="utf-8")
    assert ex.sha256_arquivo(destino / "pacotes.json") in celula
    assert ex.sha256_arquivo(raiz / "colab" / "CajuVision_colab.ipynb") in celula
    compile(celula, "celula_colab.py", "exec")   # sintaxe válida
    # imagem divergente no zip existente: recusa reaproveitar
    with zipfile.ZipFile(destino / "CajuVision_imagens.zip", "a") as z:
        z.writestr("dados/brutos/a/intrusa_.jpg", b"x")
    assert any("inesperado" in p for p in ex.verificar_pacote_imagens(destino / "CajuVision_imagens.zip", manifesto))
    with pytest.raises(ValueError, match="não confere"):
        ex.criar_pacotes(manifesto, brutos, destino, raiz, reaproveitar_imagens=True)
    with pytest.raises(FileNotFoundError):
        ex.criar_pacotes(manifesto, brutos, tmp_path / "vazio", raiz, reaproveitar_imagens=True)


def test_executar_notebook_grava_saidas_respeita_ambiente_e_para_no_erro(tmp_path):
    def celula(fonte):
        return {"cell_type": "code", "metadata": {}, "source": fonte, "outputs": [], "execution_count": None}

    nb = {"cells": [celula("import os\nprint(os.environ['CAJUVISION_TESTE'])"), celula("1 / 0"), celula("print('nunca')")],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    entrada, saida = tmp_path / "e.ipynb", tmp_path / "s.ipynb"
    entrada.write_text(json.dumps(nb), encoding="utf-8")
    status = ex.executar_notebook(entrada, saida, tmp_path, {"CAJUVISION_TESTE": "ok"}, progresso=lambda *_: None)
    resultado = json.loads(saida.read_text(encoding="utf-8"))["cells"]
    assert status == 1
    assert "".join(resultado[0]["outputs"][0]["text"]) == "ok\n"
    assert resultado[1]["outputs"][0]["ename"] == "ZeroDivisionError"
    assert resultado[2]["outputs"] == [], "para na primeira célula com erro"


def test_ambiente_detectado_e_nao_presumido():
    info = ex.informacoes_ambiente()
    assert info["plataforma"] in ("colab", "kaggle", "local") and info["tensorflow"] and info["keras"]
    assert info["ram"]["total_mb"] is None or info["ram"]["total_mb"] > 0
    assert isinstance(info["gpus_tensorflow"], list) and isinstance(info["gpus_nvidia_smi"], list)
