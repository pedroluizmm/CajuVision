"""Obtenção verificada do CCMT, manifesto e divisão experimental do CajuVision.

Responsabilidades (AGENTS.md §8):
- ler e verificar os metadados públicos do CCMT (Mendeley Data);
- baixar seletivamente o subconjunto aprovado, com verificação de tamanho e SHA-256;
- gravar e ler o manifesto (`dados/manifest.csv`);
- dividir os dados de forma agrupada e aproximadamente estratificada.

- carregar imagens com a política única de pré-processamento (D-040) e montar o `tf.data` de cada conjunto.

Uso por linha de comando (download):
    python -m src.dataset adquirir
Cada execução grava um novo registro com carimbo UTC (o registro original não é sobrescrito) e
termina com código 1 se algum arquivo ficar sem verificação.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import email.utils
import hashlib
import json
import os
import pathlib
import random
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Callable

import numpy as np
import pandas as pd
import yaml

RAIZ = pathlib.Path(__file__).resolve().parents[1]
AGENTE_HTTP = "CajuVision-academic-fetcher/1.0"
SPLITS = ("treino", "validacao", "teste")
STATUS_VALIDOS = ("incluida", "excluida", "isolada")
HTTP_RETENTAVEIS = {408, 425, 429, 500, 502, 503, 504}
_NOME_SEGURO = re.compile(r"^[A-Za-z0-9 _.()\-]+$")


# --------------------------------------------------------------------------- configuração
def ler_config(caminho: str | os.PathLike | None = None) -> dict:
    """Lê `config.yaml` (por padrão, o da raiz do repositório) e valida as seções obrigatórias."""
    caminho = pathlib.Path(caminho) if caminho else RAIZ / "config.yaml"
    with open(caminho, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or not {"dados", "classes", "semente"} <= cfg.keys():
        raise ValueError(f"config inválida (seções obrigatórias ausentes): {caminho}")
    return cfg


def sha256_arquivo(caminho: str | os.PathLike, bloco: int = 1 << 20) -> str:
    """SHA-256 do conteúdo de um arquivo, lido em blocos."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while parte := f.read(bloco):
            h.update(parte)
    return h.hexdigest()


# --------------------------------------------------------------------------- metadados
def _ler_json(caminho: str | os.PathLike):
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def _caminhos_das_pastas(pastas: list[dict]) -> dict[str, str]:
    """Converte a lista de pastas da API (id, name, parent_id) em {id: 'caminho/completo'}."""
    por_id = {}
    for p in pastas:
        if not isinstance(p, dict) or "id" not in p or "name" not in p:
            raise ValueError("pasta sem 'id' ou 'name' nos metadados")
        por_id[p["id"]] = p
    caminhos: dict[str, str] = {}
    for pid in por_id:
        partes, atual, visitados = [], pid, set()
        while atual in por_id:
            if atual in visitados:
                raise ValueError(f"ciclo na hierarquia de pastas (pasta {pid})")
            visitados.add(atual)
            partes.append(por_id[atual]["name"])
            atual = por_id[atual].get("parent_id")
        caminhos[pid] = "/".join(reversed(partes))
    return caminhos


def ler_metadados_mendeley(caminho_dataset, caminho_pastas) -> tuple[dict, pd.DataFrame]:
    """Lê os JSON preservados da API pública do Mendeley Data.

    Devolve `(info, tabela)`. `info` resume id, versão, versões publicadas e licença;
    `tabela` tem uma linha por arquivo: file_id, nome_arquivo, folder_id, pasta (caminho completo),
    sha256, bytes, url_download. Levanta ValueError se a estrutura não for a esperada.
    """
    dados = _ler_json(caminho_dataset)
    pastas = _ler_json(caminho_pastas)
    if not isinstance(dados, dict) or not isinstance(dados.get("files"), list):
        raise ValueError("metadados do dataset sem a lista 'files'")
    if not isinstance(pastas, list):
        raise ValueError("metadados de pastas devem ser uma lista")
    caminhos = _caminhos_das_pastas(pastas)

    linhas = []
    for i, f in enumerate(dados["files"]):
        det = f.get("content_details") if isinstance(f, dict) else None
        faltando = [c for c in ("id", "filename", "folder_id", "size") if not isinstance(f, dict) or c not in f]
        if faltando or not isinstance(det, dict) or not {"sha256_hash", "download_url"} <= det.keys():
            raise ValueError(f"arquivo #{i} com campos ausentes nos metadados: {faltando or ['content_details']}")
        sha = str(det["sha256_hash"]).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError(f"SHA-256 inválido nos metadados do arquivo #{i}")
        if f["folder_id"] not in caminhos:
            raise ValueError(f"arquivo #{i} aponta para pasta desconhecida")
        if not isinstance(f["size"], int) or f["size"] < 0:
            raise ValueError(f"tamanho inválido no arquivo #{i}")
        linhas.append(
            {
                "file_id": f["id"],
                "nome_arquivo": f["filename"],
                "folder_id": f["folder_id"],
                "pasta": caminhos[f["folder_id"]],
                "sha256": sha,
                "bytes": f["size"],
                "url_download": det["download_url"],
            }
        )
    licenca = (dados.get("data_licence") or {}).get("short_name")
    info = {
        "id": dados.get("id"),
        "versao": dados.get("version"),
        "versoes_publicadas": sorted(v.get("version") for v in dados.get("versions", []) if isinstance(v, dict)),
        "licenca": licenca,
        "publicado_em": dados.get("publish_date"),
        "total_arquivos": len(linhas),
    }
    return info, pd.DataFrame(linhas)


def digest_listagem_canonica(tabela: pd.DataFrame) -> str:
    """Impressão digital da listagem (docs/METHODOLOGY.md §4.1).

    SHA-256 das tuplas (id, nome, folder_id, sha256, tamanho) ordenadas, campos separados por TAB
    e linhas por '\\n', em UTF-8. Não depende da ordem das linhas nem de campos voláteis da API.
    """
    tuplas = sorted(
        zip(tabela["file_id"], tabela["nome_arquivo"], tabela["folder_id"], tabela["sha256"], tabela["bytes"])
    )
    blob = "\n".join("\t".join(str(c) for c in t) for t in tuplas).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def verificar_fonte(info: dict, tabela: pd.DataFrame, fonte: dict) -> list[str]:
    """Compara os metadados com a fonte registrada em config.yaml. Devolve a lista de problemas."""
    problemas = []
    if info.get("id") != fonte["dataset_id"]:
        problemas.append(f"id do dataset {info.get('id')!r} ≠ {fonte['dataset_id']!r}")
    if info.get("versao") != fonte["versao"]:
        problemas.append(f"versão {info.get('versao')!r} ≠ {fonte['versao']!r}")
    if fonte["versao"] not in info.get("versoes_publicadas", []):
        problemas.append("a versão registrada não consta entre as versões publicadas")
    if info.get("licenca") != fonte["licenca"]:
        problemas.append(f"licença {info.get('licenca')!r} ≠ {fonte['licenca']!r}")
    digest = digest_listagem_canonica(tabela)
    if digest != fonte["digest_listagem_canonica"]:
        problemas.append(f"impressão digital da listagem {digest[:12]}… ≠ registrada")
    return problemas


def normalizar_rotulos(rotulos_originais: pd.Series, mapeamento: dict[str, str]) -> pd.Series:
    """Mapeia rótulos originais (nomes de pasta do CCMT) para os rótulos canônicos.

    Falha se houver rótulo fora do mapeamento: nenhum rótulo é inventado ou corrigido silenciosamente.
    """
    desconhecidos = sorted(set(rotulos_originais) - set(mapeamento))
    if desconhecidos:
        raise ValueError(f"rótulos originais fora do mapeamento: {desconhecidos}")
    return rotulos_originais.map(mapeamento)


def selecionar_subconjunto(tabela: pd.DataFrame, subconjunto: str, mapeamento: dict[str, str]) -> pd.DataFrame:
    """Seleciona os arquivos diretamente dentro das pastas de classe de `subconjunto`.

    Acrescenta rotulo_original (nome da pasta), rotulo (canônico) e caminho relativo
    `<rotulo_original>/<nome_arquivo>`, que preserva a organização da fonte.
    """
    prefixo = subconjunto.rstrip("/") + "/"
    sub = tabela[tabela["pasta"].str.startswith(prefixo)].copy()
    if sub.empty:
        raise ValueError(f"nenhum arquivo em {subconjunto!r}")
    relativo = sub["pasta"].str.slice(len(prefixo))
    if relativo.str.contains("/").any():
        raise ValueError("o subconjunto contém subpastas inesperadas")
    sub["rotulo_original"] = relativo
    sub["rotulo"] = normalizar_rotulos(sub["rotulo_original"], mapeamento)
    sub["caminho"] = sub["rotulo_original"] + "/" + sub["nome_arquivo"]
    for c in sub["caminho"]:
        _validar_relativo(c)
    if sub["caminho"].duplicated().any():
        raise ValueError("caminhos repetidos no subconjunto")
    return sub.sort_values("caminho").reset_index(drop=True)


# --------------------------------------------------------------------------- aquisição
def _validar_relativo(relativo: str) -> list[str]:
    partes = relativo.split("/")
    if not partes or any(p in ("", ".", "..") or not _NOME_SEGURO.fullmatch(p) for p in partes):
        raise ValueError(f"caminho inseguro ou inesperado: {relativo!r}")
    return partes


def caminho_seguro(base: str | os.PathLike, relativo: str) -> pathlib.Path:
    """Resolve `relativo` dentro de `base`, rejeitando travessia de diretórios e nomes inesperados."""
    base = pathlib.Path(base).resolve()
    alvo = base.joinpath(*_validar_relativo(relativo)).resolve()
    if base not in alvo.parents:
        raise ValueError(f"caminho fora do diretório de destino: {relativo!r}")
    return alvo


def _nome_livre(caminho: pathlib.Path) -> pathlib.Path:
    """`caminho` se ainda não existir; senão o primeiro `caminho.1`, `caminho.2`, … livre (nada é sobrescrito)."""
    candidato, n = caminho, 0
    while candidato.exists():
        n += 1
        candidato = caminho.with_name(f"{caminho.name}.{n}")
    return candidato


def _obter_http(url: str, timeout: float) -> bytes:
    """GET simples (segue redirecionamentos). Erros HTTP sobem como urllib.error.HTTPError."""
    req = urllib.request.Request(url, headers={"User-Agent": AGENTE_HTTP})
    with urllib.request.urlopen(req, timeout=timeout) as resposta:
        return resposta.read()


def espera_retry_after(valor: str | None, agora: dt.datetime | None = None) -> float | None:
    """Interpreta o cabeçalho Retry-After (segundos ou data HTTP). Devolve segundos ou None."""
    if not valor:
        return None
    valor = valor.strip()
    if valor.isdigit():
        return float(valor)
    try:
        quando = email.utils.parsedate_to_datetime(valor)
    except (TypeError, ValueError):
        return None
    agora = agora or dt.datetime.now(dt.timezone.utc)
    if quando.tzinfo is None:
        quando = quando.replace(tzinfo=dt.timezone.utc)
    return max(0.0, (quando - agora).total_seconds())


class _Limitador:
    """Garante um intervalo mínimo entre inícios de requisições, compartilhado entre threads."""

    def __init__(self, intervalo_s: float, dormir: Callable[[float], None], relogio: Callable[[], float]):
        self._intervalo, self._dormir, self._relogio = intervalo_s, dormir, relogio
        self._proximo = 0.0
        self._trava = threading.Lock()

    def aguardar(self) -> None:
        with self._trava:
            agora = self._relogio()
            espera = self._proximo - agora
            self._proximo = max(agora, self._proximo) + self._intervalo
        if espera > 0:
            self._dormir(espera)


def baixar_arquivos(
    arquivos: pd.DataFrame,
    destino: str | os.PathLike,
    *,
    obter: Callable[[str, float], bytes] = _obter_http,
    trabalhadores: int = 3,
    intervalo_s: float = 0.25,
    max_tentativas: int = 5,
    backoff_base_s: float = 2.0,
    espera_maxima_s: float = 120.0,
    limite_retry_after_s: float = 3600.0,
    timeout_s: float = 60.0,
    dormir: Callable[[float], None] = time.sleep,
    relogio: Callable[[], float] = time.monotonic,
    semente: int = 42,
    progresso: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Baixa ou reaproveita cada arquivo, verificando tamanho e SHA-256 antes de gravar.

    - Retomável e idempotente: arquivo local íntegro é reaproveitado sem requisição.
    - Arquivo local divergente é preservado com sufixo `.divergente` (`.divergente.1`, `.2`, … se já
      existir um anterior, que nunca é sobrescrito) e baixado novamente.
    - Erros 408/425/429/5xx e falhas de rede são retentados com backoff exponencial
      (limitado por `espera_maxima_s`); outros erros HTTP não são retentados.
    - `Retry-After` é respeitado **integralmente**: a nova tentativa nunca ocorre antes do prazo pedido
      pelo servidor. Se o prazo exceder `limite_retry_after_s`, o arquivo termina como `falha`, com o
      motivo registrado, em vez de ser retentado cedo demais.
    - Gravação atômica (`.part` + rename): nunca deixa arquivo parcial com o nome final.
    Devolve o registro de aquisição (uma linha por arquivo, na ordem de `arquivos`).
    """
    obrigatorias = {"file_id", "caminho", "url_download", "sha256", "bytes"}
    if not obrigatorias <= set(arquivos.columns):
        raise ValueError(f"colunas ausentes: {sorted(obrigatorias - set(arquivos.columns))}")
    if trabalhadores < 1 or max_tentativas < 1 or intervalo_s < 0:
        raise ValueError("parâmetros de download inválidos")
    destino = pathlib.Path(destino)
    limitador = _Limitador(intervalo_s, dormir, relogio)
    rng, trava_rng = random.Random(semente), threading.Lock()
    concluidos, trava_cont = [0], threading.Lock()
    total = len(arquivos)

    def backoff(tentativa: int) -> float:
        with trava_rng:
            fator = 1.0 + 0.25 * rng.random()
        return min(espera_maxima_s, backoff_base_s * 2 ** (tentativa - 1) * fator)

    def tarefa(linha) -> dict:
        alvo = caminho_seguro(destino, linha.caminho)
        reg = {
            "file_id": linha.file_id,
            "caminho": linha.caminho,
            "bytes_esperados": int(linha.bytes),
            "sha256_esperado": linha.sha256,
            "sha256_obtido": "",
            "status": "",
            "tentativas": 0,
            "http_status": "",
            "erro": "",
        }
        if alvo.exists():
            if alvo.stat().st_size == linha.bytes and sha256_arquivo(alvo) == linha.sha256:
                reg.update(status="reutilizado", sha256_obtido=linha.sha256)
                return _concluir(reg)
            preservado = _nome_livre(alvo.with_name(alvo.name + ".divergente"))
            os.replace(alvo, preservado)
            reg["erro"] = f"arquivo local divergente preservado em {preservado.name}; "
        for tentativa in range(1, max_tentativas + 1):
            reg["tentativas"] = tentativa
            limitador.aguardar()
            try:
                conteudo = obter(linha.url_download, timeout_s)
            except urllib.error.HTTPError as e:
                reg["http_status"] = e.code
                if e.code not in HTTP_RETENTAVEIS or tentativa == max_tentativas:
                    reg.update(status="falha", erro=reg["erro"] + f"HTTP {e.code}")
                    break
                retry = espera_retry_after(e.headers.get("Retry-After") if e.headers else None)
                reg["erro"] += f"tentativa {tentativa}: HTTP {e.code}; "   # histórico, mesmo se a próxima der certo
                if retry is not None and retry > limite_retry_after_s:
                    reg.update(status="falha", erro=reg["erro"] + f"Retry-After de {retry:.0f} s excede o limite de "
                               f"{limite_retry_after_s:.0f} s; nova tentativa adiada para uma execução posterior")
                    break
                dormir(max(retry or 0.0, backoff(tentativa)))   # o backoff é limitado; o Retry-After, não
                continue
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                if tentativa == max_tentativas:
                    reg.update(status="falha", erro=reg["erro"] + f"{type(e).__name__}: {e}")
                    break
                reg["erro"] += f"tentativa {tentativa}: {type(e).__name__}; "
                dormir(backoff(tentativa))
                continue
            sha = hashlib.sha256(conteudo).hexdigest()
            if len(conteudo) != linha.bytes or sha != linha.sha256:
                if tentativa == max_tentativas:
                    reg.update(status="falha", sha256_obtido=sha,
                               erro=reg["erro"] + f"conteúdo divergente ({len(conteudo)} bytes)")
                    break
                reg["erro"] += f"tentativa {tentativa}: conteúdo divergente; "
                dormir(backoff(tentativa))
                continue
            alvo.parent.mkdir(parents=True, exist_ok=True)
            parcial = alvo.with_name(alvo.name + ".part")
            parcial.write_bytes(conteudo)
            os.replace(parcial, alvo)
            reg.update(status="baixado", sha256_obtido=sha, http_status=200)
            break
        return _concluir(reg)

    def _concluir(reg: dict) -> dict:
        reg["registrado_em_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with trava_cont:
            concluidos[0] += 1
            n = concluidos[0]
        if progresso:
            progresso(n, total)
        return reg

    with concurrent.futures.ThreadPoolExecutor(max_workers=trabalhadores) as ex:
        registros = list(ex.map(tarefa, arquivos.itertuples(index=False)))
    return pd.DataFrame(registros)


def caminhos_metadados(cfg: dict, raiz: pathlib.Path = RAIZ) -> tuple[pathlib.Path, pathlib.Path]:
    fonte = cfg["dados"]["fonte"]
    pasta = raiz / cfg["dados"]["caminhos"]["metadados_ccmt"]
    return (
        pasta / f"mendeley_{fonte['dataset_id']}_dataset.json",
        pasta / f"mendeley_{fonte['dataset_id']}_folders_v{fonte['versao']}.json",
    )


def garantir_metadados(cfg: dict, raiz: pathlib.Path = RAIZ, obter=_obter_http, timeout_s: float = 300.0) -> None:
    """Obtém os metadados públicos se a cópia local não existir (clone novo ou Colab).

    A integridade é conferida depois, por `verificar_fonte`, contra a impressão digital registrada.
    """
    fonte = cfg["dados"]["fonte"]
    for caminho, url in zip(caminhos_metadados(cfg, raiz), (fonte["api_dataset"], fonte["api_pastas"])):
        if not caminho.exists():
            caminho.parent.mkdir(parents=True, exist_ok=True)
            parcial = caminho.with_name(caminho.name + ".part")
            parcial.write_bytes(obter(url, timeout_s))
            os.replace(parcial, caminho)


def preparar_subconjunto(cfg: dict, raiz: pathlib.Path = RAIZ) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Lê e verifica os metadados e devolve (info, tabela completa, subconjunto aprovado).

    Levanta RuntimeError se a fonte não corresponder à registrada (versão, licença, impressão digital).
    """
    info, tabela = ler_metadados_mendeley(*caminhos_metadados(cfg, raiz))
    problemas = verificar_fonte(info, tabela, cfg["dados"]["fonte"])
    if problemas:
        raise RuntimeError("metadados não correspondem à fonte registrada: " + "; ".join(problemas))
    sub = selecionar_subconjunto(tabela, cfg["dados"]["fonte"]["subconjunto"], cfg["classes"]["mapeamento_original"])
    return info, tabela, sub


def comparar_contagens(sub: pd.DataFrame, esperadas: dict[str, int]) -> pd.DataFrame:
    """Contagem por pasta original × valores esperados (divergências são relatadas, nunca corrigidas)."""
    obtidas = sub["rotulo_original"].value_counts()
    pastas = sorted(set(obtidas.index) | set(esperadas))
    return pd.DataFrame(
        {
            "rotulo_original": pastas,
            "esperado": [int(esperadas.get(p, 0)) for p in pastas],
            "nos_metadados": [int(obtidas.get(p, 0)) for p in pastas],
        }
    ).assign(diferenca=lambda d: d["nos_metadados"] - d["esperado"])


def salvar_csv(df: pd.DataFrame, caminho: str | os.PathLike, *, exclusivo: bool = False) -> str:
    """Grava CSV UTF-8 com finais de linha LF e devolve o SHA-256 do arquivo gravado.

    Com `exclusivo=True`, recusa (FileExistsError) sobrescrever um arquivo existente: usado para
    registros históricos, como o de aquisição.
    """
    caminho = pathlib.Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "x" if exclusivo else "w", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False, lineterminator="\n")
    return sha256_arquivo(caminho)


# --------------------------------------------------------------------------- divisão experimental
def dividir_agrupado_estratificado(
    rotulos: np.ndarray | pd.Series,
    grupos: np.ndarray | pd.Series,
    proporcoes: dict[str, float],
    semente: int,
    n_dobras: int = 20,
) -> np.ndarray:
    """Divide em treino/validação/teste mantendo cada grupo inteiro em um único conjunto.

    Algoritmo: `StratifiedGroupKFold(n_splits=n_dobras, shuffle=True, random_state=semente)`
    produz dobras com distribuição de classes aproximadamente igual, sem quebrar grupos.
    As dobras são então reunidas em ordem: as primeiras para treino, as seguintes para validação
    e as últimas para teste, na proporção pedida (ex.: 70/15/15 com 20 dobras = 14/3/3).
    """
    from sklearn.model_selection import StratifiedGroupKFold

    rotulos, grupos = np.asarray(rotulos), np.asarray(grupos)
    if rotulos.shape != grupos.shape or rotulos.ndim != 1 or len(rotulos) == 0:
        raise ValueError("rótulos e grupos devem ser vetores 1D não vazios de mesmo tamanho")
    if set(proporcoes) != set(SPLITS) or abs(sum(proporcoes.values()) - 1.0) > 1e-9:
        raise ValueError(f"proporções devem cobrir {SPLITS} e somar 1")
    dobras_por_split = {s: proporcoes[s] * n_dobras for s in SPLITS}
    if any(abs(v - round(v)) > 1e-9 or round(v) < 1 for v in dobras_por_split.values()):
        raise ValueError("proporções incompatíveis com o número de dobras")
    for g, rot in pd.DataFrame({"g": grupos, "r": rotulos}).groupby("g")["r"]:
        if rot.nunique() > 1:
            raise ValueError(f"o grupo {g!r} mistura rótulos; resolva o conflito antes da divisão")

    dobra = np.full(len(rotulos), -1)
    sgkf = StratifiedGroupKFold(n_splits=n_dobras, shuffle=True, random_state=semente)
    for k, (_, indices) in enumerate(sgkf.split(np.zeros(len(rotulos)), rotulos, grupos)):
        dobra[indices] = k
    fronteiras = np.cumsum([round(dobras_por_split[s]) for s in SPLITS])
    return np.array(SPLITS)[np.searchsorted(fronteiras, dobra, side="right")]


def verificar_split(manifesto: pd.DataFrame, classes: list[str]) -> list[str]:
    """Verifica as garantias da divisão. Devolve a lista de problemas (vazia se tudo estiver correto).

    Garantias: incluídas têm split e chaves válidas (grupo, SHA-256 de arquivo e de pixels não vazios);
    excluídas/isoladas não têm split; nenhum grupo, SHA-256 de arquivo ou SHA-256 de pixels aparece em
    mais de um conjunto; todas as classes aparecem em cada conjunto.

    Limite: verifica apenas as ligações **registradas** (grupos e hashes exatos). Recapturas que o
    agrupamento não reconheceu não são detectáveis aqui (docs/METHODOLOGY.md L-11).
    """
    obrigatorias = {"status", "split", "grupo", "sha256", "sha256_pixels", "rotulo"}
    if not obrigatorias <= set(manifesto.columns):
        return [f"colunas ausentes no manifesto: {sorted(obrigatorias - set(manifesto.columns))}"]
    problemas = []
    incluidas = manifesto[manifesto["status"] == "incluida"]
    for coluna in ("grupo", "sha256", "sha256_pixels", "rotulo"):
        vazias = incluidas[coluna].isna() | (incluidas[coluna].astype(str).str.strip() == "")
        if vazias.any():
            problemas.append(f"{int(vazias.sum())} imagens incluídas sem '{coluna}'")
    if not set(manifesto["status"]) <= set(STATUS_VALIDOS):
        problemas.append(f"status inválidos: {sorted(set(manifesto['status']) - set(STATUS_VALIDOS))}")
    split = manifesto["split"].fillna("")
    incl = manifesto["status"] == "incluida"
    if not split[incl].isin(SPLITS).all():
        problemas.append("há imagens incluídas sem conjunto válido")
    if (split[~incl] != "").any():
        problemas.append("há imagens excluídas ou isoladas com conjunto atribuído")
    usados = manifesto[incl]
    for coluna in ("grupo", "sha256", "sha256_pixels"):
        cruzados = usados.groupby(coluna)["split"].nunique()
        if (cruzados > 1).any():
            problemas.append(f"{int((cruzados > 1).sum())} valores de '{coluna}' aparecem em mais de um conjunto")
    for s in SPLITS:
        faltam = sorted(set(classes) - set(usados.loc[usados["split"] == s, "rotulo"]))
        if faltam:
            problemas.append(f"conjunto {s} sem as classes {faltam}")
    return problemas


def verificar_pares_juntos(manifesto: pd.DataFrame, pares: pd.DataFrame) -> list[str]:
    """Verifica que cada par adjudicado para permanecer junto (`caminho_a`, `caminho_b`) terminou no
    mesmo grupo e, se ambas as imagens estiverem incluídas, no mesmo conjunto. Uma imagem excluída ou
    isolada não tem conjunto: o par continua válido desde que o grupo seja o mesmo (exclusão lógica
    documentada). Devolve a lista de problemas.
    """
    if not {"caminho_a", "caminho_b"} <= set(pares.columns):
        raise ValueError("pares precisa das colunas caminho_a e caminho_b")
    m = manifesto.set_index("caminho")
    problemas = []
    for a, b in zip(pares["caminho_a"], pares["caminho_b"]):
        if a not in m.index or b not in m.index:
            problemas.append(f"par fora do manifesto: {a} | {b}")
            continue
        ra, rb = m.loc[a], m.loc[b]
        if ra["grupo"] != rb["grupo"] or str(ra["grupo"]).strip() == "":
            problemas.append(f"par em grupos diferentes: {a} ({ra['grupo']}) | {b} ({rb['grupo']})")
        elif ra["status"] == rb["status"] == "incluida" and ra["split"] != rb["split"]:
            problemas.append(f"par em conjuntos diferentes: {a} ({ra['split']}) | {b} ({rb['split']})")
    return problemas


def reconciliar_split(split_anterior: pd.Series, grupos: pd.Series, incluida: pd.Series) -> pd.Series:
    """Divisão de **perturbação mínima** após a revisão das ligações (docs/METHODOLOGY.md D-037).

    Cada imagem incluída conserva o conjunto anterior, exceto quando seu novo grupo reúne imagens de
    conjuntos diferentes: o grupo inteiro vai então para o **primeiro** conjunto na ordem
    treino → validação → teste entre os de seus membros. Assim, nenhuma imagem antes usada em treino
    ou validação (inclusive nos diagnósticos de atalho) é transferida para o teste; o teste só perde
    imagens. Levanta ValueError se um grupo incluído não tiver nenhum membro com conjunto anterior.
    """
    split_anterior, grupos, incluida = (pd.Series(x).reset_index(drop=True) for x in (split_anterior, grupos, incluida))
    if not len(split_anterior) == len(grupos) == len(incluida):
        raise ValueError("entradas com tamanhos diferentes")
    ordem = {s: k for k, s in enumerate(SPLITS)}
    anterior = split_anterior.fillna("").where(incluida, "")
    destino = {}
    for g, membros in anterior[incluida].groupby(grupos[incluida]):
        conhecidos = [s for s in membros if s in ordem]
        if not conhecidos:
            raise ValueError(f"o grupo {g!r} não tem nenhum membro com conjunto anterior")
        destino[g] = min(conhecidos, key=ordem.get)
    novo = pd.Series("", index=split_anterior.index, dtype=object)
    novo[incluida] = grupos[incluida].map(destino)
    return novo


def revisar_manifesto(anterior: pd.DataFrame, ligacoes: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Manifesto revisado a partir do anterior e do conjunto **completo** de ligações (anteriores + adjudicadas).

    1. Grupos = componentes conexos das ligações (rótulos G0000… pela ordem de `caminho`, como na v1).
    2. Política de duplicatas exatas reaplicada (`audit.aplicar_politica_duplicatas`); imagens inválidas
       mantêm o motivo original.
    3. Grupos com rótulos mistos são isolados por inteiro (D-031).
    4. Divisão de perturbação mínima (`reconciliar_split`, D-037).
    Levanta ValueError se alguma garantia falhar: `verificar_split` ou pares ligados em grupos/conjuntos
    diferentes (`verificar_pares_juntos`). Não grava nada.
    """
    from . import audit

    obrigatorias = {"caminho", "rotulo", "sha256", "sha256_pixels", "status", "motivo", "split", "grupo"}
    if not obrigatorias <= set(anterior.columns) or not {"caminho_a", "caminho_b"} <= set(ligacoes.columns):
        raise ValueError("colunas ausentes no manifesto anterior ou nas ligações")
    if list(anterior["caminho"]) != sorted(anterior["caminho"]):
        raise ValueError("o manifesto anterior deve estar ordenado por caminho")
    posicao = {c: n for n, c in enumerate(anterior["caminho"])}
    fora = sorted({c for c in pd.concat([ligacoes["caminho_a"], ligacoes["caminho_b"]]) if c not in posicao})
    if fora:
        raise ValueError(f"ligações com caminhos fora do manifesto: {fora[:5]}")
    invalida = anterior["motivo"].astype(str).str.startswith("imagem_invalida")
    grupos = audit.agrupar(len(anterior), list(zip(ligacoes["caminho_a"].map(posicao), ligacoes["caminho_b"].map(posicao))))
    novo = anterior.copy()
    novo["grupo"] = np.where(invalida, "", [f"G{g:04d}" for g in grupos])
    contagem = novo.loc[~invalida, "grupo"].value_counts()
    novo["tamanho_grupo"] = novo["grupo"].map(contagem).fillna(0).astype(int).astype(str)
    politica = audit.aplicar_politica_duplicatas(novo.assign(valido=~invalida, erro=""))
    novo["status"], novo["duplicata_de"] = politica["status"], politica["duplicata_de"]
    novo["motivo"] = np.where(invalida, anterior["motivo"], politica["motivo"])
    rotulos = novo[~invalida].groupby("grupo")["rotulo"].nunique()
    isolar = (novo["status"] == "incluida") & novo["grupo"].isin(rotulos[rotulos > 1].index)
    novo.loc[isolar, "status"] = "isolada"
    novo.loc[isolar, "motivo"] = "grupo_quase_duplicatas_rotulos_conflitantes"
    novo["split"] = reconciliar_split(anterior["split"], novo["grupo"], novo["status"] == "incluida").to_numpy()
    problemas = verificar_split(novo, classes) + verificar_pares_juntos(novo, ligacoes)
    if problemas:
        raise ValueError("manifesto revisado viola garantias: " + "; ".join(problemas[:5]))
    return novo[list(anterior.columns)]


def pares_sequenciais(caminhos_a, caminhos_b, delta_max: int = 2) -> np.ndarray:
    """True para cada par na mesma pasta cujos números de arquivo diferem em até `delta_max`.

    O número é só evidência de ordem de captura (D-030/D-036), nunca atributo de modelo.
    """
    from . import audit

    a, b = pd.Series(caminhos_a, dtype=str).reset_index(drop=True), pd.Series(caminhos_b, dtype=str).reset_index(drop=True)
    ia = audit.indice_sequencial(a.str.split("/").str[-1])
    ib = audit.indice_sequencial(b.str.split("/").str[-1])
    mesma_pasta = a.str.split("/").str[0].to_numpy() == b.str.split("/").str[0].to_numpy()
    return mesma_pasta & (np.minimum(ia, ib) >= 0) & (np.abs(ia - ib) <= delta_max)


def _booleano_estrito(valor) -> bool:
    if isinstance(valor, (bool, np.bool_)):
        return bool(valor)
    if str(valor) in ("True", "False"):
        return str(valor) == "True"
    raise ValueError(f"valor booleano inválido: {valor!r}")


def ligacoes_revisadas(ligacoes_v1: pd.DataFrame, inspecao: pd.DataFrame, adjudicacao: pd.DataFrame,
                       politica_inconclusivo: str, preventivas=()) -> pd.DataFrame:
    """Conjunto **completo** de ligações da divisão revisada (D-036/D-037; opção C+ em D-041).

    = ligações automáticas da v1 + ligações adjudicadas (`audit.ligacoes_adjudicadas`) a partir de:
    - os 209 pares da revisão v2, com o veredito humano quando preenchido e, senão, o do agente;
    - os pares da inspeção da Fase 2 que a revisão v2 não reexaminou, com o veredito original.
    `preventivas` são ids da revisão v2 ligados por decisão preventiva do responsável. A coluna `sequencial`
    é recalculada pelos caminhos e, se existir na adjudicação, precisa coincidir (proteção contra edição manual).
    Devolve caminho_a, caminho_b, tipo.
    """
    from . import audit

    for nome, tabela, colunas in (("ligacoes_v1", ligacoes_v1, {"caminho_a", "caminho_b", "tipo"}),
                                  ("inspecao", inspecao, {"caminho_a", "caminho_b", "rotulo_a", "rotulo_b", "veredito"}),
                                  ("adjudicacao", adjudicacao, {"id", "caminho_a", "caminho_b", "rotulo_a", "rotulo_b",
                                                                "veredito_agente", "veredito_humano"})):
        if not colunas <= set(tabela.columns):
            raise ValueError(f"{nome}: colunas ausentes {sorted(colunas - set(tabela.columns))}")

    def chave(a, b):
        return tuple(sorted((a, b)))

    revistos = {chave(a, b) for a, b in zip(adjudicacao["caminho_a"], adjudicacao["caminho_b"])}
    resto = inspecao[[chave(a, b) not in revistos for a, b in zip(inspecao["caminho_a"], inspecao["caminho_b"])]].copy()
    resto["sequencial"] = pares_sequenciais(resto["caminho_a"], resto["caminho_b"])
    resto["id"] = ""
    humano = adjudicacao["veredito_humano"].fillna("").astype(str).str.strip()
    efetivo = adjudicacao.assign(veredito=np.where(humano != "", humano, adjudicacao["veredito_agente"]),
                                 sequencial=pares_sequenciais(adjudicacao["caminho_a"], adjudicacao["caminho_b"]))
    if "sequencial" in adjudicacao.columns:
        registrado = adjudicacao["sequencial"].map(_booleano_estrito).to_numpy()
        if not np.array_equal(registrado, efetivo["sequencial"].to_numpy()):
            raise ValueError("a coluna 'sequencial' da adjudicação não confere com os caminhos")
    colunas = ["id", "caminho_a", "caminho_b", "rotulo_a", "rotulo_b", "veredito", "sequencial"]
    todos = pd.concat([resto[colunas], efetivo[colunas]], ignore_index=True)
    todos["sequencial"] = todos["sequencial"].astype(bool)
    adjudicadas = audit.ligacoes_adjudicadas(todos, politica_inconclusivo, preventivas).rename(columns={"motivo": "tipo"})
    return pd.concat([ligacoes_v1[["caminho_a", "caminho_b", "tipo"]], adjudicadas], ignore_index=True)


def manifesto_aprovado(cfg: dict, raiz: pathlib.Path = RAIZ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Regenera, só a partir de artefatos versionados, o manifesto aprovado e as ligações que o definem.

    v1 congelada (`historico_manifestos.v1`) + `ligacoes_revisadas` com a política e as ligações preventivas
    de `config.yaml` → `revisar_manifesto`. Não grava nada; quem chama compara com o SHA-256 registrado.
    """
    rev = cfg["auditoria"]["revisao_ligacoes"]
    arquivos = rev["arquivos"]

    def ler(relativo):
        return pd.read_csv(raiz / relativo, dtype=str, keep_default_na=False)

    v1 = ler(cfg["dados"]["historico_manifestos"]["v1"]["arquivo"])
    ligacoes = ligacoes_revisadas(ler(arquivos["ligacoes_v1"]), ler(arquivos["inspecao_fase2"]),
                                  ler(arquivos["adjudicacao"]), rev["politica_inconclusivo"],
                                  rev.get("ligacoes_preventivas", []))
    return revisar_manifesto(v1, ligacoes, cfg["classes"]["ordem"]), ligacoes


# --------------------------------------------------------------------------- pré-processamento e tf.data
def carregar_imagem(caminho, lado: int):
    """Imagem pronta para a CNN (docs/METHODOLOGY.md D-040): tensor uint8 `lado`×`lado`×3 (RGB, 0–255).

    É a **única** função de leitura do treino, da validação, do teste e da inferência, com a mesma
    política para todas as classes e lotes: decodificação RGB e redimensionamento direto para o
    quadrado (sem preservar a proporção), bilinear com antialias, arredondado para uint8. As 6.510
    imagens 400×400 só mudam de escala. Nas 39 com outras dimensões, a folha inteira é preservada,
    sem faixas de preenchimento e sem recortar lesões periféricas, ao custo de uma deformação de
    proporção de até 1,74×.
    A normalização fica dentro de cada modelo, uma única vez (D-040/D-043): `Rescaling(1/255)` em M1/M2 e a
    normalização embutida das implementações oficiais da EfficientNetV2-S e da ConvNeXt Tiny, que esperam [0, 255].
    `caminho` pode ser str ou tensor de string (uso dentro de `tf.data`).
    """
    import tensorflow as tf

    imagem = tf.io.decode_image(tf.io.read_file(caminho), channels=3, expand_animations=False)
    imagem = tf.image.resize(imagem, (lado, lado), method="bilinear", antialias=True)
    return tf.cast(tf.round(tf.clip_by_value(imagem, 0.0, 255.0)), tf.uint8)


def criar_dataset(manifesto: pd.DataFrame, conjunto: str, classes: list[str], lado: int, lote: int,
                  semente: int, dir_imagens: str | os.PathLike, *, cache: bool | str = True,
                  liberar_teste: bool = False):
    """`tf.data` de um conjunto do manifesto: só imagens `incluida`, com rótulo inteiro na ordem de `classes`
    (entropia cruzada esparsa) e imagem float32 com pixels em [0, 255].

    Cada imagem passa por `carregar_imagem` (a mesma função da inferência). O cache guarda uint8, um quarto
    da memória do float32: cerca de 49 KB por imagem a 128 px e 147 KB a 224 px. Os 4.617 + 983 arquivos de
    treino e validação somam cerca de 0,27 GB a 128 px e 0,82 GB a 224 px. `cache=False` desliga o cache;
    uma string grava o cache em disco nesse caminho.
    Só o treino é embaralhado (semente fixa, nova ordem a cada época); validação e teste mantêm a ordem do
    manifesto. Não aplica augmentation: ela fica em camadas do modelo, ativas só no treino.
    **Trava do teste (R-07):** o conjunto de teste só é aberto com `liberar_teste=True`, reservado à
    avaliação final autorizada.
    O modelo recebe só pixels e rótulo: caminhos, grupos e metadados nunca viram entrada.
    """
    import tensorflow as tf

    if conjunto not in SPLITS:
        raise ValueError(f"conjunto inválido: {conjunto!r}")
    if conjunto == "teste" and not liberar_teste:
        raise PermissionError("o conjunto de teste só é aberto na avaliação final autorizada (R-07): use liberar_teste=True")
    selecao = manifesto[(manifesto["status"] == "incluida") & (manifesto["split"] == conjunto)]
    if selecao.empty:
        raise ValueError(f"nenhuma imagem incluída no conjunto {conjunto!r}")
    indice = {c: n for n, c in enumerate(classes)}
    desconhecidos = sorted(set(selecao["rotulo"]) - set(indice))
    if desconhecidos:
        raise ValueError(f"rótulos fora de `classes`: {desconhecidos}")
    caminhos = [caminho_seguro(dir_imagens, c) for c in selecao["caminho"]]
    ausentes = [str(c) for c in caminhos if not c.is_file()]
    if ausentes:
        raise FileNotFoundError(f"{len(ausentes)} imagens ausentes em {dir_imagens} (ex.: {ausentes[:3]})")
    rotulos = selecao["rotulo"].map(indice).to_numpy(dtype="int32")
    dados = tf.data.Dataset.from_tensor_slices(([str(c) for c in caminhos], rotulos))
    dados = dados.map(lambda c, r: (carregar_imagem(c, lado), r), num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    if cache is True:
        dados = dados.cache()
    elif isinstance(cache, str):
        dados = dados.cache(cache)
    if conjunto == "treino":
        dados = dados.shuffle(len(caminhos), seed=semente, reshuffle_each_iteration=True)
    dados = dados.map(lambda x, r: (tf.cast(x, tf.float32), r), num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    return dados.batch(lote).prefetch(tf.data.AUTOTUNE)


def pesos_de_classe(manifesto: pd.DataFrame, classes: list[str], conjunto: str = "treino") -> dict[int, float]:
    """Pesos "balanceados" n / (k · n_c), calculados **só** com as imagens incluídas do treino.

    Compensam o desbalanceamento (Gomose ≈ 6% das imagens) na perda; nunca usam validação ou teste.
    """
    contagem = manifesto.loc[(manifesto["status"] == "incluida") & (manifesto["split"] == conjunto), "rotulo"].value_counts()
    faltam = [c for c in classes if contagem.get(c, 0) == 0]
    if faltam:
        raise ValueError(f"classes sem imagens em {conjunto!r}: {faltam}")
    total = int(sum(contagem[c] for c in classes))
    return {n: total / (len(classes) * int(contagem[c])) for n, c in enumerate(classes)}


def verificar_imagens(manifesto: pd.DataFrame, dir_imagens: str | os.PathLike, apenas_incluidas: bool = True,
                      trabalhadores: int = 8) -> pd.DataFrame:
    """Confere tamanho e SHA-256 de cada imagem contra o manifesto (ex.: depois de extrair o pacote no Colab).

    Devolve só as linhas com problema (`ausente`, `tamanho` ou `sha256`); vazio significa tudo íntegro.
    """
    from concurrent.futures import ThreadPoolExecutor

    alvo = manifesto[manifesto["status"] == "incluida"] if apenas_incluidas else manifesto

    def conferir(linha):
        caminho = caminho_seguro(dir_imagens, linha.caminho)
        if not caminho.is_file():
            return (linha.caminho, "ausente")
        if caminho.stat().st_size != int(linha.bytes):
            return (linha.caminho, "tamanho")
        if sha256_arquivo(caminho) != linha.sha256:
            return (linha.caminho, "sha256")
        return None

    with ThreadPoolExecutor(max(1, trabalhadores)) as ex:
        problemas = [p for p in ex.map(conferir, alvo.itertuples(index=False)) if p is not None]
    return pd.DataFrame(problemas, columns=["caminho", "problema"])


_CLASSES_KERAS: dict = {}


def _simetria_d4_aleatoria():
    """Define (uma vez) a camada `SimetriaD4Aleatoria`. Import do Keras adiado para não pesar na linha de comando."""
    if "SimetriaD4Aleatoria" in _CLASSES_KERAS:
        return _CLASSES_KERAS["SimetriaD4Aleatoria"]
    import keras
    from keras import ops

    @keras.saving.register_keras_serializable(package="cajuvision")
    class SimetriaD4Aleatoria(keras.layers.Layer):
        """Aplica a cada imagem, **só no treino**, uma das 8 simetrias do quadrado (rotações de 90° e espelhamentos),
        todas com probabilidade 1/8: três sorteios independentes por imagem (espelhamento horizontal, espelhamento
        vertical e transposição). Sem interpolação, sem preenchimento e sem mudar cores; coerente com as
        recapturas giradas do próprio dataset (H-01). Exige entrada quadrada.

        Não usa `RandomFlip("horizontal_and_vertical")`: no Keras 3.13.2 esse modo aplica **o mesmo sorteio** aos
        dois eixos e só produz a identidade ou a rotação de 180° (verificado no código-fonte; METHODOLOGY §4.5).
        """

        def __init__(self, seed=None, **kwargs):
            super().__init__(**kwargs)
            self.seed = seed
            self.gerador = keras.random.SeedGenerator(seed)

        def build(self, input_shape):
            if input_shape[-3] is not None and input_shape[-3] != input_shape[-2]:
                raise ValueError(f"SimetriaD4Aleatoria exige imagem quadrada; recebeu {input_shape}")

        def call(self, x, training=None):
            if not training:
                return x
            sorteios = keras.random.uniform((ops.shape(x)[0], 3), seed=self.gerador) < 0.5

            def por_imagem(coluna):
                return ops.reshape(sorteios[:, coluna], (-1, 1, 1, 1))

            x = ops.where(por_imagem(0), ops.flip(x, axis=2), x)              # espelhamento horizontal (largura)
            x = ops.where(por_imagem(1), ops.flip(x, axis=1), x)              # espelhamento vertical (altura)
            return ops.where(por_imagem(2), ops.transpose(x, (0, 2, 1, 3)), x)  # transposição (diagonal principal)

        def compute_output_shape(self, input_shape):
            return input_shape

        def get_config(self):
            return {**super().get_config(), "seed": self.seed}

    _CLASSES_KERAS["SimetriaD4Aleatoria"] = SimetriaD4Aleatoria
    return SimetriaD4Aleatoria


def __getattr__(nome):
    # `ds.SimetriaD4Aleatoria` define e registra a camada no primeiro acesso (necessário antes de load_model).
    if nome == "SimetriaD4Aleatoria":
        return _simetria_d4_aleatoria()
    raise AttributeError(f"module {__name__!r} has no attribute {nome!r}")


# --------------------------------------------------------------------------- linha de comando
REGISTRO_AQUISICAO_ORIGINAL = "resultados/auditoria/aquisicao.csv"   # download de 2026-11-24 (histórico)


def caminho_registro_aquisicao(agora: dt.datetime | None = None) -> str:
    """Caminho padrão de um novo registro de aquisição, com carimbo UTC (nunca o registro original)."""
    agora = agora or dt.datetime.now(dt.timezone.utc)
    return f"resultados/auditoria/aquisicao_{agora.strftime('%Y%m%dT%H%M%SZ')}.csv"


def codigo_saida_aquisicao(registro: pd.DataFrame) -> int:
    """0 se todos os arquivos ficaram verificados (`baixado` ou `reutilizado`); 1 se a aquisição ficou incompleta."""
    return 0 if len(registro) and registro["status"].isin(["baixado", "reutilizado"]).all() else 1


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Aquisição verificada do subconjunto CCMT aprovado")
    parser.add_argument("comando", choices=["adquirir"])
    parser.add_argument("--trabalhadores", type=int, default=3)
    parser.add_argument("--intervalo", type=float, default=0.25, help="segundos mínimos entre requisições")
    parser.add_argument("--registro", default=None,
                        help="CSV do registro desta execução (padrão: novo arquivo com carimbo UTC; "
                             "um arquivo existente nunca é sobrescrito)")
    args = parser.parse_args()
    registro_destino = RAIZ / (args.registro or caminho_registro_aquisicao())
    if registro_destino.exists():
        parser.error(f"o registro {registro_destino} já existe e não será sobrescrito; indique outro --registro")

    cfg = ler_config()
    garantir_metadados(cfg)
    info, _, sub = preparar_subconjunto(cfg)
    print(f"Fonte verificada: dataset {info['id']} v{info['versao']} ({info['licenca']}); "
          f"subconjunto com {len(sub)} arquivos e {sub['bytes'].sum() / 1e6:.1f} MB", flush=True)
    print(comparar_contagens(sub, cfg["dados"]["fonte"]["contagens_esperadas"]).to_string(index=False), flush=True)

    inicio = time.monotonic()

    def progresso(n: int, total: int) -> None:
        if n % 250 == 0 or n == total:
            print(f"  {n}/{total} arquivos processados ({time.monotonic() - inicio:.0f} s)", flush=True)

    registro = baixar_arquivos(
        sub, RAIZ / cfg["dados"]["caminhos"]["brutos"],
        trabalhadores=args.trabalhadores, intervalo_s=args.intervalo, progresso=progresso,
    )
    sha = salvar_csv(registro, registro_destino, exclusivo=True)
    print(registro["status"].value_counts().to_string(), flush=True)
    print(f"Registro: {registro_destino.relative_to(RAIZ)} (SHA-256 {sha[:16]}…) | "
          f"duração {time.monotonic() - inicio:.0f} s", flush=True)
    codigo = codigo_saida_aquisicao(registro)
    if codigo:
        print(f"AQUISIÇÃO INCOMPLETA: {int((~registro['status'].isin(['baixado', 'reutilizado'])).sum())} "
              "arquivo(s) sem verificação. Execute novamente para retomar.", flush=True)
    return codigo


if __name__ == "__main__":
    raise SystemExit(_cli())
