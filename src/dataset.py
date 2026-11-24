"""Obtenção verificada do CCMT, manifesto e divisão experimental do CajuVision.

Responsabilidades (AGENTS.md §8):
- ler e verificar os metadados públicos do CCMT (Mendeley Data);
- baixar seletivamente o subconjunto aprovado, com verificação de tamanho e SHA-256;
- gravar e ler o manifesto (`dados/manifest.csv`);
- dividir os dados de forma agrupada e aproximadamente estratificada.

O pipeline `tf.data` será acrescentado na Fase 3. Uso por linha de comando (download):
    python -m src.dataset adquirir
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
    timeout_s: float = 60.0,
    dormir: Callable[[float], None] = time.sleep,
    relogio: Callable[[], float] = time.monotonic,
    semente: int = 42,
    progresso: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Baixa ou reaproveita cada arquivo, verificando tamanho e SHA-256 antes de gravar.

    - Retomável e idempotente: arquivo local íntegro é reaproveitado sem requisição.
    - Arquivo local divergente é preservado com sufixo `.divergente` e baixado novamente.
    - Erros 408/425/429/5xx e falhas de rede são retentados com backoff exponencial
      e respeito ao cabeçalho Retry-After; outros erros HTTP não são retentados.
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
            preservado = alvo.with_name(alvo.name + ".divergente")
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
                dormir(min(espera_maxima_s, max(retry or 0.0, backoff(tentativa))))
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


def salvar_csv(df: pd.DataFrame, caminho: str | os.PathLike) -> str:
    """Grava CSV UTF-8 com finais de linha LF e devolve o SHA-256 do arquivo gravado."""
    caminho = pathlib.Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, encoding="utf-8", lineterminator="\n")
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

    Garantias: incluídas têm split; excluídas/isoladas não têm; nenhum grupo, SHA-256 de arquivo
    ou SHA-256 de pixels aparece em mais de um conjunto; todas as classes aparecem em cada conjunto.
    """
    problemas = []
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


# --------------------------------------------------------------------------- linha de comando
def _cli() -> None:
    parser = argparse.ArgumentParser(description="Aquisição verificada do subconjunto CCMT aprovado")
    parser.add_argument("comando", choices=["adquirir"])
    parser.add_argument("--trabalhadores", type=int, default=3)
    parser.add_argument("--intervalo", type=float, default=0.25, help="segundos mínimos entre requisições")
    parser.add_argument("--registro", default="resultados/auditoria/aquisicao.csv")
    args = parser.parse_args()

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
    sha = salvar_csv(registro, RAIZ / args.registro)
    print(registro["status"].value_counts().to_string(), flush=True)
    print(f"Registro: {args.registro} (SHA-256 {sha[:16]}…) | duração {time.monotonic() - inicio:.0f} s", flush=True)


if __name__ == "__main__":
    _cli()
