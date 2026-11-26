"""Auditoria de dados do CajuVision: integridade, duplicatas, vazamento e diagnósticos de atalho.

Responsabilidades (AGENTS.md §8):
- reproduzir, a partir dos hashes publicados, a sobreposição entre os conjuntos oficiais do CCMT;
- inspecionar cada imagem (decodificação, formato, dimensões, canais, EXIF, codificação JPEG);
- detectar duplicatas exatas (arquivo e pixels) e quase-duplicatas (hash perceptual invariante
  às 8 simetrias do quadrado: rotações de 90° e espelhamentos);
- agrupar imagens relacionadas e aplicar a política de duplicatas aprovada;
- calcular características para diagnósticos leves de *shortcut learning*.

Nenhuma função altera ou remove arquivos brutos: exclusões são lógicas e registradas no manifesto.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import pathlib
import re

import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin, UnidentifiedImageError

TRANSFORMACOES_D4 = (
    "identidade", "rot90", "rot180", "rot270",
    "espelho", "espelho_rot90", "espelho_rot180", "espelho_rot270",
)
LADO_PHASH = 32            # imagem reduzida usada na DCT
LADO_BLOCO = 8             # bloco de baixas frequências → 64 bits
LADO_MINIATURA = 64        # miniatura para características visuais
LARGURA_BORDA = 4          # pixels da faixa periférica na miniatura (≈ 6% de cada lado)


# --------------------------------------------------------------------------- vazamento (metadados)
def classe_da_pasta(pasta: str) -> str:
    """Último segmento do caminho sem dígitos finais ('train_set/gumosis1714' → 'gumosis')."""
    return re.sub(r"\d+$", "", pasta.rstrip("/").split("/")[-1]).strip()


def conjuntos_oficiais_caju(tabela: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Separa, na listagem completa do CCMT, os conjuntos de caju usados na análise de vazamento."""
    prefixos = {
        "raw": "Raw Data/CCMT Dataset/Cashew/",
        "aumentado_treino": "CCMT Dataset-Augmented/Cashew/train_set/",
        "aumentado_teste": "CCMT Dataset-Augmented/Cashew/test_set/",
    }
    conjuntos = {}
    for nome, prefixo in prefixos.items():
        sub = tabela[tabela["pasta"].str.startswith(prefixo)].copy()
        if sub.empty:
            raise ValueError(f"conjunto vazio: {prefixo}")
        sub["classe"] = sub["pasta"].map(classe_da_pasta)
        conjuntos[nome] = sub
    return conjuntos


def comparar_conjuntos_por_hash(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Sobreposição exata (mesmo SHA-256) entre os conjuntos A e B.

    Relata contagens de arquivos e de hashes únicos, os arquivos de cada lado cujo hash existe no
    outro, a proporção sobre o total de arquivos de B (denominador explícito) e a quebra por classe de B.
    """
    for nome, df in (("a", a), ("b", b)):
        if not {"sha256", "classe"} <= set(df.columns):
            raise ValueError(f"conjunto {nome} precisa das colunas 'sha256' e 'classe'")
    comuns = set(a["sha256"]) & set(b["sha256"])
    b_em_a = b["sha256"].isin(comuns)
    classes_a = a.groupby("sha256")["classe"].agg(lambda s: frozenset(s))
    conflito = b[b_em_a].apply(lambda r: r["classe"] not in classes_a[r["sha256"]], axis=1)
    por_classe = (
        b.assign(coincide=b_em_a).groupby("classe")["coincide"].agg(["sum", "size"])
        .rename(columns={"sum": "coincidentes", "size": "total"})
        .assign(proporcao=lambda d: d["coincidentes"] / d["total"])
    )
    return {
        "arquivos_a": len(a), "hashes_unicos_a": a["sha256"].nunique(),
        "arquivos_b": len(b), "hashes_unicos_b": b["sha256"].nunique(),
        "hashes_unicos_coincidentes": len(comuns),
        "arquivos_a_com_hash_em_b": int(a["sha256"].isin(comuns).sum()),
        "arquivos_b_com_hash_em_a": int(b_em_a.sum()),
        "denominador": "arquivos_b",
        "proporcao_b": float(b_em_a.mean()),
        "coincidencias_com_classe_divergente": int(conflito.sum()) if len(conflito) else 0,
        "por_classe_b": por_classe,
    }


# --------------------------------------------------------------------------- hash perceptual
def _matriz_dct(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    c = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * x + 1) * k / (2 * n))
    c[0, :] /= np.sqrt(2.0)
    return c


_DCT = _matriz_dct(LADO_PHASH)


def _simetrias(a: np.ndarray):
    """As 8 simetrias do quadrado (grupo diedral D4), na ordem de TRANSFORMACOES_D4."""
    espelhada = np.fliplr(a)
    for base in (a, espelhada):
        for k in range(4):
            yield np.rot90(base, k)


def aplicar_simetria(imagem: Image.Image, indice: int) -> Image.Image:
    """Aplica a simetria `indice` (ver TRANSFORMACOES_D4) a uma imagem PIL, para visualização."""
    if not 0 <= indice < 8:
        raise ValueError("índice de simetria deve estar entre 0 e 7")
    if indice >= 4:
        imagem = imagem.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return imagem.rotate(90 * (indice % 4), expand=True)


def phash_d4(imagem: Image.Image) -> np.ndarray:
    """Hash perceptual (pHash, DCT) de 64 bits para cada uma das 8 simetrias da imagem.

    Implementação própria com NumPy e Pillow: escala de cinza → 32×32 (LANCZOS) → DCT-II 2D →
    bloco 8×8 de baixas frequências → bit = coeficiente > mediana do bloco.
    """
    cinza = np.asarray(
        imagem.convert("L").resize((LADO_PHASH, LADO_PHASH), Image.Resampling.LANCZOS), dtype=np.float64
    )
    hashes = np.empty(8, dtype=np.uint64)
    for i, a in enumerate(_simetrias(cinza)):
        bloco = (_DCT @ a @ _DCT.T)[:LADO_BLOCO, :LADO_BLOCO].ravel()
        bits = bloco > np.median(bloco)
        hashes[i] = np.packbits(bits).view(">u8")[0]
    return hashes


def hex_para_hashes(texto: str) -> np.ndarray:
    """Converte 'h0;h1;…;h7' (hex) no vetor de 8 inteiros de 64 bits."""
    partes = texto.split(";")
    if len(partes) != 8:
        raise ValueError("esperados 8 hashes separados por ';'")
    return np.array([int(p, 16) for p in partes], dtype=np.uint64)


def hashes_para_hex(hashes: np.ndarray) -> str:
    return ";".join(f"{int(h):016x}" for h in hashes)


def distancia_d4(h_a: np.ndarray, h_b: np.ndarray) -> tuple[int, int, str]:
    """Menor distância de Hamming entre A e B sob as 8 simetrias (simétrica em A e B).

    Devolve (distância, índice da simetria, lado em que ela é aplicada: 'b' ou 'a').
    """
    d_b = np.bitwise_count(h_b ^ h_a[0])
    d_a = np.bitwise_count(h_a ^ h_b[0])
    if d_b.min() <= d_a.min():
        return int(d_b.min()), int(d_b.argmin()), "b"
    return int(d_a.min()), int(d_a.argmin()), "a"


def pares_proximos(hashes: np.ndarray, limite: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Todos os pares (i < j) com distância D4 ≤ `limite`, além da distância ao vizinho mais próximo.

    `hashes` tem forma (n, 8). Complexidade O(n²·16) operações vetorizadas de popcount.
    Devolve (pares, vizinho): DataFrame com i, j, distancia, simetria, lado; e um vetor com a
    menor distância de cada imagem a qualquer outra.
    """
    hashes = np.asarray(hashes, dtype=np.uint64)
    if hashes.ndim != 2 or hashes.shape[1] != 8:
        raise ValueError("hashes deve ter forma (n, 8)")
    n = len(hashes)
    base = hashes[:, 0]
    vizinho = np.full(n, 64, dtype=np.int64)
    linhas_i, linhas_j, dists, sims, lados = [], [], [], [], []
    for i in range(n - 1):
        resto = hashes[i + 1:]
        d_b = np.bitwise_count(resto ^ base[i])                  # simetrias aplicadas a j
        d_a = np.bitwise_count(hashes[i][None, :] ^ base[i + 1:, None])  # simetrias aplicadas a i
        min_b, min_a = d_b.min(axis=1), d_a.min(axis=1)
        dmin = np.minimum(min_b, min_a).astype(np.int64)
        if len(dmin):
            vizinho[i] = min(vizinho[i], int(dmin.min()))
            vizinho[i + 1:] = np.minimum(vizinho[i + 1:], dmin)
        sel = np.nonzero(dmin <= limite)[0]
        for s in sel:
            usar_b = min_b[s] <= min_a[s]
            linhas_i.append(i)
            linhas_j.append(i + 1 + s)
            dists.append(int(dmin[s]))
            sims.append(int(d_b[s].argmin() if usar_b else d_a[s].argmin()))
            lados.append("b" if usar_b else "a")
    pares = pd.DataFrame({"i": linhas_i, "j": linhas_j, "distancia": dists, "simetria": sims, "lado": lados})
    return pares, vizinho


def agrupar(n: int, arestas: pd.DataFrame | list[tuple[int, int]]) -> np.ndarray:
    """Componentes conexos (union-find) de n itens ligados pelas arestas (i, j).

    Rótulos determinísticos: grupos numerados pela ordem do menor índice de cada componente.
    """
    pai = np.arange(n)

    def raiz(x: int) -> int:
        while pai[x] != x:
            pai[x] = pai[pai[x]]
            x = pai[x]
        return x

    pares = arestas[["i", "j"]].itertuples(index=False) if isinstance(arestas, pd.DataFrame) else arestas
    for i, j in pares:
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"aresta fora do intervalo: ({i}, {j})")
        ri, rj = raiz(int(i)), raiz(int(j))
        if ri != rj:
            pai[max(ri, rj)] = min(ri, rj)
    raizes = np.array([raiz(x) for x in range(n)])
    _, rotulos = np.unique(raizes, return_inverse=True)
    return rotulos


def diametro_grupos(grupos: np.ndarray, hashes: np.ndarray) -> pd.DataFrame:
    """Tamanho e maior distância D4 interna de cada grupo com 2+ membros (detecta encadeamento)."""
    linhas = []
    for g in np.unique(grupos):
        membros = np.nonzero(grupos == g)[0]
        if len(membros) < 2:
            continue
        diam = max(
            distancia_d4(hashes[a], hashes[b])[0] for k, a in enumerate(membros) for b in membros[k + 1:]
        )
        linhas.append({"grupo": int(g), "tamanho": len(membros), "diametro": diam})
    return pd.DataFrame(linhas, columns=["grupo", "tamanho", "diametro"])


# --------------------------------------------------------------------------- critérios de agrupamento
def indice_sequencial(nomes: pd.Series) -> np.ndarray:
    """Número sequencial no fim do nome do arquivo do CCMT ('leaf miner1101_.jpg' → 1101; sem número → -1).

    Usado só como evidência de ordem de aquisição no agrupamento (D-030); nunca como atributo de modelo.
    """
    numeros = nomes.str.extract(r"(\d+)_?\.[A-Za-z]+$", expand=False)
    return numeros.fillna(-1).astype(int).to_numpy()


def arestas_sequenciais(
    pastas: pd.Series, indices: np.ndarray, hashes: np.ndarray, limites: dict[int, int]
) -> pd.DataFrame:
    """Liga imagens da mesma pasta cujos índices diferem de Δ (chave de `limites`) e cuja distância
    pHash-D4 não passa do limite correspondente — evidência de recaptura em sequência.

    Devolve DataFrame com i, j, delta, distancia (i < j em posição na tabela).
    """
    if len(pastas) != len(indices) or len(indices) != len(hashes):
        raise ValueError("pastas, índices e hashes devem ter o mesmo tamanho")
    posicao = {(p, int(k)): n for n, (p, k) in enumerate(zip(pastas, indices)) if k >= 0}
    linhas = []
    for n, (p, k) in enumerate(zip(pastas, indices)):
        if k < 0:
            continue
        for delta, limite in limites.items():
            m = posicao.get((p, int(k) + int(delta)))
            if m is None:
                continue
            dist = distancia_d4(hashes[n], hashes[m])[0]
            if dist <= limite:
                linhas.append({"i": min(n, m), "j": max(n, m), "delta": int(delta), "distancia": dist})
    return pd.DataFrame(linhas, columns=["i", "j", "delta", "distancia"])


def detalhes_alta_frequencia(imagens: list, lado: int = 64, raio: int = 3) -> np.ndarray:
    """Para cada imagem (caminho ou PIL), versão em cinza lado×lado com as baixas frequências removidas
    (imagem − desfoque de caixa), centrada e de norma 1. Realça nervuras, lesões e textura,
    atenuando a silhueta — base da correlação de detalhes."""
    from PIL import ImageFilter

    saida = np.empty((len(imagens), lado, lado), dtype=np.float32)
    for n, item in enumerate(imagens):
        im = item if isinstance(item, Image.Image) else Image.open(item)
        cinza = im.convert("L").resize((lado, lado), Image.Resampling.LANCZOS)
        a = np.asarray(cinza, dtype=np.float32) - np.asarray(cinza.filter(ImageFilter.BoxBlur(raio)), dtype=np.float32)
        a -= a.mean()
        norma = float(np.linalg.norm(a))
        saida[n] = a / norma if norma > 0 else a
    return saida


def _simetria_array(a: np.ndarray, indice: int) -> np.ndarray:
    if indice >= 4:
        a = np.fliplr(a)
    return np.rot90(a, indice % 4)


def correlacao_detalhes(detalhes: np.ndarray, pares: pd.DataFrame) -> np.ndarray:
    """Correlação (−1 a 1) entre os detalhes de cada par, após alinhar pela simetria do pHash-D4.

    `pares` precisa de i, j, simetria e lado. Valores próximos de 1 indicam a mesma fotografia
    (eventualmente girada, espelhada ou recodificada); não tolera deslocamento nem zoom.
    """
    if not {"i", "j", "simetria", "lado"} <= set(pares.columns):
        raise ValueError("pares precisa das colunas i, j, simetria e lado")
    saida = np.empty(len(pares), dtype=np.float32)
    for n, r in enumerate(pares[["i", "j", "simetria", "lado"]].itertuples(index=False)):
        a, b = detalhes[r.i], detalhes[r.j]
        if r.lado == "b":
            b = _simetria_array(b, int(r.simetria))
        else:
            a = _simetria_array(a, int(r.simetria))
        saida[n] = float((a * b).sum())
    return saida


def similaridade_deslocada(
    detalhes: np.ndarray, i, j, max_desloc: int = 3, lote: int = 2000
) -> tuple[np.ndarray, np.ndarray]:
    """Correlação de detalhes tolerante a pequenos deslocamentos (evidência complementar de recaptura).

    Para cada par (i[k], j[k]), devolve o máximo da correlação de Pearson entre os detalhes de A e de B
    sobre as 8 simetrias D4 de B e todos os deslocamentos inteiros |dy|, |dx| ≤ `max_desloc`, calculada
    só na região sobreposta. Diferente de `correlacao_detalhes`, não depende da simetria escolhida pelo
    pHash e tolera o pequeno reenquadramento típico de fotos tiradas em sequência.

    Devolve (similaridade, alinhamento): alinhamento[k] = (simetria aplicada a B, dy, dx).
    Escore alto é **candidato** à revisão visual, não prova de mesma cena (docs/METHODOLOGY.md §4.12).
    """
    i, j = np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64)
    if i.shape != j.shape or i.ndim != 1:
        raise ValueError("i e j devem ser vetores 1D de mesmo tamanho")
    if detalhes.ndim != 3 or detalhes.shape[1] != detalhes.shape[2]:
        raise ValueError("detalhes deve ter forma (n, lado, lado)")
    lado = detalhes.shape[1]
    if not 0 <= max_desloc < lado // 2:
        raise ValueError("max_desloc fora do intervalo")
    melhor = np.full(len(i), -1.0, dtype=np.float32)
    alinhamento = np.zeros((len(i), 3), dtype=np.int16)
    for ini in range(0, len(i), lote):
        fim = min(ini + lote, len(i))
        a_todos = detalhes[i[ini:fim]].astype(np.float32)
        b_base = detalhes[j[ini:fim]].astype(np.float32)
        for s in range(8):
            b_todos = np.rot90(np.flip(b_base, axis=2) if s >= 4 else b_base, s % 4, axes=(1, 2))
            for dy in range(-max_desloc, max_desloc + 1):
                for dx in range(-max_desloc, max_desloc + 1):
                    a = a_todos[:, max(0, dy):lado + min(0, dy), max(0, dx):lado + min(0, dx)]
                    b = b_todos[:, max(0, -dy):lado + min(0, -dy), max(0, -dx):lado + min(0, -dx)]
                    a = a - a.mean(axis=(1, 2), keepdims=True)
                    b = b - b.mean(axis=(1, 2), keepdims=True)
                    denom = np.sqrt((a * a).sum(axis=(1, 2)) * (b * b).sum(axis=(1, 2)))
                    r = np.where(denom > 0, (a * b).sum(axis=(1, 2)) / np.where(denom > 0, denom, 1), 0.0)
                    trecho = melhor[ini:fim]
                    sobe = r > trecho
                    trecho[sobe] = r[sobe]
                    alinhamento[ini:fim][sobe] = (s, dy, dx)
    return melhor, alinhamento


# --------------------------------------------------------------------------- vereditos de inspeção
VEREDITOS_LIGAM = {"mesma_origem", "mesma_cena_provavel"}       # correspondência fotográfica
VEREDITOS_NAO_LIGAM = {"distintas"}
VEREDITOS_INCONCLUSIVOS = {"incerto", "inconclusivo"}


def ligacoes_adjudicadas(vereditos: pd.DataFrame, politica_inconclusivo: str, preventivas=()) -> pd.DataFrame:
    """Converte vereditos visuais **explícitos** em ligações de agrupamento (docs/METHODOLOGY.md D-036).

    - `mesma_origem` / `mesma_cena_provavel` → liga (mesma cena fotográfica; não afirma identidade de planta);
    - `distintas` → não liga (e não desfaz ligações automáticas: o agrupamento excessivo é conservador);
    - `incerto` / `inconclusivo` (só entre rótulos iguais; entre rótulos diferentes nunca liga, pois
      isolaria imagens sem evidência de conflito), conforme `politica_inconclusivo`:
        * `"ligar"` — liga todos, por precaução;
        * `"ligar_sequenciais"` — liga só os pares da mesma pasta com Δ do número do arquivo ≤ 2 (coluna
          booleana `sequencial`), onde a calibração mostrou que recapturas predominam (§4.8);
        * `"nao_ligar"` — não liga; o risco residual fica registrado.
    `preventivas`: ids (coluna `id`) de pares **inconclusivos** de mesmo rótulo que o responsável decidiu ligar
    por precaução, independentemente da política (D-041, opção C+). A ligação não afirma correspondência
    fotográfica: o veredito continua `inconclusivo` e o motivo registra a decisão preventiva.
    Qualquer outro valor levanta ValueError: nenhum veredito é inferido por exclusão.
    Devolve caminho_a, caminho_b e motivo das ligações aceitas.
    """
    if politica_inconclusivo not in ("ligar", "ligar_sequenciais", "nao_ligar"):
        raise ValueError("politica_inconclusivo deve ser 'ligar', 'ligar_sequenciais' ou 'nao_ligar'")
    obrigatorias = {"caminho_a", "caminho_b", "rotulo_a", "rotulo_b", "veredito"}
    if politica_inconclusivo == "ligar_sequenciais":
        obrigatorias.add("sequencial")
    preventivas = set(preventivas)
    if preventivas:
        obrigatorias.add("id")
    if not obrigatorias <= set(vereditos.columns):
        raise ValueError(f"colunas ausentes: {sorted(obrigatorias - set(vereditos.columns))}")
    if politica_inconclusivo == "ligar_sequenciais" and not pd.api.types.is_bool_dtype(vereditos["sequencial"]):
        # um CSV lido como texto traria "False", que astype(bool) converteria em True
        raise ValueError("a coluna 'sequencial' deve ser booleana (converta 'True'/'False' lidos de CSV)")
    validos = VEREDITOS_LIGAM | VEREDITOS_NAO_LIGAM | VEREDITOS_INCONCLUSIVOS
    desconhecidos = sorted(set(vereditos["veredito"]) - validos)
    if desconhecidos:
        raise ValueError(f"vereditos desconhecidos ou vazios: {desconhecidos}")
    liga = vereditos["veredito"].isin(VEREDITOS_LIGAM)
    inconclusivo = vereditos["veredito"].isin(VEREDITOS_INCONCLUSIVOS) & (vereditos["rotulo_a"] == vereditos["rotulo_b"])
    if politica_inconclusivo == "ligar":
        liga |= inconclusivo
    elif politica_inconclusivo == "ligar_sequenciais":
        liga |= inconclusivo & vereditos["sequencial"].astype(bool)
    preventiva = pd.Series(False, index=vereditos.index)
    if preventivas:
        faltam = sorted(preventivas - set(vereditos["id"]))
        if faltam:
            raise ValueError(f"ligações preventivas com ids inexistentes: {faltam}")
        preventiva = vereditos["id"].isin(preventivas)
        if (vereditos["id"][preventiva].duplicated()).any():
            raise ValueError("ids de ligações preventivas repetidos nos vereditos")
        if not inconclusivo[preventiva].all():
            # só pares inconclusivos de mesmo rótulo: uma ligação preventiva nunca contradiz um veredito
            # explícito nem isola imagens de classes diferentes
            raise ValueError("ligação preventiva só se aplica a pares inconclusivos de mesmo rótulo")
        liga |= preventiva
    aceitas = vereditos.loc[liga, ["caminho_a", "caminho_b", "veredito"]]
    motivo = np.select(
        [aceitas["veredito"].isin(VEREDITOS_LIGAM).to_numpy(), preventiva[liga].to_numpy()],
        ["adjudicado_mesma_cena", "adjudicado_inconclusivo_preventivo"],
        "adjudicado_inconclusivo_precaucao",
    )
    return pd.DataFrame({"caminho_a": aceitas["caminho_a"].to_numpy(), "caminho_b": aceitas["caminho_b"].to_numpy(),
                         "motivo": motivo})


# --------------------------------------------------------------------------- inspeção de imagens
def caracteristicas_visuais(rgb: Image.Image) -> dict[str, float]:
    """Estatísticas de cor de uma miniatura 64×64: periferia (4 faixas), centro e global.

    Usadas na EDA (condições de aquisição) e nos diagnósticos de atalho. Nunca usam rótulos ou nomes.
    """
    mini = rgb.resize((LADO_MINIATURA, LADO_MINIATURA), Image.Resampling.BOX)
    a = np.asarray(mini, dtype=np.float64) / 255.0
    hsv = np.asarray(mini.convert("HSV"), dtype=np.float64) / 255.0
    b, n = LARGURA_BORDA, LADO_MINIATURA
    regioes = {
        "borda_sup": a[:b, :], "borda_inf": a[-b:, :], "borda_esq": a[:, :b], "borda_dir": a[:, -b:],
        "centro": a[n // 4: 3 * n // 4, n // 4: 3 * n // 4],
    }
    feats: dict[str, float] = {}
    for nome, reg in regioes.items():
        pixels = reg.reshape(-1, 3)
        for c, canal in enumerate("rgb"):
            feats[f"{nome}_{canal}_media"] = float(pixels[:, c].mean())
            feats[f"{nome}_{canal}_desvio"] = float(pixels[:, c].std())
    borda = np.zeros((n, n), dtype=bool)
    borda[:b, :] = borda[-b:, :] = borda[:, :b] = borda[:, -b:] = True
    s, v = hsv[..., 1], hsv[..., 2]
    centro = (slice(n // 4, 3 * n // 4), slice(n // 4, 3 * n // 4))
    feats.update(
        borda_s_media=float(s[borda].mean()),
        borda_v_media=float(v[borda].mean()),
        borda_frac_clara=float(((v > 0.85) & (s < 0.20))[borda].mean()),
        borda_frac_escura=float((v < 0.15)[borda].mean()),
        centro_s_media=float(s[centro].mean()),
        centro_v_media=float(v[centro].mean()),
        brilho_medio=float(v.mean()),
        saturacao_media=float(s.mean()),
    )
    return feats


def _exif(imagem: Image.Image) -> dict:
    exif = imagem.getexif()
    sub = exif.get_ifd(0x8769) if exif else {}
    return {
        "exif_presente": bool(len(exif)),
        "exif_n_tags": len(exif) + len(sub),
        "exif_fabricante": str(exif.get(271, "") or "").strip(),
        "exif_modelo": str(exif.get(272, "") or "").strip(),
        "exif_software": str(exif.get(305, "") or "").strip(),
        "exif_orientacao": int(exif.get(274, 0) or 0),
        "exif_data_original": str(sub.get(36867, "") or exif.get(306, "") or "").strip(),
    }


def inspecionar_imagem(caminho: str | pathlib.Path) -> dict:
    """Decodifica integralmente um arquivo e extrai integridade, formato, dimensões, EXIF,
    parâmetros de codificação, SHA-256 do arquivo e dos pixels, pHash D4 e características visuais.

    Nunca levanta exceção por imagem individual. Distingue dois tipos de falha no campo `erro`:
    - `acesso: ...` — o arquivo não pôde ser lido (ausente, sem permissão); bytes e SHA-256 ficam vazios;
    - `decodificacao: ...` — o arquivo foi lido, mas não é uma imagem íntegra.
    """
    try:
        dados = pathlib.Path(caminho).read_bytes()
    except OSError as e:
        return {"bytes": 0, "sha256": "", "valido": False, "erro": f"acesso: {type(e).__name__}: {e}"}
    r: dict = {"bytes": len(dados), "sha256": hashlib.sha256(dados).hexdigest(), "valido": False, "erro": ""}
    try:
        with Image.open(io.BytesIO(dados)) as im:
            im.verify()  # checagem estrutural
        with Image.open(io.BytesIO(dados)) as im:
            im.load()    # decodificação completa (falha em arquivo truncado)
            r.update(
                formato=im.format or "", modo=im.mode, largura=im.width, altura=im.height,
                canais=len(im.getbands()), tem_icc="icc_profile" in im.info,
                progressivo=bool(im.info.get("progressive") or im.info.get("progression")),
                dpi=str(im.info.get("dpi", "")),
            )
            r.update(_exif(im))
            if im.format == "JPEG":
                tabelas = getattr(im, "quantization", None) or {}
                r["jpeg_tabela_lum_media"] = float(np.mean(tabelas[0])) if 0 in tabelas else float("nan")
                r["jpeg_subamostragem"] = int(JpegImagePlugin.get_sampling(im))
            else:
                r["jpeg_tabela_lum_media"], r["jpeg_subamostragem"] = float("nan"), -1
            r["sha256_pixels"] = hashlib.sha256(
                f"{im.mode}|{im.width}x{im.height}|".encode() + im.tobytes()
            ).hexdigest()
            rgb = im.convert("RGB")
            r["phash_d4"] = hashes_para_hex(phash_d4(rgb))
            r.update(caracteristicas_visuais(rgb))
            r["valido"] = True
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as e:
        r["erro"] = f"decodificacao: {type(e).__name__}: {e}"
    return r


def inspecionar_imagens(caminhos: list[pathlib.Path], trabalhadores: int = 4) -> pd.DataFrame:
    """Aplica `inspecionar_imagem` a todos os caminhos (ordem preservada)."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=trabalhadores) as ex:
        return pd.DataFrame(list(ex.map(inspecionar_imagem, caminhos)))


# --------------------------------------------------------------------------- evidência visual
def salvar_folha_de_pares(
    pares: pd.DataFrame, base: str | pathlib.Path, destino: str | pathlib.Path, titulo: str, rodape: str,
    lado: int = 140,
) -> pathlib.Path:
    """Gera uma folha de contato (PNG ou JPEG, conforme a extensão) com os pares lado a lado,
    para revisão humana dos vereditos.

    A imagem B (ou A, conforme a coluna `lado`) é alinhada pela simetria indicada. Colunas exigidas:
    caminho_a, caminho_b, distancia, simetria, lado, rotulo_a, rotulo_b. Opcionais: `veredito` e
    `texto_extra` (linhas adicionais separadas por '\\n', ex.: escore, fundamento e ação recomendada).
    O rodapé (créditos e licença) é quebrado em linhas para caber inteiro na largura da folha.
    """
    from PIL import ImageDraw, ImageFont

    obrigatorias = {"caminho_a", "caminho_b", "distancia", "simetria", "lado", "rotulo_a", "rotulo_b"}
    if not obrigatorias <= set(pares.columns):
        raise ValueError(f"colunas ausentes: {sorted(obrigatorias - set(pares.columns))}")
    base, destino = pathlib.Path(base), pathlib.Path(destino)
    fundo, tinta, alerta = (247, 244, 234), (25, 83, 68), (215, 38, 61)
    try:  # DejaVu Sans (distribuída com o matplotlib) cobre os acentos do português
        from matplotlib import font_manager

        fonte = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 12)
    except (ImportError, OSError):
        fonte = ImageFont.load_default(size=13)
    extra = "texto_extra" in pares.columns
    n_linhas = 5 + (max((len(str(t).split("\n")) for t in pares["texto_extra"]), default=0) if extra else 0)
    alt_linha, larg_txt, topo = max(lado, 6 + n_linhas * 18) + 12, (520 if extra else 360), 34
    largura = 2 * lado + 24 + larg_txt
    medida = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    linhas_rodape = _quebrar_texto(rodape, fonte, largura - 16, medida)
    folha = Image.new("RGB", (largura, topo + len(pares) * alt_linha + 10 + 18 * len(linhas_rodape)), fundo)
    d = ImageDraw.Draw(folha)
    d.text((8, 8), titulo, fill=tinta, font=fonte)
    for k, r in enumerate(pares.itertuples(index=False)):
        y = topo + k * alt_linha
        for col, (caminho, aplica) in enumerate(((r.caminho_a, r.lado == "a"), (r.caminho_b, r.lado == "b"))):
            with Image.open(base / caminho) as im:
                im = im.convert("RGB")
                if aplica and int(r.simetria):
                    im = aplicar_simetria(im, int(r.simetria))
                im.thumbnail((lado, lado))
                folha.paste(im, (8 + col * (lado + 6) + (lado - im.width) // 2, y + (lado - im.height) // 2))
        x = 2 * lado + 22
        conflito = r.rotulo_a != r.rotulo_b
        linhas = [f"d = {r.distancia} bits  ({TRANSFORMACOES_D4[int(r.simetria)]})",
                  f"A: {r.caminho_a}", f"B: {r.caminho_b}", f"rótulos: {r.rotulo_a} / {r.rotulo_b}"]
        if "veredito" in pares.columns:
            linhas.append(f"veredito: {getattr(r, 'veredito')}")
        if extra:
            linhas += [t for t in str(getattr(r, "texto_extra")).split("\n") if t]
        for n, texto in enumerate(linhas):
            d.text((x, y + 6 + n * 18), texto, font=fonte, fill=alerta if (conflito and n == 3) else tinta)
    for n, texto in enumerate(linhas_rodape):
        d.text((8, folha.height - 8 - 18 * (len(linhas_rodape) - n)), texto, fill=tinta, font=fonte)
    destino.parent.mkdir(parents=True, exist_ok=True)
    jpeg = {"quality": 85} if destino.suffix.lower() in (".jpg", ".jpeg") else {}
    folha.save(destino, optimize=True, **jpeg)   # JPEG reduz muito o tamanho de folhas com fotografias
    return destino


def _quebrar_texto(texto: str, fonte, largura_px: int, desenho) -> list[str]:
    """Quebra `texto` (respeitando '\\n') em linhas que cabem em `largura_px` com a fonte dada."""
    linhas = []
    for paragrafo in texto.split("\n"):
        atual = ""
        for palavra in paragrafo.split(" "):
            tentativa = f"{atual} {palavra}".strip()
            if atual and desenho.textlength(tentativa, font=fonte) > largura_px:
                linhas.append(atual)
                atual = palavra
            else:
                atual = tentativa
        linhas.append(atual)
    return linhas


# --------------------------------------------------------------------------- política de duplicatas
def aplicar_politica_duplicatas(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica a política aprovada a imagens inválidas e duplicatas exatas (arquivo e pixels).

    - inválida → excluída;
    - duplicatas exatas com o mesmo rótulo → mantém a de menor `caminho` (critério determinístico)
      e exclui as demais, apontando a representante em `duplicata_de`;
    - duplicatas exatas com rótulos conflitantes → exclui todas.
    Quase-duplicatas não são tratadas aqui: viram grupos (não são excluídas).

    As duplicatas formam **classes de equivalência** pela união de "mesmo SHA-256 de arquivo" e "mesmo
    SHA-256 de pixels", calculadas antes de qualquer decisão de rótulo. Assim, uma recodificação dos
    mesmos pixels nunca escapa da exclusão de um conflito detectado pelo hash do arquivo (auditoria A08).
    O motivo informa se a imagem coincide com a representante (ou, num conflito, com outra imagem da
    classe) no arquivo (`duplicata_exata_arquivo_*`) ou só nos pixels (`duplicata_exata_pixels_*`).
    """
    obrigatorias = {"caminho", "rotulo", "sha256", "sha256_pixels", "valido", "erro"}
    if not obrigatorias <= set(df.columns):
        raise ValueError(f"colunas ausentes: {sorted(obrigatorias - set(df.columns))}")
    out = df.copy()
    out["status"], out["motivo"], out["duplicata_de"] = "incluida", "", ""
    invalida = ~out["valido"].astype(bool)
    out.loc[invalida, "status"] = "excluida"
    out.loc[invalida, "motivo"] = "imagem_invalida: " + out.loc[invalida, "erro"].astype(str)

    validas = out[~invalida]
    for coluna in ("sha256", "sha256_pixels", "caminho"):
        vazias = validas[coluna].isna() | (validas[coluna].astype(str).str.strip() == "")
        if vazias.any():
            raise ValueError(f"{int(vazias.sum())} imagens válidas sem '{coluna}'")
    posicao = {indice: n for n, indice in enumerate(validas.index)}
    arestas = []
    for coluna in ("sha256", "sha256_pixels"):
        for _, bloco in validas.groupby(coluna):
            membros = [posicao[x] for x in bloco.index]
            arestas += [(membros[0], outro) for outro in membros[1:]]
    componente = agrupar(len(validas), arestas)

    for c in np.unique(componente):
        bloco = validas[componente == c]
        if len(bloco) < 2:
            continue
        if bloco["rotulo"].nunique() > 1:
            repetido = bloco["sha256"].map(bloco["sha256"].value_counts()) > 1   # coincide com outra no arquivo
            out.loc[bloco.index, "status"] = "excluida"
            out.loc[bloco.index, "motivo"] = [
                f"duplicata_exata_{'arquivo' if r else 'pixels'}_rotulos_conflitantes" for r in repetido]
            continue
        rep = bloco.loc[bloco["caminho"] == bloco["caminho"].min()].iloc[0]
        outros = bloco[bloco["caminho"] != rep["caminho"]]
        tipo = np.where(outros["sha256"] == rep["sha256"], "arquivo", "pixels")
        out.loc[outros.index, "status"] = "excluida"
        out.loc[outros.index, "motivo"] = [f"duplicata_exata_{t}_mesmo_rotulo" for t in tipo]
        out.loc[outros.index, "duplicata_de"] = rep["caminho"]
    return out


# --------------------------------------------------------------------------- diagnósticos de atalho
def diagnostico_atalho(
    x_treino: np.ndarray, y_treino: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, semente: int
) -> pd.DataFrame:
    """Treina classificadores leves em `treino` e mede em `validação` (o teste nunca é usado).

    Compara regressão logística (linear) e gradient boosting de histogramas (não linear) com o
    baseline majoritário (classe mais frequente no treino). Resultado é indício, não prova causal.
    """
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if len(x_treino) != len(y_treino) or len(x_val) != len(y_val):
        raise ValueError("características e rótulos com tamanhos diferentes")
    modelos = {
        "baseline_majoritario": DummyClassifier(strategy="most_frequent"),
        "regressao_logistica": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced", random_state=semente)
        ),
        "gradient_boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=semente),
    }
    linhas = []
    for nome, modelo in modelos.items():
        modelo.fit(x_treino, y_treino)
        pred = modelo.predict(x_val)
        linhas.append(
            {
                "modelo": nome,
                "acuracia": accuracy_score(y_val, pred),
                "acuracia_balanceada": balanced_accuracy_score(y_val, pred),
                "f1_macro": f1_score(y_val, pred, average="macro", zero_division=0),
            }
        )
    return pd.DataFrame(linhas)
