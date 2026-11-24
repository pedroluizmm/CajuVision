# METHODOLOGY — Decisões científicas, arquiteturais e experimentais

Documento de referência da metodologia do CajuVision. Contém:
- decisões **aprovadas** pelo responsável (§2);
- correções ao plano original (§3);
- evidências verificadas, com método (§4);
- limitações (§5);
- regras de inferência e reporte (§6);
- hipóteses a testar (§7);
- pendências a definir antes dos treinamentos definitivos (§8);
- requisitos da entrega acadêmica (§9).

**Marcadores de status:** **[V]** fato verificado na fonte · **[H]** hipótese a testar · **[P]** proposta ainda não aprovada · **[R]** resultado experimental.
Nenhuma decisão entra na §2 sem aprovação explícita do responsável (AGENTS.md §3).

---

## 1. Objetivo e escopo

Investigar, com rigor experimental, a viabilidade de CNNs (TensorFlow/Keras) para classificar imagens de 5 condições fitossanitárias do cajueiro, usando o subconjunto raw de caju do dataset CCMT (REFERENCES.md R01).
O resultado é uma **classificação experimental para apoio à triagem**, não um diagnóstico agronômico.

---

## 2. Registro de decisões

Origem das decisões: aprovações do responsável em 2026-11-24.
- D-001 a D-018: relatório da Fase 0.
- D-019 a D-021: revisão da Fase 1.
- D-022 a D-028: autorização da Fase 2.

As decisões técnicas tomadas durante a Fase 2 (D-029 em diante) foram implementadas dentro dessa autorização e **aguardam revisão**.

| ID | Decisão | Status |
|---|---|---|
| D-001 | Usar **exclusivamente** o subconjunto `Raw Data/CCMT Dataset/Cashew` na V1. Nunca usar o split oficial "CCMT Dataset-Augmented" (§4.2). Não combinar datasets na V1 | Aprovada |
| D-002 | Manter as 5 classes do CCMT; mapeamento pasta original → rótulo canônico em `config.yaml` | Aprovada |
| D-003 | Registrar como limitações a ausência de oídio, o domínio geográfico (Gana) e a ausência de identificadores de planta e propriedade (§5) | Aprovada |
| D-004 | Download seletivo dos arquivos com verificação SHA-256, na Fase 2 | Aprovada |
| D-005 | Split agrupado e estratificado, inicialmente 70/15/15 | Aprovada |
| D-006 | Investigar duplicatas exatas, quase-duplicatas, vazamento e *shortcut learning* | Aprovada |
| D-007 | Arquitetura modular simplificada: `src/dataset.py`, `src/audit.py`, `src/evaluation.py`, `src/inference.py`, criados apenas quando tiverem código útil (substitui `models.py`/`training.py` do plano) | Aprovada |
| D-008 | Construção, compilação e treinamento das CNNs explicitamente visíveis no notebook | Aprovada |
| D-009 | Um JSON de metadados por modelo (`modelos/<id>.json`), versionado independentemente dos pesos (`.keras`, não versionados) | Aprovada |
| D-010 | TensorFlow/Keras | Aprovada |
| D-011 | Treinamento em GPU no Google Colab; desenvolvimento e testes locais em CPU | Aprovada |
| D-012 | Correções do PDF registradas neste documento (§3), sem alterar o original | Aprovada |
| D-013 | `AGENTS.md` como fonte central das diretrizes; `CLAUDE.md` referencia `AGENTS.md` | Aprovada |
| D-014 | Biblioteca local `referencias/` preservada e ignorada pelo Git | Aprovada |
| D-015 | Priorização P0/P1/P2 (AGENTS.md §5); atividades P2 não podem atrasar P0/P1 | Aprovada |
| D-016 | M1 (CNN baseline), M2 (CNN regularizada) e M3 (Transfer Learning) como propostas principais | Aprovada |
| D-017 | CADI AI e AlAsiri-Ali somente como referências de estudo; não copiar, adaptar, incorporar nem executar código | Aprovada |
| D-018 | Notebook suficientemente autocontido para o AVA, sem depender de repositório privado, de arquivos ignorados ou de recursos inacessíveis ao professor (§9) | Aprovada |
| D-019 | Versões fixadas iguais às do runtime Google Colab 2026.10: tensorflow 2.21.0, keras 3.13.2, numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, matplotlib 3.10.0, pillow 11.3.0, PyYAML 6.0.3, pytest 8.4.2; diferenças transitivas documentadas (§4.4) | Aprovada |
| D-020 | `requirements-dev.txt` separado para dependências só locais (`ipykernel`), para não substituir o kernel do Colab | Aprovada |
| D-021 | Rótulo canônico `gummosis` para a pasta original `gumosis`, preservada como `rotulo_original` no manifesto | Aprovada |
| D-022 | Hash perceptual implementado só com NumPy e Pillow | Aprovada |
| D-023 | Política de duplicatas: (a) exatas com mesmo rótulo → manter uma representante por critério determinístico e registrar as relacionadas; (b) exatas com rótulos conflitantes → excluir todas; (c) quase-duplicatas → agrupar, sem excluir; (d) quase-duplicatas com rótulos conflitantes → inspeção visual, sem correção de rótulo, isolando os casos ambíguos. Exclusões só lógicas, registradas no manifesto | Aprovada |
| D-024 | Criação de `CajuVision.ipynb` na Fase 2, com as Seções 1 e 2 | Aprovada |
| D-025 | `.gitattributes` para normalizar finais de linha (LF) | Aprovada |
| D-026 | Download e auditoria completa do subconjunto raw de caju (6.549 imagens) | Aprovada |
| D-027 | Diagnósticos leves de *shortcut learning* usando só treino e validação, sem treinamento definitivo de CNNs | Aprovada |
| D-028 | Divisão 70/15/15, semente 42, agrupada e aproximadamente estratificada; a independência dos grupos tem prioridade sobre percentuais exatos; divisão preservada para todos os modelos | Aprovada |
| D-029 | Aquisição **arquivo a arquivo** pelas URLs oficiais de download, porque não há download oficial seletivo por pasta (R35, R36). Até 3 conexões, intervalo mínimo de 0,25 s, backoff exponencial, `Retry-After`, verificação de tamanho e SHA-256, gravação atômica e retomada (§4.6) | Implementada — aguarda revisão |
| D-030 | **Critério de agrupamento** (§4.8): ligam-se duas imagens se ocorrer (a) mesma pasta, Δ do número do arquivo = 1 e pHash-D4 ≤ 14; (b) mesma pasta, Δ = 2 e pHash-D4 ≤ 6; (c) correlação de detalhes ≥ 0,8; ou (d) conflito confirmado na inspeção visual. Grupos = componentes conexos. O número do arquivo é usado **só** como evidência de ordem de captura, nunca como atributo de modelo. Alternativa mais estrita para revisão: Δ = 1 com pHash ≤ 10 | Implementada — aguarda revisão |
| D-031 | Grupos com rótulos mistos são **isolados por inteiro** (status `isolada`), para tratar cadeias transitivas de forma conservadora | Implementada — aguarda revisão |
| D-032 | Duplicatas por conteúdo de pixels recebem o mesmo tratamento das duplicatas exatas de arquivo. A representante é a de menor caminho relativo | Implementada — aguarda revisão |
| D-033 | Gráficos: classes identificadas por eixo e painéis, nunca só por cor; paleta derivada da marca e validada (§4.9) | Implementada — aguarda revisão |
| D-034 | Divisão com `StratifiedGroupKFold` (20 dobras, embaralhamento, semente 42), reunindo as dobras 14/3/3. O manifesto é **congelado** pelo SHA-256 registrado em `config.yaml`; o notebook regenera a divisão e exige igualdade byte a byte | Implementada — aguarda revisão |
| D-035 | Diagnósticos de atalho com regressão logística e *gradient boosting* de histogramas (pesos balanceados), comparando três conjuntos de atributos (aquisição, periferia e centro como controle) ao baseline majoritário do treino | Implementada — aguarda revisão |

---

## 3. Errata do plano original

Plano: `CajuVision_Plano_de_Projeto.pdf` (SHA-256 `54c086315618faeec523853aacc44e8e1340195071020ad49e26afe6b1b386b2`, não modificado).

| ID | Página | O plano diz | Evidência | Correção / encaminhamento |
|---|---|---|---|---|
| E-01 | 2 | "63,3% — participação nacional aproximada" | IBGE/PAM, tabela 1613 (§4.3) [V] | 2024: Ceará = **60,2%** da quantidade e **63,8%** do valor nacional. "102 mil t" (101.931 t) e "R$ 472 mi" (R$ 472,049 mi) estão corretos para 2024. A PAM 2025 já foi publicada (69.319 t; R$ 361,344 mi) |
| E-02 | 4 | Rótulo original "Gummosis" | API do Mendeley (§4.1) [V] | As pastas originais são `anthracnose`, `gumosis`, `healthy`, `leaf miner`, `red rust`. O artigo descritor usa "Gummosis" no texto |
| E-03 | 4 | "6.549 imagens originais" | Artigo descritor, Tabela 3 [V] | A contagem confere, mas as imagens já foram recortadas na região de interesse e reduzidas pelos autores: não são originais de câmera |
| E-04 | 4 | Split 4.583 / 983 / 983 | — | Distribuição ilustrativa: mudará após exclusões e agrupamento (D-005) |
| E-05 | 7 | `modelos/ [PESOS IGNORADOS]` contendo um único `metadata.json` | — | O `.gitignore` ignora apenas `modelos/*.keras` e `modelos/*.h5`; um JSON por modelo (D-009) |
| E-06 | 8 | Learning rate único (Adam 0,001); "kernel 3×3"; sem fases do M3; monitor do EarlyStopping indefinido | Guia de transfer learning da Keras (R26) [V] | O fine-tuning pede LR muito baixo e BatchNorm em modo de inferência (`training=False`). "Kernel 3×3" não se aplica a backbones pré-treinadas. Definir as fases e o monitor antes dos treinos (§8) |
| E-07 | 8 | M2 = Augmentation **e** Dropout | — | Dois fatores mudam ao mesmo tempo: o efeito só pode ser atribuído ao conjunto (regra R-02). Ablações são P2 |
| E-08 | 5 | Monitora Caju = "fundamentação…"; Cashew Protect = "aplicação de visão computacional"; CADI AI = "arquitetura/implementação"; AlAsiri-Ali = "comparação de arquiteturas" | REFERENCES.md R03–R06 [V] | Monitora Caju **não** usa visão computacional. CADI AI é detecção de objetos com licença conflitante (AGPL-3.0 × CC BY-SA 4.0). AlAsiri-Ali usa PyTorch e não tem licença. Ambos: somente estudo (D-017) |
| E-09 | 6, 9 | Numeração "06/09" e "10/11" | — | Editorial: o tema "09" (comunicação entre agentes) aparece na p.9 sob o cabeçalho "10/11" |
| E-10 | 7, 9 | `src/` com 5 módulos; sem `CLAUDE.md`; dependências sem separação local/Colab | — | Estrutura aprovada: D-007, D-013, D-020 |

**Inconsistências da própria fonte (CCMT)** [V]:
- A Tabela 2 do artigo informa anthracnose 1.701 e leaf miner 1.358; os arquivos publicados têm 1.729 e 1.378. Fonte de verdade adotada: a listagem de arquivos com SHA-256.
- A tabela de especificações da câmera contém itens aparentemente incompatíveis com a DSLR declarada (ex.: "Optical Zoom Min 60x", "UHD 4K"). Por isso, as características das imagens serão **medidas**, não lidas dos metadados declarados.

---

## 4. Evidências verificadas

### 4.1 Metadados públicos do CCMT [V]
- **Fonte:** `https://data.mendeley.com/public-api/datasets/bwh3zbpkpv` e `.../folders/1`. Cópias em `referencias/datasets_documentacao/ccmt/`, obtidas em 2026-11-24T15:46:29Z (HTTP 200).
- **Licença:** CC BY 4.0 · versão 1 · publicada em 2023-04-26 · 130.472 arquivos · 8,42 GB no total.
- **Impressão digital da listagem canônica:** SHA-256 das tuplas `(id, filename, folder_id, sha256, size)` de todos os arquivos, ordenadas, campos separados por TAB e linhas por `\n`, em UTF-8:
  `bfc1ff6d18ffce62e8c090b62a6c317a730ca608c0494b4d55f51402a5d1a50c`.
  Foi idêntica nas coletas da Fase 0 e da Fase 1. O JSON bruto muda entre coletas por causa de campos voláteis (contadores e expiração de links); a listagem canônica não muda.
- **Subconjunto `Raw Data/CCMT Dataset/Cashew` (segundo os metadados):**

  | Pasta | Arquivos | MB |
  |---|---:|---:|
  | `anthracnose` | 1.729 | 103,3 |
  | `gumosis` | 392 | 28,8 |
  | `healthy` | 1.368 | 70,7 |
  | `leaf miner` | 1.378 | 74,7 |
  | `red rust` | 1.682 | 117,6 |
  | **Total** | **6.549** | **≈ 395** |

  Todos os arquivos são `.jpg`. As contagens vêm dos **metadados**; a conferência com os arquivos baixados será feita na Fase 2.

### 4.2 Vazamento no split oficial "CCMT Dataset-Augmented" — **reproduzido (Fase 2)** [V]
- **Procedimento:**
  - função testada `audit.comparar_conjuntos_por_hash`, aplicada aos metadados preservados da **versão 1**;
  - notebook, Seção 2.7;
  - resultados em `resultados/auditoria/vazamento_split_oficial*.csv`.
- **Método:** igualdade de SHA-256 **publicado pela fonte**. Hashes iguais indicam conteúdo idêntico byte a byte.

| Comparação (A × B) | Arquivos A / hashes únicos | Arquivos B / hashes únicos | Hashes únicos em comum | Arquivos de B com cópia em A | % (denominador: arquivos de B) |
|---|---|---|---|---|---|
| `train_set` aumentado × `test_set` aumentado | 18.910 / 18.909 | 6.901 / 6.901 | 1.665 | 1.665 | **24,13%** |
| raw × `train_set` aumentado | 6.549 / 6.548 | 18.910 / 18.909 | 4.144 | 4.144 | 21,91% |
| raw × `test_set` aumentado | 6.549 / 6.548 | 6.901 / 6.901 | 1.268 | 1.268 | 18,37% |

- **Por classe** (arquivos do `test_set` com cópia no `train_set` / total): anthracnose 152/1.838 (8,3%), gumosis 182/425 (42,8%), healthy 575/1.336 (43,0%), leaf miner 130/1.487 (8,7%), red rust 626/1.815 (34,5%). Nenhuma coincidência tem classe divergente.
- **Verificação direta:**
  - **Amostra:** 5 hashes coincidentes sorteados (semente 42), com download dos 10 arquivos correspondentes, mantidos em `dados/cache/`, ignorado.
  - **Resultado:** 10 de 10 arquivos com SHA-256 local igual ao publicado; 5 de 5 pares treino/teste idênticos byte a byte.
  - **Raw:** os 6.549 arquivos raw foram verificados um a um (§4.6), sem nenhuma divergência entre o hash publicado e o calculado.
- **Limitações:**
  - para o split aumentado, a evidência é o hash publicado mais uma amostra direta de 10 arquivos; os outros 25.801 arquivos aumentados não foram baixados;
  - só cópias **exatas** são medidas, e versões aumentadas (quase-duplicatas) só poderiam aumentar a sobreposição;
  - nada se conclui sobre a qualidade dos rótulos.
- **Outros achados (metadados, Fase 0):** no acervo raw das outras culturas, 224 hashes aparecem em mais de uma pasta (ex.: 171 entre `Maize/leaf blight` e `Maize/leaf spot`). Não foram usados no projeto.

### 4.3 Indicadores econômicos — IBGE, PAM, tabela 1613 [V]
- **Consulta:** `https://apisidra.ibge.gov.br/values/t/1613/n1/all/n3/23/v/214,215/p/2023,2024,2025/c82/2725` (castanha de caju; Brasil e Ceará). Obtida em 2026-11-24T15:47:19Z; resposta em `referencias/datasets_documentacao/ibge/`.

  | Ano de referência | Brasil (t) | Ceará (t) | CE/BR quantidade | Brasil (mil R$) | Ceará (mil R$) | CE/BR valor |
  |---|---:|---:|---:|---:|---:|---:|
  | 2023 | 127.929 | 63.256 | 49,4% | 453.159 | 222.294 | 49,1% |
  | 2024 | 169.210 | 101.931 | 60,2% | 739.520 | 472.049 | 63,8% |
  | 2025 | 114.749 | 69.319 | 60,4% | 572.408 | 361.344 | 63,1% |

- As participações foram **calculadas** pelo projeto (Ceará ÷ Brasil); não são variáveis publicadas pelo IBGE. A PAM pode ser revisada: citar sempre o ano de referência e a data de acesso.

### 4.4 Ambiente computacional (Fase 1) [V]
- **Local:** Windows 11, Intel Core Ultra 7 155H, 16 GB de RAM; Python 3.13.6; `.venv` com 75 pacotes; `pip check` sem conflitos.
  O TensorFlow 2.21.0 roda **só em CPU** no Windows nativo (o próprio TF avisa: GPU indisponível para TF ≥ 2.11 no Windows nativo). As operações oneDNN podem gerar pequenas diferenças numéricas.
- **GPU Intel Arc:** não utilizável com TensorFlow neste ambiente. O `intel-extension-for-tensorflow` mais recente no PyPI é a versão 2.15.0.3, só para Linux/cp311 (verificado na Fase 0).
- **Colab:**
  - o runtime 2026.10 (FAQ oficial) traz Python 3.13 + TensorFlow 2.21.0 + numpy 2.1.3;
  - os demais pacotes vêm do `pip-freeze` de `googlecolab/backend-info` no commit `92a2364a` (2026-10-02);
  - a fixação em `requirements.txt` segue esse conjunto (D-019);
  - divergências transitivas conhecidas entre local e Colab: protobuf (local 7.36.2 × Colab 6.33.6) e scipy (local 1.18.1 × Colab 1.16.3), ambas dentro das faixas aceitas pelas dependências.

### 4.5 Pré-processamento das backbones candidatas do M3 (Keras 3.13.2 instalado) [V]
- **EfficientNet:** aplica internamente `Rescaling(1/255)` e `Normalization`; espera pixels em **[0, 255]**. `efficientnet.preprocess_input` não altera a entrada. Normalizar antes de entrar no modelo seria uma normalização dupla.
- **MobileNetV2:** `mobilenet_v2.preprocess_input` escala os pixels para **[−1, 1]**.
- **Pesos ImageNet:** baixados em tempo de execução de `storage.googleapis.com`; licença não declarada explicitamente (REFERENCES.md R28).

### 4.6 Aquisição verificada do subconjunto raw de caju [V]
- **Versão oficial:** a API e os metadados preservados indicam versão 1, a única publicada. O registro DataCite (R37) confirma o DOI `10.17632/bwh3zbpkpv.1` em estado *findable*, sem versões posteriores. A impressão digital da listagem confere com `config.yaml`.
- **Download em lote:** não foi encontrada forma oficial de baixar seletivamente uma pasta (R35, R36), e o "Download All" inclui as outras culturas. Por isso a aquisição é feita **arquivo a arquivo** (D-029).
- **Resultado** (`resultados/auditoria/aquisicao.csv`):
  - 6.549 de 6.549 arquivos baixados, todos com HTTP 200;
  - SHA-256 e tamanho locais iguais aos publicados em 100% dos casos; nenhum `.part` ou arquivo divergente;
  - 395,2 MB, de 16:32 a 17:17 UTC em 2026-11-24 (2.694 s);
  - contagens por pasta idênticas às esperadas.
- **Retentativas:** 1 arquivo exigiu 2 tentativas. A causa da primeira falha **não ficou registrada**, uma lacuna corrigida depois em `baixar_arquivos`, que agora guarda o histórico de cada tentativa.
- **Reverificação:** o notebook revalida todos os arquivos locais a cada execução; o resultado é `reutilizado` para os 6.549.

### 4.7 Integridade e condições de aquisição [V]
- **Decodificação:** 6.549 de 6.549 imagens decodificam por completo, todas JPEG, RGB, 3 canais e subamostragem 4:2:0.
- **Metadados de captura:** nenhuma imagem tem EXIF ou perfil ICC. Sem data e hora de captura, não é possível agrupar por sessão a partir de metadados.
- **Dimensões:** 6.510 imagens têm 400×400 px. As 39 exceções são 38 de leaf miner, nos blocos de numeração 167–175 e 269–336, e 1 de anthracnose (`anthracnose1567`), com proporção de 0,57 a 1,44. Essas **mesmas 39** usam outra tabela de quantização JPEG (média 11,5 contra 5,77), o que indica um lote com outro recorte e outra compressão.
- **Medianas por classe** (tamanho do arquivo; fração da periferia clara e pouco saturada):

  | Classe | Arquivo (KB) | Periferia clara |
  |---|---:|---:|
  | anthracnose | 56,6 | 0,055 |
  | gummosis | 73,2 | 0,085 |
  | healthy | 49,9 | 0,101 |
  | leaf_miner | 53,5 | 0,465 |
  | red_rust | 70,1 | 0,359 |

### 4.8 Duplicatas, quase-duplicatas, grupos e conflitos [V]/[R]
- **Duplicatas exatas:** 1 par, `red rust1345` = `red rust1681`, idêntico em arquivo e em pixels. Nenhuma duplicata só por pixels e nenhuma duplicata exata entre classes.
- **pHash-D4:** hash DCT de 64 bits nas 8 simetrias do quadrado (implementação própria, D-022). As distâncias são sempre pares, porque cada hash tem exatamente 32 bits iguais a 1.
  - Mediana da distância ao vizinho mais próximo: **10 bits**.
  - Há 44.032 pares com d ≤ 10, dos quais 25.825 entre classes diferentes (10 já em d = 2).
  - Conclusão: **o pHash sozinho não separa** folhas parecidas sobre fundo liso.
- **Correlação de detalhes** (imagem 64×64 em cinza menos o desfoque de caixa, alinhada pela simetria do pHash):
  - entre classes diferentes, o máximo é 0,589 e o percentil 99,9 é 0,476;
  - não tolera deslocamento, então recapturas da mesma folha ficam frequentemente abaixo de 0,4;
  - todos os 21 pares com correlação ≥ 0,8 são da mesma classe.
- **Evidência sequencial:** distância pHash entre os 6.543 pares de arquivos consecutivos, comparada a 3.000 pares aleatórios da mesma classe (semente 42):

  | pHash (bits) | Consecutivos | Aleatórios |
  |---|---:|---:|
  | 0–4 | 0,9% | 0,0% |
  | 6–8 | 2,3% | 0,1% |
  | 10 | 2,1% | 0,3% |
  | 12–14 | 8,0% | 2,3% |
  | 16–18 | 19,3% | 13,1% |
  | 20–24 | 49,3% | 49,1% |

  O excesso de semelhança entre consecutivos vai até cerca de 18 bits. Pela diferença de índices (Δ) entre pares da mesma classe com d ≤ 10, há 350 pares em Δ = 1, 139 em Δ = 2 e cerca de 100 por valor de Δ de 3 a 8.
- **Inspeção visual** (123 vereditos em `resultados/auditoria/inspecao_visual.csv`, folhas em `resultados/auditoria/inspecao/`):
  - **calibração:** 78 pares, sendo 40 `mesma_origem`, 12 `distintas` e 26 `incerto`;
  - **conflitos:** 45 pares de classes diferentes, sendo 41 `distintas` e 4 `mesma_origem`.
  - **Atenção:** as proporções descrevem as **amostras inspecionadas**, não a precisão do critério em todo o dataset.
- **Critério adotado (D-030) e resultado:**
  - 901 ligações: 873 sequenciais com Δ = 1, 23 com Δ = 2, 21 por correlação ≥ 0,8 e 4 de conflitos confirmados;
  - 5.666 grupos, dos quais **657 com 2 ou mais imagens**, somando 1.540 imagens (23,5%);
  - distribuição de tamanhos: 512 grupos de 2, 102 de 3, 21 de 4, 13 de 5, 6 de 6, 2 de 7 e 1 de 11 imagens;
  - variantes avaliadas antes da escolha: Δ = 1 com pHash ≤ 10 agrupa 12% (maior grupo com 7); com pHash ≤ 18, 50% (maior grupo com 19).
- **O que os grupos representam:** os três maiores (11, 7 e 7 imagens) foram inspecionados e são **sequências de estúdio** que misturam recapturas e folhas diferentes. Os grupos aproximam "sequência fotográfica"; **não** identificam plantas biologicamente distintas.
- **Conflitos de rótulo confirmados (3):**
  - `anthracnose770` = `healthy782` / `healthy783`: mesma folha e cena, sem lesão visível;
  - `anthracnose1435` = `leaf miner1101`: mesma mão, folha e lesão;
  - `anthracnose1382` = `healthy1212`: mesma folha e fundo.
  Esses grupos foram **isolados por inteiro** (D-031): 8 imagens, incluindo `anthracnose769`, ligada a 770 por vínculo sequencial apesar de ser outra folha, que foi isolada por cautela. Os rótulos **não** foram corrigidos.
- **Busca de conflitos:** direcionada, não exaustiva. Cobriu os 23 pares entre classes com pHash ≤ 2 ou correlação ≥ 0,5 e os 24 mais semelhantes em cor e composição (RMSE de miniaturas 16×16 alinhadas, entre os 92.200 pares entre classes com pHash ≤ 12).

### 4.9 Identidade visual dos gráficos e validação da paleta [V]

- **Cores da marca** (definidas pelo responsável): `#195344`, `#79A344`, `#F5AD36`, `#D7263D`, `#9B806A`, com fundo `#F7F4EA`.
- **Método:** validador da skill de visualização de dados usada pelo agente. Cada cor categórica passa por:
  - faixa de luminosidade OKLCH de 0,43 a 0,77;
  - croma mínimo de 0,10;
  - separação sob protanopia e deuteranopia simuladas (Machado-Oliveira-Fernandes 2009): ΔE OKLab×100 ≥ 8, ou 6–8 com codificação secundária;
  - piso para visão normal ΔE ≥ 15;
  - contraste ≥ 3:1 sobre o fundo, ou rótulos/tabela como alívio.
- **Resultado com as 5 cores da marca como paleta de 5 classes (`#9B806A,#F5AD36,#79A344,#195344,#D7263D`):** **reprovada**:
  - luminosidade fora da faixa: amarelo 0,797 e verde profundo 0,400;
  - croma abaixo do piso: marrom 0,046 e verde profundo 0,065;
  - vermelho × verde profundo com ΔE 4,7 sob protanopia;
  - verde-folha × marrom com ΔE 13,2 em visão normal, considerando todos os pares.
- **Decisão de projeto (D-033):** as classes são identificadas por **posição no eixo e por painéis**, nunca só por cor. As cores da marca entram como superfície (`#F7F4EA`), texto (`#195344`, contraste 8,08:1), destaque de problemas (`#D7263D`, sempre com rótulo) e de-ênfase (`#9B806A`).
- **Paleta derivada para os 3 conjuntos (treino, validação, teste):** os matizes da marca foram mantidos e só luminosidade e croma foram ajustados em OKLCH:

  | Conjunto | Cor | Origem |
  |---|---|---|
  | treino | `#00785C` | verde profundo com L 0,50 e C 0,12 |
  | validação | `#E8A125` | amarelo-caju com L 0,76 |
  | teste | `#A05B0F` | marrom com L 0,54 e C 0,12 |

  Validação com todos os pares: **todas as verificações aprovadas** (pior ΔE sob protanopia 8,5; visão normal 18,4). O amarelo tem contraste 2:1 sobre o fundo, então os gráficos dos conjuntos trazem marcadores de formas diferentes, legenda com contagens e tabela com os valores exatos.
- **Série única** (gráficos com um só tipo de dado): `#00785C`.

### 4.10 Política de duplicatas, divisão e manifesto [R]
- **Status no manifesto** (6.549 linhas): 6.540 `incluida`, 1 `excluida` (`duplicata_exata_arquivo_mesmo_rotulo`: `red rust1681`, representada por `red rust1345`) e 8 `isolada` (`grupo_quase_duplicatas_rotulos_conflitantes`). Nenhum arquivo bruto foi removido.
- **Após a auditoria:** anthracnose 1.725, gummosis 392, healthy 1.365, leaf_miner 1.377 e red_rust 1.681. A razão entre a maior e a menor classe é 4,40.
- **Divisão** (D-034):

  | Conjunto | Imagens | % | Grupos | Desvio do alvo |
  |---|---:|---:|---:|---:|
  | Treino | 4.564 | 69,79% | 3.964 | −0,21 p.p. |
  | Validação | 993 | 15,18% | 849 | +0,18 p.p. |
  | Teste | 983 | 15,03% | 850 | +0,03 p.p. |

  As 5 classes estão em todos os conjuntos (gummosis: 271 / 63 / 58).
- **Garantias** (verificadas por `ds.verificar_split` e pelo teste `test_manifesto_versionado_integro_e_consistente`): nenhum grupo, SHA-256 de arquivo ou SHA-256 de pixels em mais de um conjunto.
- **Manifesto congelado:** SHA-256 `8b182a8c6877ab160fefd4cf3b7c981c5973341de6c3991668f3423c7be07f43`. Foi reproduzido byte a byte em três execuções completas do notebook.

### 4.11 Diagnósticos de *shortcut learning* (treino → validação; teste não usado) [R]

| Atributos | Regressão logística (F1-macro) | Gradient boosting (F1-macro) | Melhor acurácia |
|---|---:|---:|---:|
| Baseline majoritário | 0,083 | 0,083 | 0,261 |
| Aquisição (8 atributos de arquivo e codificação) | 0,274 | 0,288 | 0,305 |
| Periferia (28 estatísticas de cor das bordas) | 0,560 | 0,673 | 0,681 |
| Centro, como controle (8 estatísticas) | 0,603 | 0,693 | 0,675 |

- **Leitura** (indício, não prova):
  - a cor das bordas prevê a classe quase tão bem quanto a do centro;
  - o teste não separa duas explicações possíveis: (a) fundo e condições de captura associados à classe (H-02) e (b) recortes justos, em que a própria folha chega às bordas;
  - os metadados de arquivo carregam sinal fraco.
- **Implicação:** na Fase 3, um desempenho alto não garantirá uso do sintoma. Grad-CAM e análise de erros por condição de captura passam a ser essenciais.

---

## 5. Limitações conhecidas

| ID | Limitação | Consequência |
|---|---|---|
| L-01 | **Sem oídio.** O CCMT não tem classe de oídio, doença monitorada pela Embrapa no Monitora Caju (R06) | O modelo não reconhece oídio. Em um uso real, uma imagem de oídio seria forçada a uma das 5 classes |
| L-02 | **Domínio geográfico e temporal:** Gana, out–dez/2022, uma câmera, fundos controlados | A validade em pomares cearenses não está demonstrada (ver também R07: queda de desempenho fora da distribuição) |
| L-03 | **Sem identificadores de planta ou propriedade** | O agrupamento por quase-duplicatas reduz alguns riscos de vazamento, mas **não comprova independência biológica** entre amostras (podem existir imagens distintas da mesma planta em conjuntos diferentes) |
| L-04 | **Imagens recortadas na lesão pelos autores** | A tarefa aprendida é classificar recortes; fotos de campo não recortadas ficam fora da distribuição de treino |
| L-05 | **Semântica dos rótulos:** o CCMT não define critérios visuais nem agente causal por classe; a equivalência regional de "gumosis/gomose" não foi verificada | Rótulos são tratados como dados da fonte; nenhuma reetiquetagem |
| L-06 | **Desbalanceamento:** `gumosis` = 392 imagens (6,0%) | Métricas por classe e F1-macro; estimativas de `gumosis` terão maior incerteza |
| L-07 | **Reprodutibilidade numérica:** CPU (oneDNN) × GPU no Colab | Reprodução bit a bit entre ambientes não é garantida; seeds e versões são registradas |
| L-08 | **Materiais do professor e enunciado original indisponíveis** (reconfirmado na Fase 2) | Requisitos do professor ainda vêm do PDF do plano (fonte secundária) |
| L-09 | **Inspeção visual feita pelo agente** (Claude), sobre folhas de contato | Os vereditos são revisáveis por humanos: as folhas estão em `resultados/auditoria/inspecao/`. Mudar um veredito muda os grupos e exige regenerar e reaprovar o manifesto |
| L-10 | **Busca de conflitos direcionada**, não exaustiva (47 pares entre classes inspecionados) | Pode haver outros conflitos de rótulo não detectados |
| L-11 | **Grupos ≈ sequências fotográficas**: ligam recapturas e, às vezes, folhas diferentes vizinhas na sequência; recapturas com pHash > 14 e sem correlação alta podem não ser ligadas | Há risco residual de vazamento por recapturas não ligadas e de agrupamento excessivo pequeno (maior grupo: 11). A independência biológica não está comprovada |
| L-12 | **Lote de 39 imagens com outro recorte e outra compressão** (38 de leaf miner) | Possível atalho de aquisição; a resolução de entrada e o padding devem tratá-lo (§8) |
| L-13 | **Diferenças de ambiente:** o scipy local (1.18.1) gera um aviso inócuo no scikit-learn 1.6.1; o pytest precisa de `--basetemp` neste Windows; o registro de aquisição não tem a causa de 1 retentativa | Documentado; não afeta os resultados |

---

## 6. Regras de inferência e de reporte científico

- **R-01** Toda afirmação é classificada como fato verificado, hipótese, proposta ou resultado experimental.
- **R-02** Quando vários fatores mudam ao mesmo tempo (ex.: M1→M2 altera augmentation e dropout), o efeito é atribuído **ao conjunto**, nunca a um fator isolado.
- **R-03** O Grad-CAM é ferramenta de análise das regiões relevantes para a predição; **não** prova que o modelo aprendeu os sintomas corretos.
- **R-04** O escore softmax não é probabilidade calibrada de acerto (R18).
- **R-05** Se houver intervalos de confiança por bootstrap (P2), a reamostragem deve respeitar a dependência entre imagens agrupadas (reamostrar **grupos**, não imagens).
- **R-06** Não comparar diretamente com resultados publicados obtidos sob protocolos diferentes (ex.: R04 usa split aleatório sem controle de quase-duplicatas).
- **R-07** O conjunto de teste é usado só na avaliação final; data e commit da sua abertura são registrados.
- **R-08** Sem meta arbitrária de acurácia; nenhuma métrica inventada, simulada ou manipulada.
- **R-09** Achados que dependem da inspeção das imagens só são apresentados como comprovados depois dela.

---

## 7. Hipóteses a testar na Fase 2

- **H-01 — confirmada por inspeção visual** [V]: o raw contém recapturas da mesma folha giradas em relação à outra, como `leaf miner1266`/`1267` (rot90) e `anthracnose430`/`431` (rot270). A frequência no dataset não foi medida, porque a simetria escolhida pelo pHash também aparece em pares de folhas distintas.
- **H-02 — indício forte, sem prova causal** [R]: as estatísticas de cor da periferia preveem a classe com F1-macro 0,67 na validação (§4.11), e a fração de periferia clara varia de 0,06 a 0,47 entre classes (§4.7).
- **H-03 — parcialmente refutada** [V]: a resolução é quase constante (99,4% em 400×400). O tamanho do arquivo varia por classe, mas reflete conteúdo, e a compressão difere só no lote de 39 imagens (L-12).
- **H-04 — indício qualitativo** [V]: na amostra visual, a gomose aparece em troncos e galhos com fundo natural; "saudável" inclui frutos e flores; antracnose inclui uma castanha. A proporção não foi quantificada.

---

## 8. Pendências a definir antes dos treinamentos definitivos (Fase 3)

Itens a propor e aprovar **antes** de qualquer treinamento definitivo:
1. Critério principal de seleção de modelo (proposta inicial do plano: F1-macro na validação).
2. Regra objetiva de empate técnico.
3. Política de seleção de checkpoints (métrica monitorada e restauração de pesos).
4. Orçamento computacional (épocas máximas, sessões de GPU, número de execuções).
5. Estratégia de ponderação de classes.
6. Protocolo de avaliação final (abertura única do teste e métricas reportadas).
7. Resolução de entrada e tratamento de proporção (resize, padding ou recorte), após a auditoria.
8. Procedimento de escolha da backbone do M3 e hiperparâmetros por fase (extração de features e fine-tuning).
9. Tratamento das 39 imagens fora de 400×400 (padding ou recorte) e conjunto de *data augmentation*. Rotações de 90° e espelhamentos são coerentes com H-01; evitar mudanças de matiz.
10. Como verificar o uso de atalhos (H-02) na avaliação: Grad-CAM e desempenho por condição de captura, sem alterar a divisão congelada.
11. Revisão humana dos vereditos de inspeção visual (L-09) e decisão sobre o critério D-030 ou sua alternativa mais estrita.

---

## 9. Entrega acadêmica

- O enunciado original e os materiais do professor têm prioridade sobre este plano assim que estiverem disponíveis (L-08).
- O notebook terá três seções obrigatórias:
  1. Introdução e objetivo;
  2. Processamento de dados;
  3. Treinamento e avaliação.
- Deve ter textos, códigos e gráficos rotulados, com saídas finais executadas e salvas.
- **Autocontido para o AVA (D-018):** o professor deve conseguir ler e entender o trabalho só com o `.ipynb`.
  - [P] Proposta para a Fase 5: anexar ao notebook o código-fonte dos módulos de `src/`, gerado a partir dos arquivos versionados, sem duplicação manual.
  - Decisão pendente.
