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
- D-039: protocolo inicial da Fase 3, aprovado pelo responsável em 2026-11-25 (proposta da auditoria do Codex), com detalhes aprovados na consolidação do mesmo dia.
- D-041 a D-047: autorização integrada de 2026-11-26 e correções do benchmark em GPU do mesmo dia (consolidação definitiva dos dados, quatro arquiteturas, integração com o Colab e benchmark). D-044 e D-045 são **propostas** do agente dentro dessa autorização e precisam ser confirmadas junto com a autorização do treinamento definitivo.

As decisões técnicas tomadas durante a Fase 2 (D-029 a D-035) foram implementadas dentro dessa autorização, auditadas pelo Codex ([AUDITORIA_CODEX_FASE_2.md](AUDITORIA_CODEX_FASE_2.md)) e corrigidas pelas ações A01–A10, aprovadas em 2026-11-25.
D-036 a D-038 vieram da revisão corretiva de 2026-11-25. Em 2026-11-26, depois da revisão visual independente do Codex ([REVISAO_VISUAL_CODEX_V2.md](REVISAO_VISUAL_CODEX_V2.md)), o responsável aprovou D-036 e D-037 com a política C+ (D-041) e confirmou D-040. A revisão dos pares foi feita por **dois agentes de IA**; não houve revisão humana imagem a imagem.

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
| D-029 | Aquisição **arquivo a arquivo** pelas URLs oficiais de download, porque não há download oficial seletivo por pasta (R35, R36). Até 3 conexões, intervalo mínimo de 0,25 s, backoff exponencial, verificação de tamanho e SHA-256, gravação atômica e retomada (§4.6). Revisão de 25/11: `Retry-After` respeitado integralmente (acima de 3.600 s, o arquivo falha sem nova tentativa antecipada); arquivos `.divergente` nunca sobrescritos; cada execução da linha de comando grava um registro novo com carimbo UTC, nunca o original; código de saída 1 se a aquisição ficar incompleta | Implementada — aguarda revisão |
| D-030 | **Critério de agrupamento da v1** (§4.8), descrito exatamente como implementado: ligam-se duas imagens se ocorrer (a) mesma pasta, Δ do número do arquivo = 1 e pHash-D4 ≤ 14; (b) mesma pasta, Δ = 2 e pHash-D4 ≤ 6; (c) correlação de detalhes ≥ 0,8, **calculada só para pares com pHash-D4 ≤ 10**; ou (d) conflito com veredito explícito `mesma_origem` na inspeção visual (a v1 filtrava por `veredito != "distintas"`, o que daria o mesmo resultado nos dados atuais). Grupos = componentes conexos. O número do arquivo é usado **só** como evidência de ordem de captura, nunca como atributo de modelo. A auditoria mostrou que o critério deixa de ligar recapturas reenquadradas; a alternativa Δ = 1 com pHash ≤ 10 não resolveria esses casos. Complementado por D-036 | Implementada — aguarda revisão |
| D-031 | Grupos com rótulos mistos são **isolados por inteiro** (status `isolada`), para tratar cadeias transitivas de forma conservadora | Implementada — aguarda revisão |
| D-032 | Duplicatas por conteúdo de pixels recebem o mesmo tratamento das duplicatas exatas de arquivo. A representante é a de menor caminho relativo. Revisão de 25/11: as classes de equivalência são formadas pela **união** de SHA-256 de arquivo e de pixels **antes** da decisão de rótulo, para que uma recodificação não escape da exclusão de um conflito (A08). Sem efeito nos dados atuais | Implementada — aguarda revisão |
| D-033 | Gráficos: classes identificadas por eixo e painéis, nunca só por cor; paleta derivada da marca e validada (§4.9) | Implementada — aguarda revisão |
| D-034 | Divisão com `StratifiedGroupKFold` (20 dobras, embaralhamento, semente 42), reunindo as dobras 14/3/3. O manifesto é **congelado** pelo SHA-256 registrado em `config.yaml`; o notebook regenera a divisão e exige igualdade byte a byte | Implementada — aguarda revisão |
| D-035 | Diagnósticos de atalho com regressão logística e *gradient boosting* de histogramas (pesos balanceados), comparando três conjuntos de atributos (aquisição, periferia e centro como controle) ao baseline majoritário do treino | Implementada — aguarda revisão |
| D-036 | **Revisão das ligações** (§4.12), com o mesmo critério para todas as partições e sem uso de desempenho de modelos. (1) Candidatos à inspeção visual pela **similaridade de detalhes tolerante a deslocamento** (8 simetrias D4, \|dy\|,\|dx\| ≤ 3 px, miniaturas 48×48): pares da mesma pasta com Δ ≤ 2 e escore ≥ 0,45; pares fora da sequência com pHash-D4 ≤ 10 e escore ≥ 0,60. Os limiares são o percentil 99,9 do controle negativo correspondente, arredondado para cima ao múltiplo de 0,05. Também entram os pares apontados pela auditoria, o positivo de calibração não ligado e os 26 `incerto` da Fase 2. (2) Cada par recebe veredito **explícito**: `mesma_cena_provavel` (correspondência fotográfica, nunca identidade de planta), `distintas` ou `inconclusivo`. (3) `mesma_origem`/`mesma_cena_provavel` → liga; `distintas` → não liga e não desfaz ligações automáticas; `inconclusivo` → política **C**: liga por precaução só os pares sequenciais (Δ ≤ 2). Alternativas rejeitadas: **A**, ligar todos; **B**, nenhum | **Aprovada** (2026-11-26) com a política C+ (D-041). Vereditos do Opus; os 51 pares P1/P2 revistos de forma independente pelo Codex; sem revisão humana imagem a imagem |
| D-037 | **Divisão v2 por perturbação mínima**: parte da v1, reagrupa com as ligações revistas, reaplica D-031/D-032 e leva cada grupo fundido ao primeiro conjunto de seus membros na ordem treino → validação → teste. Nenhuma imagem usada antes em treino, validação ou nos diagnósticos de atalho entra no teste; o teste só perde imagens. Implementada em `ds.revisar_manifesto` e `ds.reconciliar_split` | **Aprovada** (2026-11-26) |
| D-038 | **Entrega em dois modos** (§9): modo acadêmico (padrão) verifica e exibe os artefatos aprovados sem reprocessar imagens; modo forense reconstrói a auditoria e confere o manifesto byte a byte, sem nunca regravá-lo. Fora do repositório, o notebook usa um **pacote de suporte** mínimo e reprodutível (conteúdo e ensaio isolado em §9), gerado de um commit aprovado | Separação dos modos **aprovada** (2026-11-25); forma de envio ao AVA a decidir |
| D-039 | **Protocolo inicial da Fase 3**: M1 = CNN própria, RGB 128×128, Conv 16/32/64 (3×3, `same`, ReLU) + MaxPooling, `Flatten`, `Dense(64)`, `Dense(5, softmax)`; M2 = M1 + *data augmentation* (só no treino) + `Dropout(0,2)`; M3 = MobileNetV2 (ImageNet), **224×224**, condicionado ao orçamento. Adam com LR 0,001 (M1/M2), lote 32, até 30 épocas, semente 42. **Monitor `val_f1_macro`** (modo máximo) tanto no `ModelCheckpoint` (`save_best_only`) quanto no `EarlyStopping` (paciência 5); `val_loss` fica registrada para diagnóstico. O F1-macro é calculado sobre **todas** as predições da validação, nas 5 classes, com argmax e divisão por zero = 0 (`src/evaluation.py`): a métrica `F1Macro` entra no `compile` e por isso já está nos logs quando os callbacks rodam; `f1_macro` (scikit-learn) gera os números reportados. Em empate entre épocas vale a primeira (melhoria estrita). Seleção entre modelos pelo F1-macro da validação, com margem operacional de 0,005 a favor do modelo menor. A resolução do M3 (224) difere da de M1/M2 (128) e é tratada como variável experimental (R-10). GPU no Colab. Construção, compilação e treino visíveis no notebook (D-008) | Aprovada (2026-11-25). **Parcialmente substituída em 2026-11-26:** o M3 passou a ser M3A/M3B (D-043), a perda passou a entropia cruzada esparsa e a regra de 0,005 foi revista (proposta D-045). Continuam valendo o M1, o monitor `val_f1_macro`, o lote, a semente e a paciência inicial |
| D-040 | **Pré-processamento único** (`ds.carregar_imagem`, a mesma função no treino, na validação, no teste e na inferência): decodificação RGB e **redimensionamento direto** para o quadrado do modelo (128 ou 224), sem preservar a proporção, bilinear com antialias, arredondado para uint8. Nenhuma transformação por classe ou lote. A normalização fica dentro do modelo, uma única vez: `Rescaling(1/255)` em M1/M2 e, nos M3, a normalização embutida das implementações oficiais (EfficientNetV2-S: `Rescaling(1/128, offset=-1)`; ConvNeXt Tiny: `Normalization` com média e variância do ImageNet na escala 0–255), sem `preprocess_input` externo (testes automatizados; D-043). *Augmentation* em camadas do modelo ativas apenas no treino. Para as 39 imagens fora de 400×400 (38 de minador): o **recorte central** cortava lesões periféricas (`leaf miner167`, `168`, `330`) e o **preenchimento** criaria faixas que identificam o lote; o esticamento preserva a folha inteira, com deformação de proporção ≤ 1,44× em treino/validação (≤ 1,74× no total). A escolha usou as dimensões de todas as imagens (metadados) e inspeção visual só de treino/validação | **Aprovada** (2026-11-26); normalização do M3 atualizada em D-043 |
| D-041 | **Divisão oficial: v2, opção C+** (§4.13). É a opção C de D-036 mais a ligação **preventiva** dos pares R157 (`healthy238`/`healthy332`) e R194 (`healthy418`/`healthy549`): inconclusivos para os dois agentes, não sequenciais, entre treino e teste. A ligação não afirma correspondência fotográfica nem identidade de planta; registra só a precaução (motivo `adjudicado_inconclusivo_preventivo`). Mantêm-se: as ligações confirmadas pelos dois agentes; R013 e R114 agrupados; as ligações cautelares dos 10 pares em que o Codex viu folhas distintas; os rótulos originais; as exclusões lógicas. Efeito sobre a C: 4 imagens saudáveis do teste vão para o treino (`healthy331`, `332`, `549`, `550`). Resultado: **4.617 / 983 / 940**, SHA-256 `f8d7c94fdfeaabda8ae471548b1949d28c4dac2262079e8f63c5b2d5d2ef6929`, regenerado por `ds.manifesto_aprovado` e pelo notebook. **Congelada:** qualquer nova mudança exige autorização explícita | **Aprovada** (2026-11-26) pelo responsável, após revisão por dois agentes de IA |
| D-042 | **Exposição visual do teste**: lista congelada de **42 imagens** do teste oficial (4,47% de 940) exibidas em figuras ou folhas antes do congelamento, reconstruída de 19 fontes registradas (§4.13), SHA-256 `4a81fea9cb9ee26646deedd0c89babe041a8f3917d955217a14c87bbb5277255`. As imagens ficam no teste. Na abertura única (R-07), o mesmo modelo congelado é avaliado no teste inteiro (principal) e sem as 42 (sensibilidade, 898 imagens, com suporte por classe). Nenhuma das duas avaliações escolhe ou reajusta modelos, e a diferença é reportada em qualquer sentido | **Aprovada** (2026-11-26) |
| D-043 | **Quatro modelos** (substitui a MobileNetV2 como único M3): **M1** CNN própria (Conv 16/32/64 3×3 `same` + ReLU + `MaxPooling2D`, `Flatten`, `Dense(64)`, `Dense(5, softmax)`; 1.072.549 parâmetros; 128×128); **M2** = M1 + *data augmentation* + `Dropout(0,2)` antes do `Flatten`, como na versão regularizada da aula 3.4; **M3A** EfficientNetV2-S e **M3B** ConvNeXt Tiny, implementações oficiais de `keras.applications` (Keras 3.13.2), pesos ImageNet, sem a cabeça original, com `pooling="avg"`, `Dropout(0,2)` e `Dense(5, softmax)` em float32 (20.337.765 e 27.823.973 parâmetros); 224×224 comum aos M3 (configuração inicial, R-10). Transfer learning em duas fases: extração de características com a backbone congelada e fine-tuning parcial; backbone sempre chamada com `training=False`. Entropia cruzada **esparsa**, Adam, lote 32, semente 42, F1-macro como métrica principal, checkpoint e `EarlyStopping` por `val_f1_macro`. **YOLO fora de escopo** (classificação, não detecção). Construção, compilação e treino visíveis no notebook (Seção 3) | **Aprovada** (2026-11-26) |
| D-044 | **Detalhes do protocolo definidos pelo agente** dentro da autorização (§4.14): (1) *augmentation* D4: as 8 simetrias do quadrado com probabilidade 1/8 cada, sem interpolação nem mudança de cor, por camada própria (`ds.SimetriaD4Aleatoria`), porque o `RandomFlip("horizontal_and_vertical")` do Keras 3.13.2 só gera 2 das 8; (2) o mesmo *augmentation* e o mesmo `Dropout(0,2)` do M2 nos M3, para políticas de regularização comparáveis; (3) **pesos de classe** n/(k·n<sub>c</sub>) calculados só com o treino, iguais para os quatro modelos (Gomose 3,41; Antracnose 0,75); (4) fine-tuning do **último estágio** da backbone (EfficientNetV2-S: `block6` + `top`, 14.798.381 parâmetros treináveis; ConvNeXt Tiny: `downsampling_block_2` + `stage_3` + normalização final, 15.475.973), com todas as BatchNormalization congeladas, Adam com taxa 1e-5 (100× menor que na extração), partindo do melhor checkpoint da fase 1. O checkpoint da fase 2 só substitui o da fase 1 se o F1-macro da validação melhorar; (5) precisão mista `mixed_float16` só em GPU, com a camada de saída em float32, condicionada à validação no benchmark; (6) épocas e paciência de `config.yaml` como configuração **inicial**: a proposta definitiva está na §8 | **Proposta**: implementada e verificada em smoke tests; confirmar com a autorização do treino definitivo |
| D-045 | **Política de seleção entre modelos** (substitui a margem fixa de 0,005), só com a validação; o teste nunca participa. (1) Ordenar pelo F1-macro da validação no checkpoint selecionado. (2) Empate técnico: o intervalo de 95% da diferença pareada de F1-macro em relação ao líder, por bootstrap de **grupos** da validação (`ev.bootstrap_diferenca_f1`, 2.000 réplicas; R-05), contém zero. (3) Entre empatados, decidem em ordem: o maior **pior F1 por classe** (com atenção ao recall da Gomose), a estabilidade da curva de `val_f1_macro` perto do melhor checkpoint, a menor lacuna treino–validação (*overfitting*) e, só por último, o custo computacional. Um modelo maior nunca é descartado só pela complexidade | **Proposta** — aguarda aprovação |
| D-046 | **Execução remota, persistência e retomada** (§4.14): módulo `src/execucao.py` (só infraestrutura); pacotes de código e de imagens reprodutíveis, com SHA-256 e verificação de cada imagem na extração; executor `colab/CajuVision_colab.ipynb`, que roda o notebook acadêmico num kernel separado e não importa TensorFlow, deixando a GPU para o notebook; persistência no Google Drive; identificadores únicos por execução, que nunca sobrescrevem execuções nem deixam um benchmark virar ponto de partida de treino. Dois checkpoints distintos: o **melhor** pela validação (`ModelCheckpoint`) e o **mais recente** para retomar (`BackupAndRestore`: pesos, otimizador e época). O estado do `EarlyStopping` e do `ModelCheckpoint` vai à parte (`EstadoDosCallbacks`), e `_initial_epoch` é zerado entre fases (`ex.zerar_epoca_inicial`). Trava do teste em `ds.criar_dataset` (`liberar_teste`) e do treino definitivo no notebook (`config.yaml`) | **Implementada** (2026-11-26); validada localmente em simulação do runtime. A primeira execução real no Colab falhou no benchmark (D-047) |
| D-047 | **Correções após o benchmark em GPU de 26/11** (§4.15): (1) `F1Macro` acumula a matriz de confusão com one-hot × matmul, de formatos fixos, em vez de `bincount`, cujo tamanho depende dos dados e o XLA rejeita. A definição matemática não muda (testes contra o scikit-learn com e sem XLA); (2) **`jit_compile=False` explícito** em todas as compilações (extração, fine-tuning e comparação em float32), por `config.yaml`. A GPU continua sendo usada pelos kernels cuDNN; (3) o executor reaproveita o Drive já montado e **não cai para armazenamento temporário sem aviso**: sem Drive, a execução para, salvo `USAR_DRIVE=False` explícito, proibido no treino definitivo; (4) o benchmark só é declarado completo se cada modelo executou as épocas previstas; (5) pacotes escolhidos e sincronizados por SHA-256, com cópias antigas preservadas em `anteriores/`; atualização só do código com o pacote de imagens conferido membro a membro e reaproveitado; (6) registros de execuções que ficaram no disco temporário são copiados para o Drive (sem pesos); (7) os dois arquivos que só medem o tempo de salvamento são removidos depois da medição. O protocolo científico, as arquiteturas, as resoluções e a divisão não mudaram | **Implementada** (2026-11-26); testes de regressão e simulação local aprovados. **Compatibilidade efetiva com a GPU ainda não demonstrada**: depende da nova execução remota |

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
- **Suíte de testes por marco** (A10). Comando: `.venv\Scripts\python -B -m pytest -v -p no:cacheprovider --basetemp <pasta gravável>`.
  - Fase 2: 46 coletados e 46 aprovados.
  - Revisão de 2026-11-25: **61 coletados, 61 aprovados**, 17 avisos (16 de Pyparsing via Matplotlib e o `iprint` do L-BFGS-B). `pip check`: sem conflitos.
  - Consolidação de 2026-11-25: **67 coletados, 67 aprovados**, 81 avisos (os mesmos 17 e 64 `DeprecationWarning` do `gast`, gerados pelo AutoGraph do TensorFlow ao converter a função do `tf.data`). `pip check`: sem conflitos. Testes novos: pré-processamento (3), F1-macro e callbacks (3), e um caso de `sequencial` em texto na adjudicação.
  - A contagem de 47 citada numa execução anterior não tem registro que permita reconstruí-la.
  - Etapa 1 de 2026-11-26 (divisão C+ e exposição): **72 coletados, 72 aprovados** (6 novos; o teste da proposta v2 foi substituído).
  - Fim das Etapas 1–3 de 2026-11-26: **90 coletados, 90 aprovados**, nenhum reprovado ou ignorado, 142 avisos (os já conhecidos e `DeprecationWarning` do `__array__` do Keras com o NumPy 2.1). Testes novos:
    - ligações preventivas e divisão C+ (6);
    - `tf.data` com rótulo esparso, trava do teste, pesos de classe, verificação de imagens, simetrias D4 e normalização das backbones (6);
    - retomada, custo, pacotes e executor de notebook (`test_execucao.py`, 9);
    - inferência (2) e seleção (2);
    - saíram o teste da proposta v2 (substituído pelo da C+) e o da normalização da MobileNetV2, backbone abandonada.
  - Execuções do notebook em 26/11: forense em 1 min 12 s; acadêmico em 18 s, com 87 células (45 de código) e nenhum erro; smoke em CPU em cerca de 3 min.
  - Depois das correções do benchmark em GPU (D-047): **93 coletados, 93 aprovados**, nenhum reprovado ou ignorado. São 3 testes novos de regressão: 2 de XLA e 1 de atualização só do código. Os 351 avisos são `DeprecationWarning` do AutoGraph (`gast`) e do `__array__` do NumPy, que aumentam porque os testes de XLA traçam mais funções.
- **GPU Intel Arc:** não utilizável com TensorFlow neste ambiente. O `intel-extension-for-tensorflow` mais recente no PyPI é a versão 2.15.0.3, só para Linux/cp311 (verificado na Fase 0).
- **Colab:**
  - o runtime 2026.10 (FAQ oficial) traz Python 3.13 + TensorFlow 2.21.0 + numpy 2.1.3;
  - os demais pacotes vêm do `pip-freeze` de `googlecolab/backend-info` no commit `92a2364a` (2026-10-02);
  - a fixação em `requirements.txt` segue esse conjunto (D-019);
  - divergências transitivas conhecidas entre local e Colab: protobuf (local 7.36.2 × Colab 6.33.6) e scipy (local 1.18.1 × Colab 1.16.3), ambas dentro das faixas aceitas pelas dependências.

### 4.5 Pré-processamento das backbones candidatas do M3 (Keras 3.13.2 instalado) [V]
- **EfficientNet:** aplica internamente `Rescaling(1/255)` e `Normalization`; espera pixels em **[0, 255]**. `efficientnet.preprocess_input` não altera a entrada. Normalizar antes de entrar no modelo seria uma normalização dupla.
- **MobileNetV2:** `mobilenet_v2.preprocess_input` escala os pixels para **[−1, 1]**. `Rescaling(1/127.5, offset=-1)` dentro do modelo reproduz essa função com erro ≤ 1e-6 (`test_normalizacao_do_m3_e_a_da_mobilenet_v2`; D-040).
- **F1 embutido do Keras:** `keras.metrics.F1Score(threshold=None)` marca como positivas **todas** as classes empatadas no máximo, sem aplicar argmax. Com probabilidades uniformes e a distribuição de classes da validação v2, o `F1Score` dá 0,327 e o argmax (`F1Macro` e scikit-learn) dá 0,082 (verificado em 25/11). Por isso D-039 usa a métrica própria `F1Macro`.
- **Pesos ImageNet:** baixados em tempo de execução de `storage.googleapis.com`; licença não declarada explicitamente (REFERENCES.md R28).
- **Backbones aprovadas (2026-11-26, código instalado e testes):**
  - **EfficientNetV2-S:** com `include_preprocessing=True`, aplica `Rescaling(1/128, offset=-1)` e espera [0, 255]; tamanho padrão de 384 px; `efficientnet_v2.preprocess_input` não altera a entrada; 110 BatchNormalization.
  - **ConvNeXt Tiny:** aplica `Normalization` com média (123,675; 116,28; 103,53) e variância do ImageNet na escala 0–255; tamanho padrão de 224 px; pesos pré-treinados só no ImageNet-1k; usa LayerNormalization e nenhuma BatchNormalization.
  - Teste: `test_backbones_normalizam_internamente_pixels_0_255`.
- **`RandomFlip("horizontal_and_vertical")` no Keras 3.13.2:** um único sorteio por imagem decide os dois espelhamentos, então só há identidade ou rotação de 180° (2 das 8 simetrias). Verificado no código (`random_flip.py`) e em teste; motivou `ds.SimetriaD4Aleatoria` (D-044).
- **`BackupAndRestore` no Keras 3.13.2:** grava os pesos do modelo **e do otimizador** (constrói o otimizador antes de carregar) e a época. Num teste com interrupção, o contador do otimizador foi de 9 para 18 passos na retomada. Não guarda a paciência do `EarlyStopping` nem o melhor valor do `ModelCheckpoint`, e grava a época retomada em `modelo._initial_epoch`. Esse atributo só é zerado no construtor e é lido pelo `fit` seguinte (`self._initial_epoch or initial_epoch`). Num fine-tuning feito com o mesmo objeto, depois de uma fase retomada, o `fit` começaria na época da fase anterior. O smoke test de 26/11 registrou 0 passos de fine-tuning no M3A e no M3B (relatório `resultados/smoke/smoke_20261126T042021Z_2c9f.json`). Correção: `ex.zerar_epoca_inicial` antes de cada fase, com teste de regressão.
- **XLA e `jit_compile="auto"` no Keras 3.13.2** (`trainers/trainer.py`, `_resolve_auto_jit_compile`): sem `jit_compile` explícito, o Keras **desliga o XLA em máquinas só com CPU e liga quando há GPU**. Por isso o mesmo código passou nos smoke tests locais e falhou na T4. `keras.ops.bincount` vira `tf.math.bincount(x, minlength=…)`, cujo tamanho de saída depende dos dados; o XLA exige tamanho constante em compilação. Reproduzido localmente com `jit_compile=True`: "Input 1 to node `bincount/DenseBincount` with op DenseBincount must be a compile-time constant". Correção em D-047.

### 4.6 Aquisição verificada do subconjunto raw de caju [V]
- **Versão oficial:** a API e os metadados preservados indicam versão 1, a única publicada. O registro DataCite (R37) confirma o DOI `10.17632/bwh3zbpkpv.1` em estado *findable*, sem versões posteriores. A impressão digital da listagem confere com `config.yaml`.
- **Download em lote:** não foi encontrada forma oficial de baixar seletivamente uma pasta (R35, R36), e o "Download All" inclui as outras culturas. Por isso a aquisição é feita **arquivo a arquivo** (D-029).
- **Resultado** (`resultados/auditoria/aquisicao.csv`):
  - 6.549 de 6.549 arquivos baixados, todos com HTTP 200;
  - SHA-256 e tamanho locais iguais aos publicados em 100% dos casos; nenhum `.part` ou arquivo divergente;
  - 395,2 MB, de 16:32 a 17:17 UTC em 2026-11-24 (2.694 s);
  - contagens por pasta idênticas às esperadas.
- **Retentativas:** 1 arquivo exigiu 2 tentativas. A causa da primeira falha **não ficou registrada**, uma lacuna corrigida depois em `baixar_arquivos`, que agora guarda o histórico de cada tentativa.
- **Preservação do registro (A04, 25/11):** `aquisicao.csv` é o registro histórico do download de 24/11 e não é mais o destino padrão. Cada execução de `python -m src.dataset adquirir` grava `aquisicao_<AAAAMMDDTHHMMSSZ>.csv`, recusa sobrescrever um arquivo existente e termina com código 1 se algum arquivo ficar sem verificação.
- **Reverificação:** o notebook, no modo forense, revalida todos os arquivos locais; o resultado é `reutilizado` para os 6.549.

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
  - **Lacuna corrigida em 25/11 (A02):** o positivo de calibração `anthracnose1693`/`1694` (`mesma_origem`) não virou ligação, porque só os vereditos de conflito eram incorporados. Na v2, todo veredito explícito de mesma origem liga (D-036).
- **Critério adotado (D-030) e resultado:**
  - 901 ligações únicas. Por regra, com sobreposições: 873 sequenciais com Δ = 1, 23 com Δ = 2, 21 por correlação ≥ 0,8 e 4 de conflitos confirmados. O CSV de ligações guarda só o primeiro motivo de cada par: 873, 23, 1 e 4;
  - 5.666 grupos, dos quais **657 com 2 ou mais imagens**, somando 1.540 imagens (23,5%);
  - distribuição de tamanhos: 512 grupos de 2, 102 de 3, 21 de 4, 13 de 5, 6 de 6, 2 de 7 e 1 de 11 imagens;
  - variantes avaliadas antes da escolha: Δ = 1 com pHash ≤ 10 agrupa 12% (maior grupo com 7); com pHash ≤ 18, 50% (maior grupo com 19).
- **O que os grupos representam:** o maior grupo (11 imagens) e um dos dois grupos de 7 foram inspecionados e são **sequências de estúdio** que misturam recapturas e folhas diferentes. *Correção de 2026-11-26:* versões anteriores diziam "os três maiores"; o registro da sessão mostra que a folha do terceiro grupo foi gerada, mas não aberta. Os grupos aproximam "sequência fotográfica"; **não** identificam plantas biologicamente distintas.
- **Conflitos de rótulo confirmados (3):**
  - `anthracnose770` = `healthy782` / `healthy783`: mesma folha e cena, sem lesão visível;
  - `anthracnose1435` = `leaf miner1101`: mesma mão, folha e lesão;
  - `anthracnose1382` = `healthy1212`: mesma folha e fundo.
  Esses grupos foram **isolados por inteiro** (D-031): 8 imagens, incluindo `anthracnose769`, ligada a 770 por vínculo sequencial apesar de ser outra folha, que foi isolada por cautela. Os rótulos **não** foram corrigidos.
- **Busca de conflitos:** direcionada, não exaustiva. Selecionou os 23 pares entre classes com pHash ≤ 2 ou correlação ≥ 0,5 e os 24 mais semelhantes em cor e composição (RMSE de miniaturas 16×16 alinhadas, entre os 92.200 pares entre classes com pHash ≤ 12).
  - **Conciliação 45/47 (A06, 25/11):** 23 + 24 = 47 seleções, mas dois pares estavam nas duas listas (`anthracnose1710`/`healthy1335` e `anthracnose770`/`healthy782`). Por isso o CSV tem **45 pares distintos**.
  - Origem, pHash, correlação e distância de cor de cada um: `resultados/auditoria/revisao_v2/conflitos_origem.csv`, reconstruído das listas originais salvas pelo agente na Fase 2.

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
- **Garantias** (verificadas por `ds.verificar_split` e pelo teste `test_manifesto_versionado_integro_e_consistente`): nenhum grupo **registrado**, SHA-256 de arquivo ou SHA-256 de pixels em mais de um conjunto; nenhuma incluída com chave vazia (A08, 25/11).
  - **Alcance:** essas verificações não detectam recapturas que o agrupamento não reconheceu. A revisão encontrou 25 pares de mesma cena provável em conjuntos diferentes da v1, 18 deles envolvendo o teste (§4.12).
- **Manifesto congelado (v1):** SHA-256 `8b182a8c6877ab160fefd4cf3b7c981c5973341de6c3991668f3423c7be07f43`. Foi reproduzido byte a byte em três execuções completas do notebook. Desde 25/11 está preservado também em `dados/historico/manifest_v1.csv`, e seus resultados (divisão, ligações, diagnósticos e figuras) em `resultados/auditoria/historico/v1/`. A v1 **não** será usada em treinamento.

### 4.11 Diagnósticos de *shortcut learning* (treino → validação; teste não usado) [R]

**Divisão oficial (v2, opção C+), recalculada em 2026-11-26** (treino → validação; `resultados/auditoria/diagnostico_atalhos.csv`):

| Atributos | Regressão logística (F1-macro) | Gradient boosting (F1-macro) | Melhor acurácia | F1-macro na v1 (RL / GB) |
|---|---:|---:|---:|---|
| Baseline majoritário | 0,082 | 0,082 | 0,256 | 0,083 / 0,083 |
| Aquisição (8 atributos de arquivo e codificação) | 0,280 | 0,293 | 0,310 | 0,274 / 0,288 |
| Periferia (28 estatísticas de cor das bordas) | 0,564 | 0,664 | 0,674 | 0,560 / 0,673 |
| Centro, como controle (8 estatísticas) | 0,604 | 0,700 | 0,683 | 0,603 / 0,693 |

As diferenças em relação à v1 (`resultados/auditoria/historico/v1/`) ficam entre −0,008 e +0,007 e não mudam a leitura abaixo.

- **Leitura** (indício, não prova; moderada em 25/11, A07/A08):
  - a conclusão sustentada é que **cor e condições de aquisição contêm informação de classe**;
  - periferia (28 atributos) e centro (8) têm geometrias e números de atributos diferentes, então valores próximos **não** medem a importância relativa das regiões;
  - o experimento conjunto de aquisição não isola o efeito de cada atributo. Tamanho de arquivo e o lote de 38 imagens de minador são proxies plausíveis, não medidas;
  - o teste não separa três explicações: (a) fundo e condições de captura associados à classe (H-02); (b) recortes justos, em que a própria folha chega às bordas; (c) órgão fotografado diferente por classe (gomose em troncos e galhos).
- **Escopo:** os valores da v1 foram reproduzidos de forma independente pela auditoria; os da divisão oficial vêm da execução forense de 2026-11-26. O teste nunca foi usado.
- **Implicação:** na Fase 3, um desempenho alto não garantirá uso do sintoma. Análise de erros por condição de captura e Grad-CAM ajudam a investigar, sem provar causalidade (R-03).

### 4.12 Revisão corretiva das ligações e divisão v2 proposta (2026-11-25) [R]/[P]

**Origem:** achados A01/A02 da auditoria independente ([AUDITORIA_CODEX_FASE_2.md](AUDITORIA_CODEX_FASE_2.md), §9 e §16). Artefatos em `resultados/auditoria/revisao_v2/`.

**Os cinco pares da auditoria** (pHash-D4 de 16 a 18, acima do limite sequencial de 14; fora dos candidatos à correlação, limitados a pHash ≤ 10):

| Par | v1 | Similaridade deslocada | Veredito do agente |
|---|---|---:|---|
| `leaf miner1256`/`1257` | treino / validação | 0,956 | mesma cena provável |
| `healthy1233`/`1234` | treino / **teste** | 0,649 | mesma cena provável |
| `red rust1591`/`1592` | validação / teste | 0,820 | mesma cena provável |
| `anthracnose1528`/`1529` | treino / validação | 0,696 | mesma cena provável |
| `red rust1543`/`1544` | teste / validação | 0,654 | mesma cena provável |
| `anthracnose1693`/`1694` (positivo de calibração) | treino / treino | 0,268 | mesma cena provável |

**Similaridade tolerante a deslocamento** (`audit.similaridade_deslocada`): máximo da correlação de Pearson entre os detalhes 48×48 (cinza menos desfoque de caixa de raio 2). A busca cobre as 8 simetrias D4 de B e deslocamentos \|dy\|, \|dx\| ≤ 3 px, só na região sobreposta. Ampliar para ±5 px não recuperou nenhum positivo conhecido a mais, por isso ±3 foi mantido.

**Controles** (`controles_similaridade.csv`):

| Controle | Pares | p99,9 | Máximo |
|---|---:|---:|---:|
| Classes diferentes, aleatórios | 5.000 | 0,394 | 0,428 |
| Mesma pasta, \|Δ\| > 50, aleatórios | 5.000 | 0,429 | 0,537 |
| Classes diferentes com pHash ≤ 10 (forma parecida) | 25.825 | 0,556 | 0,708 |
| Inspeção da Fase 2 — `mesma_origem` | 44 | — | mediana 0,70; mínimo 0,27 |
| Inspeção da Fase 2 — `distintas` | 53 | — | 0,604 |

- O máximo do controle de forma parecida (0,708) e os dois valores seguintes são os **conflitos de rótulo já confirmados**: o escore separa mesma cena de folhas distintas, mas não perfeitamente.
- 6 dos 44 positivos conhecidos ficam abaixo de 0,45 (`1693`/`1694`: 0,268). Por isso o escore **seleciona candidatos para inspeção e nunca liga imagens sozinho**.

**Fila de revisão** (209 pares, todas as partições, sem consulta a desempenho de modelos):

| Origem | Pares | Mesma cena provável | Inconclusivo | Distintas |
|---|---:|---:|---:|---:|
| Pares da auditoria (também candidatos sequenciais) | 5 | 5 | 0 | 0 |
| Positivo de calibração não ligado | 1 | 1 | 0 | 0 |
| `incerto` da Fase 2 entre conjuntos | 17 | 0 | 13 | 4 |
| `incerto` da Fase 2 no mesmo conjunto | 9 | 0 | 6 | 3 |
| Candidatos sequenciais (Δ ≤ 2, escore ≥ 0,45, grupos diferentes) | 111 | 57 | 20 | 34 |
| Candidatos fora da sequência, mesma classe (pHash ≤ 10, escore ≥ 0,60) | 61 | 5 | 41 | 15 |
| Candidatos fora da sequência, classes diferentes (idem, excluídos os já inspecionados) | 5 | 0 | 0 | 5 |
| **Total** | **209** | **68** | **80** | **61** |

- 25 dos 68 pares de mesma cena provável estavam em conjuntos diferentes da v1: 18 envolvendo o teste (16 treino/teste, 2 validação/teste) e 7 treino/validação. Outro par liga uma imagem de treino (`red rust1680`) à duplicata excluída `red rust1681`.
- Nenhum novo conflito de rótulo foi encontrado.
- Quase todos os inconclusivos são folhas saudáveis de estúdio, sem lesão e sobre fundo liso (série 383–600). A semelhança de contorno não decide a identidade, e a textura de fundos de estúdio infla o escore (pares distintos com escore 0,46–0,62).
- **Os vereditos são do agente. A revisão humana está pendente** (`adjudicacao_pares.csv`, colunas `veredito_humano` e `responsavel_humano`; folhas em `folhas/`).

**Opções de política para inconclusivos** (`opcoes_manifesto_v2.csv`; todas com 6.540 incluídas, 8 isoladas, 1 excluída e nenhuma imagem nova no teste):

| Opção | Inconclusivos | Maior grupo | Treino / validação / teste | Mudam de conjunto | SHA-256 do manifesto |
|---|---|---:|---|---:|---|
| A | todos ligam | 98 | 4.632 / 968 / 940 | 72 | `cacb6541…a465` |
| B | nenhum liga | 11 | 4.591 / 987 / 962 | 29 | `986b2290…6ef1` |
| **C (proposta)** | só sequenciais (Δ ≤ 2) ligam | 11 | 4.613 / 983 / 944 | 59 | `cae7abce…3083` |

- **Recomendação: C.** Segue a evidência de calibração: recapturas predominam entre arquivos consecutivos (§4.8); fora da sequência, pHash baixo liga com frequência folhas diferentes. A opção A funde a série de estúdio de folhas saudáveis num grupo de 98 imagens, quase todo levado ao treino, o que tira do teste e da validação um tipo de imagem inteiro. B deixa recapturas sequenciais plausíveis atravessarem conjuntos.
- **Manifesto proposto (C):** `dados/manifest_v2_proposto.csv`, SHA-256 `cae7abcea78ad23559dec94bee3e20c393cf08fa72ce0b0411502ff8c9d93083`, reproduzível por `ds.revisar_manifesto(v1, ligacoes_v2_proposta.csv)`.
  - Transições: 29 teste → treino, 10 teste → validação, 20 validação → treino; nenhuma para o teste.
  - Por classe (treino / validação / teste): antracnose 1.226 / 252 / 247; gomose 271 / 63 / 58; saudável 978 / 205 / 182; minador 973 / 203 / 201; ferrugem 1.165 / 260 / 256.
  - Diferenças imagem a imagem: `diferencas_v1_v2.csv` (224 linhas: mudança de conjunto, de status ou de composição do grupo).
- **Exposição exploratória anterior** (A03; `exposicao_exploratoria.csv`). Nenhuma dessas exposições envolveu predição, ajuste ou escolha de modelo:
  - a amostra de 30 imagens da EDA (sorteada antes da divisão) tem 4 imagens no teste da v1 e 4 no da v2;
  - as estatísticas de cor e geometria por classe (§4.7) usaram todas as imagens, inclusive as futuras de teste;
  - as folhas de contato da Fase 2 mostram 18 imagens do teste da v2 (opção C), e as 22 folhas da revisão v2 mostram 25;
  - somando todas as fontes, **43 imagens do teste da v2 (4,6%)** foram exibidas em alguma figura ou folha.
- **Depois da aprovação:** promover a v2 a `dados/manifest.csv` e atualizar `config.yaml`; recalcular os diagnósticos de atalho (treino → validação); reexecutar o notebook nos dois modos. **Feito em 2026-11-26 com a opção C+ (§4.13).** A proposta C foi preservada em `dados/historico/manifest_v2_opcao_c.csv`.

**Verificações da opção C** (consolidação de 2026-11-25; só leitura, sobre `dados/manifest_v2_proposto.csv`):

| Verificação pedida | Resultado |
|---|---|
| Os 25 pares de mesma cena entre conjuntos foram corrigidos? | **Sim.** Os 25 pares com as duas imagens incluídas estão no mesmo grupo e no mesmo conjunto (23 no treino, 2 na validação). No 26º par (`red rust1680`/`1681`), a `1681` é duplicata exata excluída de `red rust1345`, que está no mesmo grupo de `1680`, no treino |
| Algum grupo registrado atravessa conjuntos? | **Não.** 5.581 grupos com imagens incluídas, 0 atravessando conjuntos. As 1.039 ligações (901 da v1 + 138 adjudicadas) ficam juntas (`verificar_split` e `verificar_pares_juntos` sem problemas) |
| Alguma imagem de treino ou validação foi para o teste? | **Não.** Transições: teste → treino 29, teste → validação 10, validação → treino 20; nenhuma entrada no teste. Status inalterados (1 excluída, 8 isoladas) |
| As 4 imagens da EDA continuam no teste? | **Sim.** `healthy1224`, `healthy907`, `leaf miner858` e `red rust837`. São grupos inteiros dentro do teste e não aparecem em nenhum par revisado (avaliação abaixo) |
| As 5 classes continuam representadas? | **Sim.** Todas as classes estão em todos os conjuntos. Global: 70,5 / 15,0 / 14,4%. Desvio máximo de 1,67 p.p. em relação a 70/15/15 (saudável: 71,6 / 15,0 / 13,3%). Menor célula: gomose no teste, 58 imagens, igual à v1. Saudável perde 20 imagens do teste (202 → 182) porque séries de estúdio foram reunidas no treino |
| Os inconclusivos não sequenciais são risco aceitável? | **Sim, condicionado à revisão P2.** São 53 pares não ligados, todos da mesma classe; 26 ficam em conjuntos diferentes. 24 são treino/validação, com efeito marginal na seleção de modelo. Apenas 2 são treino/teste: R157 e R194, folhas saudáveis de estúdio com escores 0,61 e 0,69. No pior caso, 2 imagens do teste (0,21%) teriam correspondente no treino. Os dois pares estão na P2; se forem julgados mesma cena, a v2 é recalculada e as duas imagens saem do teste |

**Prioridade da revisão humana** (`adjudicacao_pares.csv`, ordenado; guia em `revisao_v2/LEIAME.md`):
- O impacto de cada par é o número de imagens que mudam de conjunto ou de status se o veredito proposto for invertido, com os demais fixos.
- Nenhuma inversão isolada coloca no teste uma imagem que não estava no teste da v1.

| Prioridade | Pares | Critério | Folhas |
|---|---:|---|---|
| P1 | 26 | Mesma cena proposta entre conjuntos da v1. Em 12 pares, a inversão devolveria uma imagem ao teste | 01–03 |
| P2 | 25 | Teste da v2 em jogo: 11 `distintas` e 14 inconclusivos (12 sequenciais ligados; R157 e R194 não ligados) | 08–10, 12, 16, 17, 20 |
| P3 | 31 | Inconclusivos que mudam só treino/validação | 08–12, 14, 15 |
| P4 | 127 | 111 sem efeito na divisão; 16 mudam só treino/validação | demais |

**Amostra da EDA no teste: avaliação da realocação.**
- **Natureza da exposição:** sorteio com a semente do projeto (6 imagens por classe), exibido em miniatura numa grade de exemplos antes de existir divisão ou modelo. Nenhuma decisão de pré-processamento, arquitetura, hiperparâmetro ou limiar usou essas imagens: a verificação de resolução usou só imagens de treino, e D-040 usou só dimensões e imagens de treino/validação.
- **Parecer: a realocação não é necessária.**
  1. A exposição foi visual, sem predição.
  2. As 4 imagens são 0,4% do teste e 4 das 43 imagens do teste exibidas no total; o restante vem das folhas da própria auditoria de vazamento, que precisa olhar os pares candidatos.
  3. Realocar só as 4 seria incoerente com as outras 39. Realocar as 43 tiraria do teste justamente as imagens com candidatas a recaptura, o que enviesaria o teste.
  4. O sorteio foi aleatório, então manter as 4 não favorece nenhuma classe.
- **Reporte proposto** (sem custo; a aprovar junto com a v2): no relatório final, listar as 43 imagens expostas e informar também o F1-macro do teste sem elas, como análise de sensibilidade. **Aprovado em 2026-11-26 (D-042)**, com a lista recontada na divisão C+ e em todas as fontes registradas: 42 imagens (§4.13).

### 4.13 Revisão independente do Codex, divisão oficial C+ e exposição do teste (2026-11-26) [V]/[R]

**Revisão visual independente (Codex, sessão `01a215cc-57e3-75c0-829c-fdeab3cef858`, 26/11, 03:00–03:09 UTC; relatório integral em [REVISAO_VISUAL_CODEX_V2.md](REVISAO_VISUAL_CODEX_V2.md); vereditos em `resultados/auditoria/revisao_v2/revisao_codex_p1p2.csv`):**
- 51 pares P1/P2 (95 originais 400×400) inspecionados, com rotações, espelhamentos e realce de contraste nos casos ambíguos. O parecer foi formado antes da leitura dos vereditos do Opus, exceto na segunda passagem de R101, que o próprio relatório declara.
- Concordância com o Opus: **40 de 51**. P1: 26 de 26, todos mesma cena provável. P2: 14 de 25.
- As 11 divergências eram inconclusivos do Opus: 10 o Codex julgou folhas distintas, e R114, mesma cena. Inconclusivos para os dois agentes: **R013, R157 e R194**.
- O Codex conferiu, em memória, que os 25 pares de mesma cena entre conjuntos da v1 ficaram juntos e que nenhum grupo atravessa conjuntos. Calculou ainda o cenário C+ (4.617 / 983 / 940).
- É um parecer de **IA**; não substitui revisão humana. O registro local da sessão foi lido como dado (SHA-256 do arquivo e do texto no cabeçalho do relatório).

**Decisão do responsável (D-041):** opção C+. A divisão foi gerada de fato (`ds.manifesto_aprovado`) e conferida:

| Verificação | Resultado |
|---|---|
| Integridade das imagens | 6.549 arquivos com SHA-256 e tamanho iguais aos publicados e decodificação completa (modo forense do notebook, 26/11) |
| Consistência dos rótulos | `rotulo` = mapeamento de `rotulo_original` em todas as linhas; rótulos e status idênticos aos da v1 |
| Cinco classes em todos os conjuntos | Sim. Menor célula: Gomose no teste, 58 |
| Grupos registrados entre conjuntos | 0 de 5.582 grupos; os 1.041 pares ligados (901 da v1 + 140 adjudicados) estão juntos |
| Duplicatas exatas entre conjuntos | 0 por SHA-256 de arquivo e 0 por SHA-256 de pixels |
| Ligações prioritárias | Os 26 pares P1 estão no mesmo grupo e conjunto; os 25 com as duas imagens incluídas estão juntos (23 no treino, 2 na validação) |
| R157 e R194 | Mesmo grupo e conjunto (treino); os grupos de teste `healthy331`/`332` e `healthy549`/`550` foram para o treino inteiros |
| Imagens novas no teste | 0 em relação à v1 e à C. Transições desde a v1: teste → treino 33, teste → validação 10, validação → treino 20 |
| Reprodutibilidade | Duas regenerações idênticas; o notebook regenera a v1 (`8b182a8c…`) e a C+ (`f8d7c94f…`) byte a byte nos modos forense e acadêmico; teste `test_manifesto_oficial_cmais_reproduzivel_e_protegido`. A C histórica também é reproduzida sem as ligações preventivas |

**Divisão oficial por classe** (treino / validação / teste): Antracnose 1.226 / 252 / 247; Gomose 271 / 63 / 58; Saudável 982 / 205 / 178; Minador 973 / 203 / 201; Ferrugem 1.165 / 260 / 256. **Total 4.617 / 983 / 940** (70,6 / 15,0 / 14,4%), com 3.928 / 834 / 817 grupos.

**Riscos residuais:** 51 pares inconclusivos continuam sem ligação, todos da mesma classe. Deles, 24 ficam em conjuntos diferentes, todos treino/validação, e **nenhum envolve o teste**. Pode haver recapturas fora dos limiares de candidatos (L-11).

**Exposição visual do teste (D-042).** A contagem anterior (43 na opção C) usava 4 fontes registradas. A reconstrução de 26/11 percorreu os registros das sessões do Opus (24/11 e 25/11) e do Codex (24/11 e 26/11). Também refez, com as sementes originais, as folhas exploratórias abertas na Fase 2. No total, foram **19 fontes** (`resultados/auditoria/exposicao_visual_fontes.csv`):
- figuras e folhas do projeto: amostra da EDA, figuras de calibração e de conflitos, folhas da Fase 2, folhas da revisão v2 e a revisão do Codex;
- folhas exploratórias de 24/11: protótipo da EDA, faixas de pHash, faixas de correlação, maiores correlações entre classes e na mesma classe, consecutivos com pHash 12–16, candidatos a conflito por forma e por cor, grades dos conflitos com vizinhos e grupos grandes;
- verificações de 25/11: resolução e D-040, só com treino e validação;
- folha `adjacent.jpg` da auditoria do Codex.

Resultado: **562 imagens exibidas no total; 42 estão no teste oficial (4,47% de 940)**: Antracnose 14, Gomose 2, Saudável 9, Minador 9 e Ferrugem 8.
- As quatro fontes da contagem anterior respondem por 41. A 42ª é `healthy781`, mostrada numa grade exploratória do conflito `anthracnose770`/`healthy782` como vizinha de sequência.
- Das 43 da opção C, `healthy332` e `healthy549` saíram do teste com a C+.
- A lista (`resultados/auditoria/exposicao_visual_teste.csv`, SHA-256 em `config.yaml`) está congelada. A análise de sensibilidade terá **898 imagens**.

**Limitações da reconstrução:** cobre o que foi exibido aos agentes e nas figuras do projeto, segundo os registros disponíveis. Visualizações humanas fora desses artefatos (por exemplo, abrir imagens brutas diretamente) não são rastreáveis. As folhas exploratórias foram reconstruídas pelas mesmas sementes e pelos mesmos dados intermediários da sessão original, guardados no scratchpad daquela sessão.

### 4.14 Preparação da Fase 3: arquiteturas, smoke tests e execução remota (2026-11-26) [V]/[R]

**Pesos pré-treinados oficiais** (Keras Applications; baixados pelo mecanismo do próprio Keras, que confere o hash registrado; `config.yaml` → `treinamento.pesos_pre_treinados`; REFERENCES.md R28):

| Backbone | Arquivo | Bytes | SHA-256 | Origem e licença do código de origem |
|---|---|---:|---|---|
| EfficientNetV2-S | `efficientnetv2-s_notop.h5` | 82.420.632 | `8aac964b…3e6a` (MD5 igual ao registrado no Keras) | `google/automl`, Apache-2.0 |
| ConvNeXt Tiny | `convnext_tiny_notop.h5` | 111.650.432 | `d547c096…9ef1` (igual ao registrado no Keras) | `facebookresearch/ConvNeXt`, MIT; conversão para Keras em `sayakpaul/keras-convnext-conversion`, Apache-2.0 |

Os arquivos de pesos não trazem licença própria. Foram treinados no ImageNet, cujos termos restringem o uso a pesquisa e educação não comercial (fonte secundária, R28). São baixados em tempo de execução e **não** são redistribuídos.

**Smoke tests** (CPU local, 30 imagens de treino e 20 de validação, 2 épocas com interrupção simulada e retomada; `resultados/smoke/`). São verificações técnicas, não métricas:

| Verificação | M1 | M2 | M3A | M3B |
|---|---|---|---|---|
| Entrada e saída; normalização única; faixa 0–255; softmax; ordem das classes | ✓ | ✓ | ✓ | ✓ |
| Pesos treináveis atualizados; perda finita; `val_f1_macro` registrado; checkpoint | ✓ | ✓ | ✓ | ✓ |
| Interrupção e retomada numa instância nova (época, otimizador, histórico sem repetição) | ✓ | ✓ | ✓ | ✓ |
| Backbone congelada na extração, inclusive estatísticas da BatchNorm | — | — | ✓ | ✓ |
| Fine-tuning altera só o último estágio; BatchNorm continua congelada | — | — | ✓ | ✓ |
| Salvamento `.keras`, recarga, metadados e inferência (`src/inference.py`) idênticos | ✓ | ✓ | ✓ | ✓ |
| Duração do teste (s) | 4 | 4 | 84 | 63 |

- O primeiro smoke test (`smoke_20261126T042021Z_2c9f`) **reprovou** o fine-tuning dos M3. O defeito do `_initial_epoch` (§4.5) foi corrigido, e o segundo (`smoke_20261126T042802Z_0737`) aprovou todas as verificações. Os dois relatórios foram preservados.
- O RSS do processo chegou a 4,7 GB depois dos quatro modelos no mesmo kernel. O `clear_session` libera o grafo, mas não devolve toda a memória ao sistema.

**Integração com o Google Colab** (REFERENCES.md R38):
- **Extensão oficial instalada** com autorização: "Colab", `google.colab` v0.9.7, publicador Google, repositório Apache-2.0. Exige VS Code ^1.99.3 (instalado: 1.148.0) e depende do `ms-toolsai.jupyter` (instalado).
- Ela contribui comandos de interface: seleção do kernel Colab, `Upload to Colab`, `Download...`, `Mount Google Drive to Server...` e terminal. **Não há API para executar células por programa**. As ferramentas do agente (shell e edição de arquivos) não acionam a interface de notebook do VS Code nem a autenticação OAuth do usuário. Portanto, **o agente não controla o kernel remoto**; conectar e iniciar a execução são intervenções do usuário.
- **Pacotes** (`python -m src.execucao empacotar` → `colab/pacotes/`, ignorado pelo Git): `CajuVision_codigo.zip` (13,5 MB, 46 arquivos, com o notebook final) e `CajuVision_imagens.zip` (395,7 MB, as 6.540 imagens incluídas, sem compressão), com SHA-256 em `pacotes.json`.
  - Os pacotes são reprodutíveis, com a mesma ordem e a mesma data dos membros. O pacote de imagens teve o mesmo SHA-256 (`3e78c371…4266`) nas duas gerações de 26/11.
  - O `pacotes.json` registra o commit base (`ca5bbaa6`) e 47 alterações ainda não commitadas na árvore de trabalho: a procedência exata é a árvore local de 26/11, não um commit.
- **Simulação local do runtime** (pasta só com o executor e os pacotes, modo `smoke`, sem Drive): pacotes conferidos em 0,4 s; extração em 5,2 s; as 6.540 imagens conferidas contra o manifesto em 4,8 s; dependências iguais a `requirements.txt`; o notebook rodou num kernel filho com status OK e smoke aprovado para os quatro modelos; os resultados voltaram embutidos em base64 (14 KB). Esses tempos são do SSD local e **não** representam o Colab.
- **Pendente:** execução real no Colab (GPU, Drive e benchmark), que depende da intervenção do usuário. Ver §4.15.

### 4.15 Primeira execução no Colab e correções (2026-11-26) [V]/[R]

**Ambiente remoto informado pelo responsável** (Colab Pro, aberto no navegador, sem a extensão do VS Code):
- hardware: NVIDIA Tesla T4 com 15 GB de VRAM; 51 GB de RAM; 235,7 GB de disco;
- software: Python 3.13.16; TensorFlow 2.21.0; Keras 3.13.2; NumPy 2.4.6; o TensorFlow reconheceu a GPU;
- custo: cerca de 600 unidades de computação disponíveis, consumo observado de 1,87 unidade por hora.

**O que aconteceu:**
- O executor foi rodado com `%run /content/CajuVision_colab.ipynb`. Pacotes, manifesto C+ e as 6.540 imagens passaram nas verificações. A Seção 2 do notebook também passou, inclusive a regeneração byte a byte da v1 e da C+, porque o benchmark fica depois dela.
- **Os quatro modelos falharam no benchmark com o mesmo erro de XLA** (§4.5). Causa confirmada pela reprodução local e pelo código do Keras: a `F1Macro` usava `bincount`, e o Keras liga o XLA automaticamente em GPU.
- A montagem automática do Drive falhou dentro do `%run`; a montagem manual numa célula funcionou ("Mounted at /content/drive"). Sem Drive, a versão anterior do executor gravou tudo no disco temporário, um fallback que agora foi removido (D-047).
- O identificador da execução que falhou não foi informado. O novo executor copia seus registros para o Drive (pasta `execucoes/`, com `preservado.json`), sem os pesos.

**Divergência do NumPy (2.1.3 no projeto × 2.4.6 no Colab):**
- o TensorFlow 2.21.0 declara `numpy>=1.26.0`, sem limite superior (metadados instalados), e o Colab distribui os dois juntos;
- a Seção 2 regenerou os manifestos byte a byte no Colab com essas versões;
- **decisão:** não alterar dependências. A divergência é registrada pelo executor em `preparacao.json`. O executor exige igualdade apenas para TensorFlow e Keras, e só os aceita diferentes com `ACEITAR_VERSOES_DIVERGENTES=True`.

**Validação local das correções:**
- **testes:** 93 coletados, 93 aprovados. Os testes novos de regressão cobrem treino com `jit_compile=True` (com a camada D4) e F1-macro dentro de `tf.function(jit_compile=True)` com lotes de tamanhos variados, igual ao scikit-learn; e a atualização só do código com o pacote de imagens reaproveitado.
- **smoke:** 4/4 aprovados com a métrica nova e o XLA desligado explicitamente (`resultados/smoke/smoke_20261126T165015Z_cb4e.json`).
- **benchmark em modo reduzido na CPU** (40 imagens, 2 épocas, 3 passos de fine-tuning; serve só para validar o código, nunca como medição): os quatro modelos executaram exatamente as épocas previstas.
- **simulação da sessão do usuário com a célula única e os arquivos exatos enviados**: arquivos antigos em `/content`; novos com sufixo "(1)"; cache local e cópia no "Drive" desatualizados; registros da falha só no disco temporário. Resultado: versão nova escolhida por SHA-256, cópias antigas movidas para `anteriores/`, registros preservados, identificador novo, 4/4 modelos completos e **SUCESSO**. A ocupação persistente caiu de 1,1 GB para 216 MB com a remoção dos arquivos de medição.
- **pacotes desta correção:** `CajuVision_codigo.zip` com SHA-256 `46da9671…0f0f` (13.485.837 bytes); `pacotes.json` com `e1b303be…b254`; executor com `37f59e61…3e4f`; imagens reaproveitadas com `3e78c371…4266`.

A compatibilidade efetiva com a GPU só será afirmada depois da nova execução remota.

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
| L-08 | ~~Materiais do professor indisponíveis~~ **Resolvida em 2026-11-24/25:** o enunciado e as aulas 3.1–3.4 estão em `referencias/materiais_professor/` (REFERENCES.md R34). Requisitos conferidos no enunciado original (§9) | Nenhuma; os requisitos vêm agora da fonte primária |
| L-09 | **Inspeção visual feita por agentes de IA**: Claude Opus (123 vereditos da Fase 2 e 209 da revisão v2) e Codex (revisão independente dos 51 pares P1/P2, com 40 concordâncias) | **Não houve revisão humana imagem a imagem.** O responsável aprovou a política resultante (D-041). As folhas continuam revisáveis (`resultados/auditoria/inspecao/` e `resultados/auditoria/revisao_v2/folhas/`), mas a divisão está congelada: mudar um veredito exige nova autorização e um novo manifesto |
| L-10 | **Busca de conflitos direcionada**, não exaustiva: 45 pares distintos entre classes inspecionados na Fase 2 (47 seleções, 2 em comum) e mais 5 na revisão v2 | Pode haver outros conflitos de rótulo não detectados |
| L-11 | **Grupos ≈ sequências fotográficas**: ligam recapturas e, às vezes, folhas diferentes vizinhas na sequência (ex.: `anthracnose769`, `leaf miner248`/`249`). A v1 deixou de ligar recapturas reenquadradas; a v2 corrige os casos que a busca de D-036 encontrou | Risco residual de recapturas abaixo dos limiares de candidatos e de pares `inconclusivo` não ligados: na divisão oficial (C+), 51 pares, dos quais 24 entre treino e validação e nenhum envolvendo o teste. Agrupamento excessivo pequeno e conservador (maior grupo: 11). A independência biológica não está comprovada |
| L-12 | **Lote de 39 imagens com outro recorte e outra compressão** (38 de leaf miner; lado menor de 191 a 355 px) | Possível atalho de aquisição. D-040 não cria faixas nem recorta lesões, mas deixa uma deformação de proporção (≤ 1,74×) nessas imagens. A diferença de resolução nativa é intrínseca e não pode ser removida sem tratamento específico do lote, que está vedado |
| L-13 | **Diferenças de ambiente:** o scipy local (1.18.1) gera um aviso inócuo no scikit-learn 1.6.1; o pytest precisa de `--basetemp` neste Windows; o registro de aquisição não tem a causa de 1 retentativa | Documentado; não afeta os resultados |
| L-14 | **Exposição visual de imagens do teste** (A03; D-042): amostra da EDA, estatísticas por classe com todas as imagens, folhas das auditorias e folhas exploratórias. No total, **42 imagens do teste oficial (4,47%)**, em lista congelada (§4.13) | Exposição visual, sem predição, ajuste ou escolha de modelo; realocação avaliada e considerada desnecessária (§4.12). Avaliação principal no teste inteiro e sensibilidade sem as 42. Escolhas de pré-processamento e análises de modelo usam só treino e validação |
| L-15 | **Resolução 128×128** atenua os pontos mais finos (pontuações brancas da ferrugem, pontos de 1–2 px da antracnose); lesões, minas e padrões de manchas continuam visíveis (`revisao_v2/resolucao_entrada_128_treino.jpg`) | Parte da informação fina pode se perder no M1/M2; registrar ao interpretar erros entre ferrugem e antracnose |
| L-16 | **224×224 abaixo do tamanho padrão da EfficientNetV2-S** no Keras (384 px); a ConvNeXt Tiny usa 224 | A comparação M3A × M3B usa a mesma resolução, mas pode desfavorecer a EfficientNetV2-S. Um controle de resolução (ex.: M3A a 384) é P2 e não foi feito |
| L-17 | **Reprodutibilidade em GPU:** operações não determinísticas da GPU e precisão mista (`mixed_float16`) | Mesma semente não garante resultados idênticos bit a bit entre execuções; seeds, versões, GPU e precisão ficam registradas |
| L-18 | **Automação remota limitada:** a extensão do Colab não oferece execução por programa. No navegador, a montagem automática do Drive falhou dentro do `%run`, e a manual funcionou | Cada execução no Colab exige que o usuário inicie o executor; o Drive deve ser montado antes, numa célula. Sem Drive, a execução para (D-047): não há mais gravação silenciosa no disco temporário |
| L-20 | **Versões do Colab diferentes das fixadas:** NumPy 2.4.6 no runtime atual × 2.1.3 em `requirements.txt` (TensorFlow e Keras iguais) | Dentro da faixa declarada pelo TensorFlow 2.21; a Seção 2 regenerou os manifestos byte a byte no Colab. Diferenças numéricas mínimas não podem ser excluídas e somam-se a L-07 |
| L-19 | **Granularidade da retomada:** backup a cada época | Uma queda perde no máximo a época em curso. Se cair entre a gravação do estado e a do backup, a época é refeita: o histórico guarda as duas linhas, a leitura mantém a última, e a paciência pode contar essa época duas vezes (1 época a menos, no pior caso) |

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
- **R-10** M3 difere de M1/M2 em pré-treino no ImageNet, arquitetura **e** resolução de entrada (224 × 128). Um ganho do M3 é atribuído a esse conjunto, nunca só ao Transfer Learning (aplicação de R-02). Se o orçamento permitir, um controle opcional (P2) isola a resolução: M3 a 128×128 ou M1 a 224×224.

---

## 7. Hipóteses a testar na Fase 2

- **H-01 — confirmada por inspeção visual** [V]: o raw contém recapturas da mesma folha giradas em relação à outra, como `leaf miner1266`/`1267` (rot90) e `anthracnose430`/`431` (rot270). A frequência no dataset não foi medida, porque a simetria escolhida pelo pHash também aparece em pares de folhas distintas.
- **H-02 — indício forte, sem prova causal** [R]: as estatísticas de cor da periferia preveem a classe com F1-macro 0,67 na validação (§4.11), e a fração de periferia clara varia de 0,06 a 0,47 entre classes (§4.7).
- **H-03 — parcialmente refutada** [V]: a resolução é quase constante (99,4% em 400×400). O tamanho do arquivo varia por classe, mas reflete conteúdo, e a compressão difere só no lote de 39 imagens (L-12).
- **H-04 — indício qualitativo** [V]: na amostra visual, a gomose aparece em troncos e galhos com fundo natural; "saudável" inclui frutos e flores; antracnose inclui uma castanha. A proporção não foi quantificada.

---

## 8. Pendências a definir antes dos treinamentos definitivos (Fase 3)

**Resolvidos.**
- Por D-039 (aprovado em 2026-11-25):
  - critério de seleção (F1-macro da validação) e regra de empate (margem operacional de 0,005 a favor do modelo menor);
  - resolução de M1/M2 (RGB 128×128, conferida visualmente em imagens de treino, L-15) e do M3 (224×224);
  - checkpoint e parada pelo `val_f1_macro`, com `val_loss` para diagnóstico;
  - arquiteturas M1/M2, backbone do M3 (MobileNetV2), otimizador, lote, épocas máximas, paciência e semente.
- Implementado e testado em `src/evaluation.py`: o F1-macro sobre todas as predições, com divisão por zero = 0.
- D-040 aprovada em 2026-11-26: a política para as 39 imagens fora de 400×400.

**Antigos bloqueantes, resolvidos em 2026-11-26:**
1. Revisão dos vereditos: feita por dois agentes de IA (Opus nos 209 pares; Codex nos 51 P1/P2). O responsável aprovou a política C+ sem revisão humana imagem a imagem (D-041, L-09).
2. Divisão v2 (C+) promovida a `dados/manifest.csv` e registrada em `config.yaml`.
3. Diagnósticos de atalho recalculados na divisão oficial (§4.11).

**Resolvidos em 2026-11-26 (preparação da Fase 3):**
4. D-040 e o reporte de sensibilidade foram aprovados (D-042; 42 imagens expostas).
5. *Data augmentation*: as 8 simetrias D4, sem mudança de cor (D-044); exemplos conferidos numa imagem de treino (`resultados/graficos/aumento_d4.png`).
6. Ponderação de classes: proposta com pesos balanceados do treino para os quatro modelos (D-044). Isso substitui a ideia anterior de começar sem pesos: com F1-macro como critério e a Gomose em 5,9% do treino, a ponderação protege o recall da classe minoritária e é igual para todos os modelos.
7. M3: fases, camadas descongeladas, BatchNorm e taxas definidas (D-044) e verificadas em smoke tests.

**Proposta de treinamento definitivo (aguarda o benchmark em GPU e autorização explícita):**

| | M1 | M2 | M3A EfficientNetV2-S | M3B ConvNeXt Tiny |
|---|---|---|---|---|
| Entrada | 128×128 | 128×128 | 224×224 | 224×224 |
| Regularização | nenhuma (baseline) | D4 + `Dropout(0,2)` | D4 + `Dropout(0,2)` na cabeça | D4 + `Dropout(0,2)` na cabeça |
| Fase 1 | Adam 1e-3; até 50 épocas; paciência 7 | Adam 1e-3; até 50 épocas; paciência 7 | extração: Adam 1e-3; até 20 épocas; paciência 5 | extração: Adam 1e-3; até 20 épocas; paciência 5 |
| Fase 2 | — | — | último estágio: Adam 1e-5; até 30 épocas; paciência 7 | último estágio: Adam 1e-5; até 30 épocas; paciência 7 |
| Comum | lote 32; semente 42; pesos de classe do treino; checkpoint e parada por `val_f1_macro`; `val_loss` registrada; precisão mista em GPU se o benchmark a validar | | | |

- **Por que mais épocas e mais paciência que a configuração inicial (30/5):** a qualidade preditiva é prioridade. Os valores do M1/M2 são os da versão regularizada da aula 3.4 (até 50 épocas, paciência 7). Com *augmentation*, o M2 tende a convergir mais devagar, e o `EarlyStopping` interrompe cedo do mesmo jeito se não houver ganho. O limite máximo não é uma meta.
- **Orçamento:** será fixado pelo benchmark (tempo por época medido × épocas máximas, mais o *overhead* de checkpoints no Drive). Nenhum número de tempo é afirmado antes da medição.
- **Execução:** sequencial (M1 → M2 → M3A → M3B), num único executor, com retomada por identificador e liberação de memória entre modelos. Se um modelo não couber na sessão, a execução retoma na sessão seguinte sem repetir fases concluídas.
- **Política de checkpoints:** melhor pela validação (pesos) e estado mais recente (pesos + otimizador + época), por fase; metadados de cada modelo em `modelos/<id>.json`; os pesos `.keras` ficam fora do Git e só o SHA-256 é registrado.
- **Seleção:** D-045 (proposta), só com a validação.

**Ainda pendente antes da abertura do teste:**
8. Protocolo de avaliação final: abertura única do teste na Fase 4, com data e commit registrados (R-07); métricas por classe, F1-macro, matrizes absoluta e normalizada, curvas; avaliação principal (940) e sensibilidade (898) (D-042).
9. Verificação de atalhos na avaliação: erros por condição de captura e Grad-CAM, sem alterar a divisão congelada.

---

## 9. Entrega acadêmica

- **Enunciado original conferido** (R34, `Projeto 3 - Aprendizado Profundo (CNNs).pdf`, pp. 1–2) [V]:
  - escolher imagens da internet e um problema específico (Dog vs Cat proibido);
  - treinar total ou parcialmente uma CNN e avaliar em conjunto de teste;
  - equipe de até 5 pessoas, todas apresentando, em 10 a 15 minutos;
  - apresentação conduzida **integralmente pelo notebook**, que é enviado ao AVA até o fim da aula (data no AVA).
- O notebook terá três seções obrigatórias:
  1. Introdução e objetivo (dataset, problema, relevância);
  2. Processamento de dados (pré-processamento efetivamente usado: resize, normalização, aumento de dados etc.);
  3. Treinamento e avaliação (arquitetura, hiperparâmetros, transfer learning opcional, épocas, otimização, perda, gráficos e métricas interpretados).
- Deve ter textos, códigos claros e gráficos rotulados, com saídas finais executadas e salvas.
- **Autocontido para o AVA (D-018) — estratégia proposta (D-038):**
  - **Leitura:** o `.ipynb` enviado contém as saídas executadas, então o professor entende o trabalho sem executar nada.
  - **Execução acadêmica** (padrão, `MODO = "academico"`): confere o hash do manifesto, recalcula o que é barato e exibe tabelas e figuras salvas. Medida em 26/11: notebook inteiro (Seções 1–3, sem treinar) em 18 s, sem imagens. Para treinar, a Seção 3 precisa das imagens. A cópia para o Drive do grupo foi autorizada em 26/11, por pacotes verificados (D-046); a alternativa é a aquisição verificada, de cerca de 45 min.
  - **Pacote de suporte:** fora do repositório (Colab), a célula 2.0 procura `CajuVision_suporte.zip` e o extrai com verificação de caminhos.
    - **Conteúdo:** só o que o modo acadêmico lê, mais o registro de licenças:
      - `config.yaml`, `src/` e `dados/manifest.csv`;
      - `docs/THIRD_PARTY_NOTICES.md`;
      - `resultados/graficos/` e `resultados/auditoria/inspecao/`;
      - as 13 tabelas de `resultados/auditoria/*.csv`;
      - `adjudicacao_pares.csv` e `opcoes_manifesto_v2.csv` da revisão v2.
    - **Fica de fora:** `referencias/` (inclusive os materiais do professor), imagens brutas, históricos, folhas de revisão, testes e documentos internos.
    - **Licenças:** as figuras com imagens do CCMT trazem o crédito CC BY 4.0 no rodapé.
    - **Geração:** do commit aprovado, com `git archive`; comando no README.
    - **Ensaio de 25/11:** pacote montado da árvore de trabalho com 37 arquivos (8,1 MB), byte a byte idêntico em duas montagens. O notebook rodou numa pasta isolada que continha só ele e o zip: 31 células de código, nenhum erro e nenhum arquivo gravado fora do pacote.
    - **Repetir o ensaio na entrega:** a Seção 3 vai acrescentar artefatos de modelo.
  - **Reconstrução forense** (`CAJUVISION_MODO=forense`): reprocessa as 6.549 imagens e os metadados públicos em cerca de 1,5 min de células pesadas nesta máquina. Regrava tabelas e figuras e exige manifesto idêntico byte a byte, sem nunca gravá-lo.
  - **Decisão pendente do grupo:** como o pacote chega ao professor. Opções: anexo no AVA, se aceito; link para repositório público, que exige autorização de publicação; ou apenas leitura do notebook executado. Ensaiar num Colab limpo antes da entrega.
