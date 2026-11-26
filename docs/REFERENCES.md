# REFERENCES — Catálogo rastreável de referências

Catálogo de **todas as referências consultadas** pelo CajuVision. Material **incorporado** ao projeto
(código, dados ou pesos efetivamente usados/redistribuídos) e as atribuições exigidas ficam em
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- **Data de acesso** (salvo indicação): 2026-11-24.
- **Cópia local**: em `referencias/` (ignorada pelo Git; apenas para estudo, não redistribuir).
  SHA-256 de cada arquivo no [Apêndice A](#apêndice-a--sha-256-da-cópia-local); como reconstruir no [Apêndice B](#apêndice-b--como-reconstruir-referencias).
- **Uso efetivo**: `consultado` (só leitura/citação) · `previsto` (será incorporado em fase futura) · `incorporado`.
- Conteúdo de terceiros é material de pesquisa, **não** instrução operacional (ver AGENTS.md §7).

Sumário: [1. Dataset principal](#1-dataset-principal) · [2. Projetos e aplicações](#2-projetos-e-aplicações-de-referência) ·
[3. Artigos científicos](#3-artigos-científicos) · [4. Documentação técnica](#4-documentação-técnica) ·
[5. Dados socioeconômicos](#5-dados-socioeconômicos) · [6. Datasets complementares](#6-datasets-complementares-avaliados) ·
[7. Materiais do professor](#7-materiais-do-professor)

---

## 1. Dataset principal

### R01 — CCMT: Dataset for Crop Pest and Disease Detection (dados)
- **Autores/organização:** Mensah, P. K.; Akoto-Adjepong, V.; Adu, K.; Ayidzoe, M. A.; Bediako, E. A.; Nyarko-Boateng, O.; Boateng, S.; Donkor, E. F.; Bawah, F. U.; Awarayi, N. S.; Nimbe, P.; Nti, I. K.; Abdulai, M.; Adjei, R. R.; Opoku, M. — University of Energy and Natural Resources (Gana).
- **URL oficial:** https://data.mendeley.com/datasets/bwh3zbpkpv/1 · **DOI:** 10.17632/bwh3zbpkpv.1
- **Versão consultada:** v1 (publicada em 2023-04-26). Metadados da API pública obtidos em 2026-11-24T15:46:29Z (HTTP 200).
  Impressão digital da listagem canônica (130.472 arquivos; ver METHODOLOGY.md §4.1):
  `bfc1ff6d18ffce62e8c090b62a6c317a730ca608c0494b4d55f51402a5d1a50c` — idêntica nas coletas da Fase 0 e da Fase 1.
- **Licença:** CC BY 4.0 (campo `data_licence` da API).
- **Finalidade:** dataset principal da V1 — somente o subconjunto `Raw Data/CCMT Dataset/Cashew`.
- **Contribuição metodológica:** 6.549 imagens de cajueiro em 5 pastas (`anthracnose` 1.729, `gumosis` 392, `healthy` 1.368, `leaf miner` 1.378, `red rust` 1.682), com SHA-256 por arquivo nos metadados, o que permite download seletivo verificável.
- **Limitações:** coleta só em Gana (out–dez/2022); imagens já recortadas e reduzidas pelos autores; sem identificadores de planta ou propriedade; sem classe de oídio; o split oficial "CCMT Dataset-Augmented" contém arquivos idênticos entre treino e teste. O achado foi reproduzido na Fase 2: 1.665 de 6.901 arquivos de teste (24,13%), pelos hashes publicados e com amostra de 5 pares verificada byte a byte (METHODOLOGY.md §4.2).
- **Permissões/restrições:** permite copiar, adaptar e redistribuir, com crédito, link da licença, indicação de alterações e sem sugerir endosso.
- **Uso efetivo:**
  - imagens **usadas localmente** desde a Fase 2: 6.549 arquivos em `dados/brutos/`, ignorado pelo Git e verificado por SHA-256;
  - **incorporado** em figuras derivadas, com atribuição (THIRD_PARTY_NOTICES.md §1.1).
- **Cópia local dos metadados:** `referencias/datasets_documentacao/ccmt/`.

### R02 — Artigo descritor do CCMT
- **Citação:** Mensah, P. K. et al. (2023). CCMT: Dataset for crop pest and disease detection. *Data in Brief*, 49, 109306.
- **URL/DOI:** https://doi.org/10.1016/j.dib.2023.109306 · PMCID PMC10285554
- **Versão consultada:** versão publicada; texto integral em JATS XML obtido via NCBI E-utilities (2026-11-24).
- **Licença:** CC BY 4.0 (© 2023 The Author(s)).
- **Finalidade:** metodologia de coleta e anotação do dataset.
- **Contribuição metodológica:** câmera Canon EOS Rebel T7; rotulagem por virologistas e fitopatologistas com troca cruzada entre pares e conferência de consenso (imagens sem consenso eliminadas); pré-processamento dos autores com recorte da região de interesse e redução de tamanho; fundos branco, amarelo, marrom, cinza e natural; direções de captura "frontal" e "frontal rotacionada 180°".
- **Limitações:** a Tabela 2 diverge dos arquivos publicados (anthracnose 1.701 × 1.729; leaf miner 1.358 × 1.378); a tabela de especificações da câmera contém itens aparentemente incompatíveis com uma DSLR (ex.: "Optical Zoom Min 60x", "UHD 4K"); não define critérios visuais nem agente causal por classe.
- **Permissões/restrições:** CC BY 4.0. **Uso efetivo:** `consultado`.
- **Cópia local:** `referencias/artigos/mensah2023_ccmt_dib_PMC10285554_jats.xml` (o PDF não foi obtido: o renderizador do Europe PMC respondeu 403 e não houve tentativa de contornar).

---

## 2. Projetos e aplicações de referência

### R03 — CADI AI (Cashew Disease Identification with AI)
- **Organização:** KaraAgro AI Foundation (Gana).
- **URLs e versões consultadas:**
  - GitHub: https://github.com/karaagro/cadi-ai — commit `10e586b091604df2e93d72074e2ee023659a91ee` (2024-01-10, "Merge pull request #37 from karaagro/dev").
  - Dataset no Hugging Face: https://huggingface.co/datasets/KaraAgroAI/CADI-AI (API: `KaraAgro-AI/CADI-AI`) — revisão `8e01d1302efbf34f79074f98a4ee55f753e36bf1` (lastModified 2026-07-30).
  - Modelo no Hugging Face: https://huggingface.co/KaraAgroAI/CADI-AI — revisão `5984a6f3a5f1a37a26c0675f045b2079d322b20b` (lastModified 2026-07-31).
- **Licença — CONFLITO:**
  - o README do GitHub declara GNU AGPL-3.0 para "training data, AI model and CADI AI demo-application" (o link aponta para o LICENSE do YOLOv5);
  - o repositório **não contém arquivo LICENSE**;
  - o card do dataset no HF declara `cc-by-sa-4.0`;
  - o card do modelo no HF declara `agpl-3.0`.
- **Finalidade:** estudo do ciclo de vida de dados e IA em cajueiro (Gana); referência de *datasheet*.
- **Contribuição metodológica:** detecção de objetos (YOLOv5x; mAP 0,648 segundo o README) em imagens de drone (1600×1300) do Bono, Gana; 3 classes (abiotic, insect, disease); aplicativo Flutter com servidor Python.
- **Limitações:** tarefa diferente (detecção × classificação); contagens divergentes (README: 4.736 imagens; card HF: 10.085 imagens em train/valid/test); licença conflitante.
- **Permissões/restrições:** **somente estudo** (determinação do responsável). Não copiar, adaptar, incorporar nem executar código; não misturar dados. O repositório contém binários (ex.: `objectbox` macOS), que não devem ser executados.
- **Uso efetivo:** `consultado`.
- **Cópia local:** `referencias/projetos/cadi-ai/` (clone no commit acima; 130 arquivos rastreados) e `referencias/datasets_documentacao/cadi-ai/` (cards e respostas da API do HF).

### R04 — cashew-leaf-disease-classification (AlAsiri-Ali)
- **Autor:** AlAsiri-Ali (GitHub).
- **URL:** https://github.com/AlAsiri-Ali/cashew-leaf-disease-classification — commit `f7c4b66be7c2f4a1ce9ca6b3b3bb8525a7325e5c` (2026-07-01, "Add project documentation").
- **Licença:** **nenhuma** (sem arquivo LICENSE; a API do GitHub não detecta licença). Regime padrão: todos os direitos reservados.
- **Finalidade:** comparação de práticas sobre o mesmo subconjunto do CCMT.
- **Contribuição metodológica:** pipeline PyTorch/timm (EfficientNet-B0, ResNet-18, VGG-16, DenseNet-121); split estratificado aleatório 70/15/15 (`sklearn.train_test_split`); class weights; AdamW e *cosine annealing*. Resultado reportado no README: EfficientNet-B0 com 98,58% de acurácia e 0,9880 de F1-macro no teste.
- **Limitações:** não controla duplicatas nem quase-duplicatas entre conjuntos, logo os resultados **não são comparáveis** com um protocolo agrupado; framework diferente (PyTorch).
- **Permissões/restrições:** **somente leitura e estudo**. Não copiar, adaptar, incorporar nem executar código, figuras ou textos; citar apenas como trabalho relacionado.
- **Uso efetivo:** `consultado`. **Cópia local:** `referencias/projetos/cashew-leaf-disease-classification/` (clone no commit acima; 18 arquivos).

### R05 — Cashew Protect
- **Organização:** ICAR – Directorate of Cashew Research (Puttur, Karnataka, Índia). Financiamento citado na página: RKVY-RAFTAAR, Government of Karnataka.
- **URL:** https://cashewresearch.in/cashewprotect/ (acesso em 2026-11-24; o domínio `cashewprotect.icar.gov.in` não respondeu).
- **Licença:** © ICAR – Directorate of Cashew Research; sem dados, código ou modelo publicados.
- **Finalidade:** exemplo de aplicação real de IA de visão na fitossanidade do cajueiro.
- **Contribuição:** escopo declarado na página — meta de 60 pragas, 20 doenças e 10 deficiências nutricionais; cobertura atual de 9 pragas, 2 doenças e 1 deficiência.
- **Limitações:** sem métricas ou dados verificáveis; a página tem aviso de uso apenas informativo.
- **Uso efetivo:** `consultado`. **Cópia local:** nenhuma.

### R06 — Monitora Caju (Embrapa Agroindústria Tropical)
- **Organização:** Embrapa Agroindústria Tropical (Fortaleza, CE).
- **URLs:** página do produto https://www.embrapa.br/en/busca-de-solucoes-tecnologicas/-/produto-servico/13676/monitora-caju · aplicativo https://monitoracaju.cnpat.embrapa.br
- **Publicação:** MARTINS, M. V. V.; MESQUITA, A. L. M.; VIANA, M. J. A.; MENDES, D. F.; CARROMEU, C. *‘Monitora Caju’: instruções para o uso do aplicativo.* Fortaleza: Embrapa Agroindústria Tropical, abr. 2026 (Comunicado Técnico, 298). ISSN 1679-6527 / e-ISSN 1679-6535. Infoteca: http://www.infoteca.cnptia.embrapa.br/infoteca/handle/doc/1186771
- **Licença:** acesso aberto, com "Todos os direitos reservados à Embrapa" no PDF. Só citar; não reproduzir trechos extensos.
- **Finalidade:** fundamentação regional e necessidades dos produtores.
- **Contribuição:**
  - Aplicativo PWA offline (beta, lançado em 2026) que auxilia diagnóstico, monitoramento e manejo do oídio (*Pseudoidium anacardii*, nome da página do produto), da traça-das-castanhas (*Anacampsis phytomiella*) e da broca-das-pontas, com índices de infestação e mapas.
  - O oídio é a única **doença** entre os três alvos (os outros dois são pragas) e **não existe no CCMT**.
  - Segundo o CT 298, o app forma um banco de dados com **imagens** da doença e das pragas registradas nas inspeções de campo: possível fonte brasileira para a V2, mediante parceria.
- **Limitações:** **não é visão computacional** (corrige o PDF, ver METHODOLOGY.md E-08); não fornece imagens nem dados.
- **Uso efetivo:** `consultado`. **Cópia local:** `referencias/artigos/martins2026_monitora-caju_embrapa-comt298.pdf`.

---

## 3. Artigos científicos

Licenças dos artigos do arXiv lidas no registro OAI-PMH oficial (`export.arxiv.org/oai2`, cópias em `referencias/artigos/metadados_arxiv/`).
"arXiv não exclusiva" = http://arxiv.org/licenses/nonexclusive-distrib/1.0/: permite leitura e cópia para estudo pessoal, mas **não** concede direito de redistribuição.

| ID | Referência | Identificadores | Licença | Contribuição para o CajuVision | Cópia local |
|---|---|---|---|---|---|
| R07 | Mohanty, S. P.; Hughes, D. P.; Salathé, M. (2016). Using Deep Learning for Image-Based Plant Disease Detection. *Front. Plant Sci.* 7:1419 | DOI 10.3389/fpls.2016.01419 · PMC5032846 | CC BY 4.0 | 99,35% no teste do PlantVillage, mas acurácia "just above 31%" em imagens de outras condições. Fundamenta a limitação de generalização. **Limitação:** imagens de condições controladas | PDF (Frontiers) + JATS |
| R08 | Selvaraju, R. R. et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization | arXiv:1610.02391**v4**; ICCV 2017 (DOI 10.1109/ICCV.2017.74); IJCV 2020 (DOI 10.1007/s11263-019-01228-7) | arXiv não exclusiva | Método de explicabilidade (P1). **Limitação:** resolução da última camada convolucional; relevância não é causalidade | PDF v4 |
| R09 | Kapoor, S.; Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9):100804 | DOI 10.1016/j.patter.2023.100804 · PMC10499856 | CC BY 4.0 | Vazamento encontrado em 294 artigos de 17 áreas; taxonomia de 8 tipos de vazamento. Base do checklist de vazamento | JATS |
| R10 | Noyan, M. A. (2022). Uncovering bias in the PlantVillage dataset | arXiv:2206.04374**v1** | CC BY 4.0 | Modelo com 8 pixels de fundo atinge 49,0% de acurácia (acaso: 2,6%). Base do teste de atalho por fundo | PDF |
| R11 | Geirhos, R. et al. (2020). Shortcut learning in deep neural networks. *Nat. Mach. Intell.* | DOI 10.1038/s42256-020-00257-z · arXiv:2004.07780**v5** | arXiv não exclusiva | Conceito de *shortcut learning* | PDF (arXiv) |
| R12 | Adebayo, J. et al. (2018). Sanity Checks for Saliency Maps | arXiv:1810.03292**v3** | arXiv não exclusiva | Testes de randomização de parâmetros e de dados para mapas de saliência (P2) | PDF |
| R13 | Barbedo, J. G. A. (2018). Impact of dataset size and variety on the effectiveness of deep learning and transfer learning for plant disease classification. *Comput. Electron. Agric.* | DOI 10.1016/j.compag.2018.08.013 | Elsevier (não OA) | Efeito do tamanho e da variedade do dataset (resumo lido via Europe PMC) | — (não baixado) |
| R14 | Barbedo, J. G. A. (2018). Factors influencing the use of deep learning for plant disease recognition. *Biosyst. Eng.* | DOI 10.1016/j.biosystemseng.2018.05.013 | Elsevier (não OA) | Fatores que limitam o deep learning em fitopatologia. **Só metadados (Crossref) confirmados;** resumo não obtido | — |
| R15 | Sandler, M. et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR | DOI 10.1109/CVPR.2018.00474 · arXiv:1801.04381**v4** | arXiv não exclusiva | Backbone candidata do M3 até 25/11; **substituída** em 26/11 (D-043) | PDF (arXiv) |
| R16 | Tan, M.; Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for CNNs. ICML | arXiv:1905.11946**v5** | arXiv não exclusiva | Contexto da família EfficientNet (o M3A usa a EfficientNetV2, R39) | PDF |
| R39 | Tan, M.; Le, Q. V. (2021). EfficientNetV2: Smaller Models and Faster Training. ICML | arXiv:2104.00298 (citado no código do Keras 3.13.2) | não verificada | Arquitetura do M3A (D-043) | — (não baixado) |
| R40 | Liu, Z. et al. (2022). A ConvNet for the 2020s. CVPR | arXiv:2201.03545 (citado no código do Keras 3.13.2) | não verificada | Arquitetura do M3B (D-043) | — (não baixado) |
| R17 | Yosinski, J. et al. (2014). How transferable are features in deep neural networks? NeurIPS 27 | arXiv:1411.1792**v1** | arXiv não exclusiva | Justifica o fine-tuning parcial | PDF |
| R18 | Guo, C. et al. (2017). On Calibration of Modern Neural Networks | arXiv:1706.04599**v2** | arXiv não exclusiva | O score softmax não é probabilidade calibrada (ressalva da inferência) | PDF |
| R19 | Shorten, C.; Khoshgoftaar, T. M. (2019). A survey on Image Data Augmentation for Deep Learning. *J. Big Data* | DOI 10.1186/s40537-019-0197-0 | CC BY 4.0 | Fundamentação do augmentation | PDF (Springer) |
| R20 | Mitchell, M. et al. (2019). Model Cards for Model Reporting. FAT* 2019 | DOI 10.1145/3287560.3287596 · arXiv:1810.03993**v2** | arXiv não exclusiva | Modelo para os metadados JSON por modelo | PDF (arXiv) |
| R21 | Gebru, T. et al. (2021). Datasheets for Datasets. *CACM* | DOI 10.1145/3458723 · arXiv:1803.09010**v8** | arXiv não exclusiva | Ficha técnica (*datasheet*) do CCMT na metodologia | PDF (arXiv) |
| R22 | Hughes, D. P.; Salathé, M. (2015). An open access repository of images on plant health… (PlantVillage) | arXiv:1511.08060**v2** | CC BY-NC-SA 4.0 | Contexto histórico | PDF |
| R23 | Akogo, D. et al. (2023). Localized Data Work as a Precondition for Data-Centric ML: A Case Study of Full Lifecycle Crop Disease Identification in Ghana | arXiv:2307.01767**v1** | CC0 1.0 | Contexto do CADI-AI e trabalho de dados localizado | PDF |
| R24 | Jayaprakash, V. et al. (2023). Cashew dataset generation using augmentation and RaLSGAN and a transfer learning based tinyML approach towards disease detection | arXiv:2304.08766**v1** | arXiv não exclusiva | Dataset indiano de antracnose × saudável; sem oídio | PDF |
| R25 | Dey, S. et al. (2026). Generation and Utilization of an Augmented Cashew Leaf Dataset for Disease Analysis using Transfer Learning. *Indian J. Agric. Res.* 60(3):428–435 | DOI 10.18805/IJARe.A-6479 | Artigo CC BY (página do artigo) | Único trabalho encontrado com **oídio** do cajueiro (Meghalaya, Índia; 1.274 imagens originais; 4 classes). **Hospedagem do dataset não confirmada** | — (PDF não localizado na página) |

---

## 4. Documentação técnica

### R26 — Keras 3 (código e guias)
- **Organização:** Keras team (Google). **Licença:** Apache-2.0.
- **Versão consultada:** pacote `keras==3.13.2` instalado no `.venv`. Guia https://keras.io/guides/transfer_learning/ (acesso em 2026-11-24).
- **Contribuição:**
  - No código instalado, a EfficientNet aplica `Rescaling(1/255)` e `Normalization` internamente e espera pixels em [0, 255]; `efficientnet.preprocess_input` não altera a entrada.
  - `mobilenet_v2.preprocess_input` escala os pixels para [−1, 1].
  - O guia recomenda chamar a base com `training=False` no fine-tuning (BatchNorm em modo de inferência) e usar learning rate muito baixo.
  - **Verificado em 2026-11-26 no código instalado** (`keras/src/applications/efficientnet_v2.py`, `convnext.py`, `callbacks/backup_and_restore.py`, `layers/preprocessing/image_preprocessing/random_flip.py`, `backend/tensorflow/trainer.py`):
    - `EfficientNetV2S`: `include_preprocessing=True` aplica `Rescaling(1/128, offset=-1)`; tamanho padrão de 384 px; pesos em `.../keras-applications/efficientnet_v2/`, com MD5 registrado;
    - `ConvNeXtTiny`: `Normalization` com média e variância do ImageNet na escala 0–255; tamanho padrão de 224 px; pesos ImageNet-1k em `.../keras-applications/convnext/`, com SHA-256 registrado. O docstring aponta o repositório oficial e o repositório de conversão;
    - `RandomFlip("horizontal_and_vertical")` usa um sorteio só para os dois eixos;
    - `BackupAndRestore` salva pesos e otimizador e grava a época em `model._initial_epoch`, que o `fit` lê e só o construtor zera (METHODOLOGY.md §4.5).
- **Uso efetivo:** `consultado` (dependência de software; ver THIRD_PARTY_NOTICES.md §3). As arquiteturas oficiais são **usadas** pelo M3A e pelo M3B (D-043), sem cópia de código.

### R27 — Exemplo oficial de Grad-CAM (keras-io)
- **Autoria:** fchollet (criado em 2020/04/26; modificado em 2021/03/07). **Licença:** Apache-2.0 (repositório keras-team/keras-io).
- **URL:** https://keras.io/examples/vision/grad_cam/ · fonte `examples/vision/grad_cam.py`; HEAD do keras-io em 2026-11-24: `f5891b3cd4df69f6bd5a3c26ea92310f3a973626`.
- **Finalidade:** referência de implementação. **Uso efetivo:** `consultado`. Uma eventual adaptação exige autorização, atribuição e indicação de modificações (Apache-2.0 §4).

### R28 — Pesos pré-treinados no ImageNet (Keras Applications)
- **Fontes dos pesos (código do Keras 3.13.2):** `https://storage.googleapis.com/keras-applications/` (EfficientNet) e `https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/`.
- **Licença:** **não declarada explicitamente** para os pesos. O repositório `keras-team/keras-applications` está arquivado (licença "NOASSERTION" segundo a API do GitHub, Fase 0).
  Os termos do ImageNet restringem o uso a "non-commercial research and educational purposes", mas isso foi **verificado só por fonte secundária**: o site image-net.org não respondeu e o espelho no Hugging Face exige login.
- **Pesos usados a partir de 2026-11-26 (D-043), baixados por `keras.utils.get_file` com conferência do hash registrado no Keras:**
  - `https://storage.googleapis.com/tensorflow/keras-applications/efficientnet_v2/efficientnetv2-s_notop.h5`: 82.420.632 bytes; SHA-256 `8aac964b3e47a8c0d2aec6b6104baf37c584d7aacab0ad5526b460aef3383e6a`; MD5 `af0682fb74e8c54910f2d4393339c070`, igual ao registrado no Keras;
  - `https://storage.googleapis.com/tensorflow/keras-applications/convnext/convnext_tiny_notop.h5`: 111.650.432 bytes; SHA-256 `d547c096cabd03329d7be5562c5e14798aa39ed24b474157cef5e85ab9e49ef1`, igual ao registrado no Keras.
- **Licenças do código de origem** (API do GitHub, `/repos/<repo>/license`, consultada em 2026-11-26):
  - `google/automl` (EfficientNetV2 oficial): Apache-2.0;
  - `facebookresearch/ConvNeXt`: MIT;
  - `sayakpaul/keras-convnext-conversion` (conversão citada no código do Keras): Apache-2.0;
  - `keras-team/keras`: Apache-2.0.

  Os arquivos de pesos em si não trazem licença.
- **Uso efetivo:** `usado` (M3A e M3B), com download em tempo de execução e **sem redistribuir** os pesos base. As origens e os hashes ficam em `config.yaml` e nos metadados de cada modelo. Reavaliar antes de qualquer uso não acadêmico.

### R29 — Ambiente Google Colab
- **Fontes:**
  - FAQ de runtimes: https://research.google.com/colaboratory/runtime-version-faq.html (runtime 2026.10: Ubuntu 24.04.5, Python 3.13, numpy 2.1.3, TensorFlow 2.21.0).
  - `pip-freeze.txt` de https://github.com/googlecolab/backend-info no commit `92a2364a` (2026-10-02): keras 3.13.2, pandas 2.2.3, scikit-learn 1.6.1, matplotlib 3.10.0, pillow 11.3.0, PyYAML 6.0.3, pytest 8.4.2.
  - HEAD em 2026-11-24: `0cadcd710afa324ca2a7541d6a1dca97a11ae2e2`, já com numpy 2.4.6 (posterior ao runtime 2026.10).
- **Uso efetivo:** `consultado` (base para fixar as versões de `requirements.txt`).

### R30 — Gemini CLI (configuração de contexto)
- **Fonte:** `docs/reference/configuration.md` de https://github.com/google-gemini/gemini-cli no commit `03862c4164844c6cf8063b4cc48546ec1609cf2e`.
- **Contribuição:** `context.fileName` (string ou lista) define o(s) arquivo(s) de contexto (padrão: `GEMINI.md`). Permite apontar para `AGENTS.md` sem duplicar instruções.
- **Uso efetivo:** `consultado`.

### R35 — Mendeley Developer Portal: Datasets API resources
- **Organização:** Elsevier/Mendeley. **URL:** https://dev.mendeley.com/overview/datasets_resources.html (acesso em 2026-11-24).
- **Contribuição:** a documentação informa que o conteúdo não é baixado pelo endpoint de conteúdo do arquivo, e sim pela **URL de download de cada arquivo**, obtida nos metadados. Isso sustenta a decisão de aquisição arquivo a arquivo (METHODOLOGY.md D-029).
- **Uso efetivo:** `consultado`.

### R36 — Mendeley Data: FAQ
- **URL:** https://data.mendeley.com/faq (acesso em 2026-11-24).
- **Contribuição:** não documenta download seletivo por pasta. Fontes secundárias descrevem o botão "Download All", que gera um zip do dataset inteiro (8,42 GB, quatro culturas), opção vetada pelo responsável.
- **Uso efetivo:** `consultado`.

### R38 — Extensão oficial do Google Colab para o VS Code
- **Organização:** Google. **Identificador:** `google.colab` ("Colab"), versão **0.9.7** instalada em 2026-11-26 com autorização do responsável (`code --install-extension Google.colab`).
- **Fontes** (acesso em 2026-11-26):
  - https://marketplace.visualstudio.com/items?itemName=Google.colab;
  - https://github.com/googlecolab/colab-vscode (README e guia do usuário; licença Apache-2.0);
  - anúncio em https://developers.googleblog.com/en/google-colab-is-coming-to-vs-code;
  - manifesto `package.json` da extensão instalada.
- **Contribuição** [V]:
  - exige VS Code ^1.99.3 e a extensão Jupyter (`ms-toolsai.jupyter`);
  - conexão por *Select Kernel > Colab* (servidor automático ou "New Colab Server", com escolha de máquina) e login Google por OAuth no navegador;
  - comandos de interface `Upload to Colab`, `Download...`, `Mount Google Drive to Server...`, `Mount Server to Workspace...` (experimental) e terminal;
  - **nenhuma API documentada para executar células por programa**: a execução se dá pela interface de notebook.
- **Uso efetivo:** `consultado` e instalado como ferramenta do usuário (não incorporada ao repositório). Base de D-046 e L-18.

### R37 — DataCite: registro do DOI do CCMT
- **URL:** https://api.datacite.org/dois/10.17632/bwh3zbpkpv.1 (acesso em 2026-11-24).
- **Contribuição:**
  - DOI da versão 1 em estado *findable*, publicado pela Mendeley em 2023;
  - relação `IsVersionOf` com o DOI conceitual `10.17632/bwh3zbpkpv`;
  - direitos: Creative Commons Attribution 4.0 International;
  - nenhuma versão posterior registrada.
  Corrobora a verificação de versão oficial feita pelos metadados.
- **Uso efetivo:** `consultado`.

---

## 5. Dados socioeconômicos

### R31 — IBGE, Produção Agrícola Municipal (PAM), Tabela 1613
- **Organização:** Instituto Brasileiro de Geografia e Estatística (IBGE).
- **URL:** https://sidra.ibge.gov.br/tabela/1613 · consulta usada (API oficial):
  `https://apisidra.ibge.gov.br/values/t/1613/n1/all/n3/23/v/214,215/p/2023,2024,2025/c82/2725`
  (variáveis 214 = quantidade produzida, t; 215 = valor da produção, mil R$; produto 2725 = castanha de caju; Brasil e Ceará).
- **Versão consultada:** resposta obtida em 2026-11-24T15:47:19Z (HTTP 200). Dados da PAM podem ser revisados pelo IBGE.
- **Licença:** dados públicos oficiais; citar o IBGE como fonte.
- **Contribuição:** indicadores verificados (METHODOLOGY.md §4.3). Corrigem o "63,3%" do PDF (E-01).
- **Uso efetivo:** `consultado`. **Cópia local:** `referencias/datasets_documentacao/ibge/`.

---

## 6. Datasets complementares avaliados

Nenhum é usado na V1 (decisão D-001). Avaliados por causa da ausência de oídio no CCMT.

| ID | Dataset | Organização | Licença | Situação verificada | Uso |
|---|---|---|---|---|---|
| R32 | Cashew Leaf Dataset — Mendeley `xx94td2tyt` v1 (DOI 10.17632/xx94td2tyt.1) | Mate, S. R. et al. (Government Polytechnic e colaboradores; Índia Ocidental) | CC BY 4.0 | 500 arquivos (a descrição diz 505) em 2 pastas: `Healthy Leaf` 250 e `Infected Leaf` 250 (doenças misturadas, sem oídio); cerca de 1,06 GB | Candidato a validação externa binária (P2); não baixado |
| R33 | Multi-Crop Leaf Disease Dataset — Mendeley `3xd9n7jpc8` v1 (DOI 10.17632/3xd9n7jpc8.1) | Srabon, T. H.; Siddiquee, S. M. T. (Daffodil International University) | CC BY 4.0 | 7.255 imagens, 21 classes, 480×360; caju só com `fungal infection` e `healthy`; um único zip de 523,3 MB | Não usado |

---

## 7. Materiais do professor

### R34 — Materiais da disciplina (Prof. Caio Ponte)
- **Situação:** **disponíveis** em `referencias/materiais_professor/` desde 2026-11-24 (29 arquivos; ignorados pelo Git; uso acadêmico interno, **não redistribuir**). Conferidos em 2026-11-25.
- **Arquivos usados no projeto** (SHA-256 no Apêndice A):
  - `Projeto 3 - Aprendizado Profundo (CNNs).pdf` — enunciado, T326, turmas 16/17, 2 páginas;
  - `3.1-Redes Neurais Artificiais (RNA).pdf`, `3.2-Perceptron e MLP.ipynb`, `3.3-Redes Neurais Convolucionais (CNNs).pdf`, `3.4-Redes Convolucionais.ipynb`.
  - Os outros 24 arquivos (unidades 0–2: introdução, estatística, pandas, aprendizado de máquina clássico) não foram usados.
- **Contribuição** [V]:
  - **Enunciado:** escolher imagens da internet e um problema (Dog vs Cat proibido; Kaggle só como sugestão); treinar total ou parcialmente uma CNN e avaliá-la em teste; equipe de até 5; apresentação de 10–15 min conduzida pelo notebook, enviado ao AVA até o fim da aula; estrutura obrigatória em três seções (METHODOLOGY.md §9).
  - **Aula 3.4, células 11–28:**
    - `image_dataset_from_directory` com 180×180 e lote 32; `Rescaling(1/255)`;
    - `Conv2D` 16/32/64 (3×3, `same`, ReLU) + `MaxPool2D`, `Flatten`, densas 128/64 e saída sigmoide; Adam 0,001, perda binária;
    - versão regularizada: `RandomFlip`, `RandomRotation(0,1)`, `RandomZoom(0,1)`, `Dropout(0,2)`, até 50 épocas, `EarlyStopping(patience=7)` e `ModelCheckpoint` por `val_loss`.
  - **Aula 3.2:** demonstra `Dense(10, softmax)` com entropia cruzada esparsa (saída multiclasse).
  - D-039 (M1/M2) segue esse percurso, adaptado a 5 classes.
- **Impacto:** substitui a fonte secundária (PDF do plano) para os requisitos; L-08 resolvida.
- **Uso efetivo:** `consultado`; nenhum código copiado.

---

## Apêndice A — SHA-256 da cópia local

Verificação: na raiz do projeto, `sha256sum -c` sobre as linhas abaixo. Os clones de `referencias/projetos/` são verificados pelo commit (`git -C <pasta> rev-parse HEAD`).
O JSON do dataset do Mendeley muda a cada coleta por causa de campos voláteis (contadores, expiração de links); para ele, vale a impressão digital da listagem canônica (R01).

```text
654cb2393d1e2bf96374c2d8bf85d2561ed9a162ce58249e640d7685701c9ce0 *referencias/artigos/adebayo2018_saliency-sanity_arxiv1810.03292v3.pdf
80e9822709c89ca47c4cab604ae1673d839c8495afdb51e2717676f77827f7fa *referencias/artigos/akogo2023_localized-data-work_arxiv2307.01767v1.pdf
c7f595988ee2c109631d5173fdae37ff1774c68ec17add51bd012f2a6e8792d0 *referencias/artigos/gebru2021_datasheets_arxiv1803.09010v8.pdf
da93a1633b56f6590836afaf3794c6131d38d53629e2cf9d219deb274d91ec15 *referencias/artigos/geirhos2020_shortcut-learning_arxiv2004.07780v5.pdf
cb654a65acb785ed4387d6c2db1301d065075dddc2d363676836a2f2a14bc50d *referencias/artigos/guo2017_calibration_arxiv1706.04599v2.pdf
5a4582adbf6b40d204e9227960bb3ae4b23929f2bde2e8f01b6c5e0e24a37220 *referencias/artigos/hughes2015_plantvillage_arxiv1511.08060v2.pdf
13b6bea0d882211ef14a177083045fa27ab7b59121f5a5d0d525b032d891d0f0 *referencias/artigos/jayaprakash2023_cashew-ralsgan_arxiv2304.08766v1.pdf
3b55e3b27660e4ad05e961931cf6839b846a59b2075921d3e25d427ec58f2679 *referencias/artigos/kapoor2023_leakage_patterns_PMC10499856_jats.xml
5982e9a5d697aa00db1e804db0a10d6b0f2176445d02dd3d3cf3e2ff921abf94 *referencias/artigos/martins2026_monitora-caju_embrapa-comt298.pdf
d93f1d1a7753cbe3dc18290824b9c131152eaa79e7b7f1ce3eb5c25e705dd024 *referencias/artigos/mensah2023_ccmt_dib_PMC10285554_jats.xml
5f40c90bf5c849f4888f9cb021f143328d77360ad73987399534794028b12bd2 *referencias/artigos/metadados_arxiv/oai_arXiv_1411.1792.xml
7878172516aa503a75604610bdeb14ed9186464854715107c4105475b13520ea *referencias/artigos/metadados_arxiv/oai_arXiv_1511.08060.xml
d8a3736947476cac813a853342c03dff565482a606b0cb4382ca329cf05239a3 *referencias/artigos/metadados_arxiv/oai_arXiv_1610.02391.xml
ac9ba334e8bbd4c5071b1f1038fc02b71336c3e3047d02e266c5b221a488617e *referencias/artigos/metadados_arxiv/oai_arXiv_1706.04599.xml
fd9f6c18ffac83b99e07de04a981661e376378c2b6a26db2486ebdb69ff27f24 *referencias/artigos/metadados_arxiv/oai_arXiv_1801.04381.xml
b7baa595a54036117616a940f3f6cb5830238f386f233ff297262c8020692a1f *referencias/artigos/metadados_arxiv/oai_arXiv_1803.09010.xml
7b31445424df53e7d2261f76d555bfc37afef42fb90d42c5ff29248932d9212e *referencias/artigos/metadados_arxiv/oai_arXiv_1810.03292.xml
732ceba226744ddfc56f8fa5c6162a9c8993790b3fc1471a69910e47cba845e7 *referencias/artigos/metadados_arxiv/oai_arXiv_1810.03993.xml
f9d86ac5f56afce489a7bd10090edd8ea111f69b1721abb295a32212883dd855 *referencias/artigos/metadados_arxiv/oai_arXiv_1905.11946.xml
33b8081555cc4b3f70e8ec64577a3d64ef926c20adba880e7a2b95e5f94034e2 *referencias/artigos/metadados_arxiv/oai_arXiv_2004.07780.xml
07105ae72d4e86f79c347672962fb0e50b43c66bb9ffe09e3cec92ce2b402038 *referencias/artigos/metadados_arxiv/oai_arXiv_2206.04374.xml
083f533b72944e32ac9efd3cb15cffee14e81ea9487480644243030ccf58bd5e *referencias/artigos/metadados_arxiv/oai_arXiv_2304.08766.xml
b6a5449a8e67e67ecba73d7283d1decd78d2ebcfa9ea0cdf22e6de0e171400c1 *referencias/artigos/metadados_arxiv/oai_arXiv_2307.01767.xml
a4049cdc78c3d635bdfb5165e495b0672d85690d66ccd6f149079d6e11e64aa1 *referencias/artigos/mitchell2019_model-cards_arxiv1810.03993v2.pdf
151ce25d20f26400993ccb2d58a6444cd40453c74d9725a3973a3a857371e532 *referencias/artigos/mohanty2016_plant-disease-dl_fpls.pdf
53db4351bfe451b340c64484d81a1c8f0008f437b203ed64687d932a2e37cdda *referencias/artigos/mohanty2016_plant-disease-dl_fpls_PMC5032846_jats.xml
4ff1fb949e58f5e9defde5b17b0e41fee71089d52346e3ebd5a478341054a56a *referencias/artigos/noyan2022_plantvillage-bias_arxiv2206.04374v1.pdf
1f4c30fa6b938c0b7a4d82bc274077dbece70e7cd553a69f591eba7482b51736 *referencias/artigos/sandler2018_mobilenetv2_arxiv1801.04381v4.pdf
eaa0a39291b149ad8653a254087b66edc3d9570b6a695a2619215595553b0df9 *referencias/artigos/selvaraju2017_gradcam_arxiv1610.02391v4.pdf
b4b2f056594b092b19d91dc3469ef35006cae3979f21a201455555f2d78ab905 *referencias/artigos/shorten2019_augmentation-survey_jbigdata.pdf
af6b1bd620f81bfaea81edf8227484588e1fcc2427d6b5020fa17454d7566c70 *referencias/artigos/tan2019_efficientnet_arxiv1905.11946v5.pdf
f8b04d6930698325115e5154c74071aa76a74b73f035d065552108625d2576f7 *referencias/artigos/yosinski2014_transferability_arxiv1411.1792v1.pdf
53814d9b5350cb182387a9afd848ca981e206b8dabeff85c8d7a15f698e4437f *referencias/datasets_documentacao/cadi-ai/hf_api_dataset.json
009f01b84c7f0d1c5039faabed4a0686ef6d69f02dfb7a794cfbdfc43c1e900a *referencias/datasets_documentacao/cadi-ai/hf_api_model.json
b0f273c8bf1d785a2788954dfdf27a27590e92c69194a185667d1dc8adf19baa *referencias/datasets_documentacao/cadi-ai/hf_dataset_card_README.md
4da32f52db9c992c9e0a28fa477be56fddd5d922f292bec15d0b56ae5e7a2c6f *referencias/datasets_documentacao/cadi-ai/hf_model_card_README.md
d63c448f055f9d4e046daee995e733991d4005928ab6e7bbab7c0351f807047b *referencias/datasets_documentacao/ccmt/mendeley_bwh3zbpkpv_dataset.json
7a9b2d69ea39d73be796d13be2d0b8a077aad87a1fc3d78edb5bdf2f581044f0 *referencias/datasets_documentacao/ccmt/mendeley_bwh3zbpkpv_folders_v1.json
e12d4386e6352d7dcad2d66bfd9236d91cdce3d69174f0517b9ef8347bebbdc2 *referencias/datasets_documentacao/complementares/mendeley_3xd9n7jpc8_dataset.json
4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945 *referencias/datasets_documentacao/complementares/mendeley_3xd9n7jpc8_folders_v1.json
df9d362dcb815d30b6d3bd9ed37c371ae596771f392e8c18a5b30ecceb06ec39 *referencias/datasets_documentacao/complementares/mendeley_xx94td2tyt_dataset.json
4c728b3d417f49139f1a8e8f5dc3d13eee8e6b827659e0f948f605725a4d7198 *referencias/datasets_documentacao/complementares/mendeley_xx94td2tyt_folders_v1.json
efef53da0b77ef71cc854218405004005c18e84b70926b74ea465f2799cc4177 *referencias/datasets_documentacao/ibge/sidra_1613_castanha_caju_BR_CE_2023-2025.json
e4249e3831ab75f415da6ccdf3f09b1289b15d5800ad0187767dd7e02a4583ce *referencias/datasets_documentacao/ibge/sidra_1613_metadados.json
e9d7a2776a1d54c6b1c3e23cbe32d75047a1d1f90b2ce81f8a75da0c0e263c60 *referencias/materiais_professor/Projeto 3 - Aprendizado Profundo (CNNs).pdf
5ca906f507c960e226c3a07875da8451a385d7d7f73452406b1a1c58e0453e60 *referencias/materiais_professor/3.1-Redes Neurais Artificiais (RNA).pdf
dea8c03024601997f5a51b1f5a77e0b18c39840bd20dccbe3e0a2450c5238b75 *referencias/materiais_professor/3.2-Perceptron e MLP.ipynb
8ec38f46a16cd77e546ccb603e581ccf5cdcb58fdc85541751d6aec7020c3e2c *referencias/materiais_professor/3.3-Redes Neurais Convolucionais (CNNs).pdf
d441a6474e648fc9b44f006148fb8432943f2d6d0426520c78f882cf4760f95d *referencias/materiais_professor/3.4-Redes Convolucionais.ipynb
```

## Apêndice B — Como reconstruir `referencias/`

1. **Repositórios** (estudo apenas; não executar código):
   ```bash
   git clone --no-checkout https://github.com/karaagro/cadi-ai.git referencias/projetos/cadi-ai
   git -C referencias/projetos/cadi-ai checkout --detach 10e586b091604df2e93d72074e2ee023659a91ee
   git clone --no-checkout https://github.com/AlAsiri-Ali/cashew-leaf-disease-classification.git referencias/projetos/cashew-leaf-disease-classification
   git -C referencias/projetos/cashew-leaf-disease-classification checkout --detach f7c4b66be7c2f4a1ce9ca6b3b3bb8525a7325e5c
   ```
2. **Artigos:** baixar das URLs/DOIs da §3; para o arXiv, usar `https://export.arxiv.org/pdf/<id><versão>` com intervalo de pelo menos 3 s entre requisições. Para artigos do PMC, o JATS XML está disponível em `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=<número>`.
3. **Metadados de datasets:** `https://data.mendeley.com/public-api/datasets/<id>` e `.../<id>/folders/1`; Hugging Face: `https://huggingface.co/api/datasets/KaraAgro-AI/CADI-AI` e `https://huggingface.co/api/models/KaraAgroAI/CADI-AI`; IBGE: consulta da R31.
4. Conferir hashes (Apêndice A), commits (item 1) e a impressão digital da listagem do CCMT (R01).
