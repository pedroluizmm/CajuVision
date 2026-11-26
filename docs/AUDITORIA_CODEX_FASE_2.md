<!-- Procedência: texto integral da mensagem final da sessão do Codex "Auditar CajuVision antes da Fase 3" (id 01a20fab-ae78-7372-b958-72676b75b157, 24/11/2026), extraído do registro local da sessão em 25/11/2026 porque o relatório não havia sido gravado em docs/. Conteúdo não editado; as marcas :codex-file-citation e os caminhos absolutos são do original. SHA-256 do texto original (UTF-8): b2d8d2eba9fee40edccc62e0be8a14a5734b44c0c39f7df44a23c31ae8f615fc -->

# Auditoria técnica e acadêmica independente do CajuVision

**Parecer em 24/11/2026: o projeto está alinhado à disciplina e tem condições de iniciar a preparação da Fase 3. Recomendo suspender o treinamento definitivo até revisar e reaprovar a divisão experimental.** Encontrei imagens com forte correspondência da mesma cena em treino e teste, em treino e validação e em validação e teste. Os hashes, as contagens e os 46 testes automatizados estão corretos. O problema está na capacidade do agrupamento de reconhecer certas recapturas.

## 1. Executive Summary

| Questão | Resultado da auditoria |
|---|---|
| O trabalho segue o enunciado? | Sim, quanto à escolha do problema, à fonte das imagens e às duas seções já desenvolvidas. O treinamento, a avaliação em teste e a apresentação são entregas futuras. |
| Os números da engenharia de dados conferem? | Sim. Decodifiquei os 6.549 arquivos raw e conferi tamanho, dimensão, formato, SHA-256 de arquivo e de pixels. Houve zero divergências. O manifesto contém 6.540 imagens incluídas, uma excluída e oito isoladas. |
| A divisão é reproduzível? | Sim. Reconstruí os 5.666 grupos a partir das ligações armazenadas e reproduzi as 6.540 atribuições de conjunto. Nenhum grupo registrado ou hash exato atravessa conjuntos. |
| A divisão protege contra recapturas? | **De forma insuficiente.** Uma busca independente encontrou pares separados com nervuras, lesões, contorno e fundo correspondentes. A seção 9 identifica cinco exemplos e suas linhas no manifesto. |
| Os diagnósticos de atalhos conferem? | Sim. Reproduzi os nove F1-macro, extraindo novamente os atributos das 4.564 imagens de treino e 993 de validação. Eles medem informação disponível nas cores e nos metadados. O uso dessa informação por uma futura CNN continua em aberto. |
| É necessário refazer a fundação? | Não. Recomendo preservar os arquivos raw, o registro de aquisição, a normalização dos rótulos, os módulos e o histórico do manifesto. A intervenção deve se concentrar nas ligações entre imagens, na proteção das evidências e no protocolo de seleção dos modelos. |

A auditoria foi feita em leitura, com verificações em memória e em diretório temporário. Não houve alteração de arquivos do projeto, instalação, execução de código dos projetos externos, treinamento de CNN ou avaliação preditiva sobre o teste do CajuVision.

## 2. Inventário real do projeto

| Área | O que existe |
|---|---|
| Fundação | `AGENTS.md`, `CLAUDE.md`, `README.md`, `config.yaml`, `requirements.txt`, `requirements-dev.txt`, `.gitignore`, `.gitattributes`, `pytest.ini`, `.git` e `.venv`. |
| Entrega acadêmica | Plano original com 12 páginas. Notebook com **61 células**, sendo 31 Markdown e 30 de código. As 30 células de código têm contadores de execução de 1 a 30, oito saídas PNG e nenhuma saída de erro armazenada. Há duas seções desenvolvidas. |
| Código autoral | `src/__init__.py`, `src/dataset.py`, `src/audit.py` e três arquivos de testes. `src/evaluation.py`, `src/inference.py`, `modelos/` e o pipeline `tf.data` da CNN ainda não existem. Isso é compatível com a fase. |
| Dados e resultados | `dados/manifest.csv`, 6.549 imagens raw, dez arquivos no cache de verificação do split aumentado, dez CSVs em `resultados/auditoria/`, sete folhas de contato e oito PNGs em `resultados/graficos/`. |
| Documentação | Os três documentos exigidos existem. O README registra a Fase 2 como executada e aguardando revisão, e as fases 3–5 como não iniciadas. |
| Biblioteca de pesquisa | 29 materiais na pasta do professor, incluindo os cinco solicitados e legíveis. Dois projetos externos, 16 PDFs científicos/técnicos, três artigos em JATS XML, metadados arXiv, documentação CCMT, cards CADI, dados do IBGE e metadados de datasets complementares. Os **44 hashes** do Apêndice A de `REFERENCES.md` conferiram. |
| Git | Branch `main`, sem commits, índice vazio, **46 arquivos candidatos ao versionamento**. Os materiais de terceiros em `referencias/`, os brutos, o cache e o ambiente virtual estão ignorados. Os arquivos que a documentação chama de “versionados” ainda são candidatos. |

A numeração de células deste relatório começa em **1** e inclui Markdown. [README](C:/trabCDados/projeto-cnn/README.md) · [Notebook](C:/trabCDados/projeto-cnn/CajuVision.ipynb) · [Catálogo de referências](C:/trabCDados/projeto-cnn/docs/REFERENCES.md)

## 3. Requisitos extraídos diretamente do professor

Li as duas páginas do **enunciado original**. A página 1 exige escolher imagens disponíveis na internet, definir um problema, treinar total ou parcialmente uma CNN e avaliar o modelo em conjunto de teste. **Dog vs Cat está expressamente proibido.** Kaggle é uma sugestão de onde procurar imagens. O CCMT no Mendeley atende ao requisito de origem.

A equipe pode ter até cinco integrantes. Todos apresentam em aula, durante **10 a 15 minutos**, usando o notebook Python. O mesmo notebook deve ser enviado ao AVA até o fim da aula. A data específica fica no AVA.

As páginas 1–2 exigem três partes. A primeira apresenta dataset, problema e relevância. A segunda explica o processamento efetivamente utilizado. A terceira detalha arquitetura, hiperparâmetros, treinamento e interpretação de gráficos e métricas. Transfer learning e YOLO são opcionais. A lista de métricas dá exemplos para problemas diferentes. Para classificação multiclasse, acurácia, métricas por classe, F1-macro e matriz de confusão atendem bem ao objetivo.

O plano do grupo, p. 3, já interpretava corretamente quase todos esses pontos. A divergência documental atual está em R34 e L-08, que ainda declaram indisponíveis os originais. :codex-file-citation{path="C:/trabCDados/projeto-cnn/referencias/materiais_professor/Projeto 3 - Aprendizado Profundo (CNNs).pdf" purpose="source"} :codex-file-citation{path="C:/trabCDados/projeto-cnn/CajuVision_Plano_de_Projeto.pdf" purpose="source"}

## 4. Matriz de conformidade acadêmica

| Requisito ou conceito | Evidência no professor | Implementação atual | Status | Recomendação |
|---|---|---|---|---|
| **Obrigatório** — imagens da internet, problema específico e restrição ao Dog vs Cat | Enunciado, p. 1 | CCMT público, cinco condições do cajueiro, classificação multiclasse | Conforme | Manter a fonte e o escopo. |
| **Obrigatório** — apresentar dataset, objetivo e relevância | Enunciado, p. 1 | Células 2–6, contexto cearense, objetivo e restrições de domínio | Conforme | Preservar a distinção entre motivação regional e local da coleta. |
| **Obrigatório** — descrever o processamento usado | Enunciado, p. 2 | Células 10–55 explicam aquisição, auditoria e split. A célula 60 identifica o processamento da CNN como proposta | Parcialmente conforme | Acrescentar o processamento que efetivamente entrar no M1, com forma, faixa de valores e exemplo. |
| **Obrigatório** — treinar total ou parcialmente uma CNN e detalhar arquitetura, perda, otimizador e épocas | Enunciado, pp. 1–2 | Planejado. O teste sintético do ambiente verifica apenas a execução de uma rede | Ainda não implementado, mas previsto | Implementar M1 à vista do professor após aprovar a divisão. |
| **Obrigatório** — avaliar em teste, exibir e interpretar resultados | Enunciado, pp. 1–2 | Há teste reservado e métricas planejadas. Os gráficos atuais são de dados e de diagnósticos auxiliares | Ainda não implementado, mas previsto | Acrescentar curvas, matriz, suporte por classe e interpretação de erros reais. |
| **Obrigatório** — três seções, texto, código claro e gráficos rotulados | Enunciado, pp. 1–2 | Duas seções executadas e legíveis. A terceira aparece apenas no roteiro | Parcialmente conforme | Completar a seção 3 e encurtar o percurso oral da seção 2. |
| **Obrigatório** — até cinco pessoas, participação de todos, apresentação de 10–15 min, envio do mesmo notebook ao AVA | Enunciado, p. 1 | Há identificação do grupo. O diretório não comprova composição final, participação, duração, data ou envio | Não verificável | Conferir no AVA e ensaiar com os integrantes. |
| **Sugestão** — procurar dados no Kaggle | Enunciado, p. 1 | Mendeley Data com DOI, versão e hashes | Não aplicável | A fonte atual já é adequada. |
| **Exemplos didáticos** — convolução, pooling, ReLU, classificação, regularização e callbacks | Aulas 3.1–3.4 | Plano de M1/M2 coerente. Ainda sem implementação no notebook | Ainda não implementado, mas previsto | Usar a aula 3.4 para os blocos convolucionais e a 3.2 para a saída multiclasse. |
| **Decisão autoral** — impedir que recapturas identificáveis atravessem conjuntos | Não exigida no enunciado. D-005, D-023 e D-030 do grupo | Os grupos registrados ficam íntegros, mas há recapturas candidatas fortes fora deles | **Não conforme** | Revisar as evidências da seção 9 antes do treinamento. |
| **Diferenciais** — M3, Grad-CAM e comparação de arquiteturas | Transfer learning opcional no enunciado, p. 2. Grad-CAM e três modelos são escolhas do grupo | Planejados | Ainda não implementado, mas previsto | Condicionar ao prazo disponível depois de M1 e M2. |

## 5. Comparação com os notebooks das aulas

| Aspecto | O que o professor efetivamente fez | Aplicação ao CajuVision |
|---|---|---|
| Fundamentos | A aula 3.1 passa de perceptron e XOR a MLP, retropropagação, ReLU e saídas de classificação, pp. 6–21. A 3.3 ensina kernel, padding, stride, filtros, pooling e composição de blocos, pp. 5–23 | Explicar no M1 como muda a dimensão espacial e o que representa cada uma das cinco saídas. |
| Organização e carregamento | Na aula 3.4, células 3–13, TensorFlow, PIL, NumPy e Matplotlib carregam e exibem imagens. `image_dataset_from_directory` produz lotes de 32, resize para 180×180 e classes inferidas pelas pastas | Um `tf.data.Dataset` construído pelos caminhos e índices **do manifesto** é a adaptação correta. Uma nova divisão automática por diretório perderia o agrupamento. Mostrar um lote e os nomes das classes. |
| Divisão e normalização | Aula 3.4, célula 11, separa 3.202/800 imagens do diretório de desenvolvimento e usa outro diretório de teste. A célula 15 aplica `Rescaling(1/255)`. Na 3.2, o scaler tabular aprende no treino e o Fashion-MNIST é dividido por 255 | Preservar a divisão aprovada e aplicar a normalização uma única vez. O resize de uma figura de EDA ainda não constitui o pipeline da CNN. |
| Arquitetura e perda | Aula 3.4, células 15–20, usa `Conv2D` com 16/32/64 filtros, kernel 3, `same`, ReLU, max pooling, `Flatten`, densas 128/64, saída sigmoide e perda binária. Aula 3.2, células 37 e 46, demonstra `Dense(10, softmax)` e entropia cruzada esparsa | Para cinco classes exclusivas, usar cinco saídas softmax, rótulos inteiros e `SparseCategoricalCrossentropy`. O exemplo multiclasse já faz parte da disciplina. |
| Regularização | Aula 3.4, células 22–29, mostra flip horizontal, rotação, zoom, dropout 0,2, Adam 0,001, até 50 épocas, `EarlyStopping` com paciência 7 e `ModelCheckpoint` por `val_loss` | M2 é uma extensão diretamente ensinada. Manter a mesma cabeça de M1 ao comparar. Transformações precisam preservar a informação visual do caju. |
| Curvas e interpretação | Na 3.4, o primeiro modelo termina com acurácia de treino 0,9867 e de validação 0,7475. As curvas mostram sobreajuste. O segundo para na época 33. Na 3.2 também há curvas, `evaluate`, salvamento e callbacks | Mostrar curvas de treino/validação e discutir quando começam a divergir. Esses números da aula não são metas para caju. |
| Teste e matriz | Aula 3.4, células 31–41, recarrega o checkpoint e avalia 1.001 imagens. A matriz salva é `[[395,105],[99,402]]`. Há relatório por classe. Na célula 38 há um softmax redundante sobre a saída sigmoide de uma coluna, sem uso na decisão final | Recarregar o checkpoint selecionado na validação e aplicar `argmax` às cinco saídas. Manter explícitas a ordem dos rótulos e a orientação da matriz. |

A aula 3.2 também executa perceptron no Iris, regressão com MLP no California Housing e classificação no Fashion-MNIST. Há saídas armazenadas de acurácia 0,93 no Iris, \(R^2\) de aproximadamente 0,774 na regressão com `MLPRegressor` e acurácia 0,8681 no Fashion-MNIST. Os exemplos distinguem tarefas, perdas e métricas. O CajuVision aproveita melhor essa aula ao explicar a escolha multiclasse do que ao acrescentar outro modelo tabular. [Notebook da aula 3.2](<C:/trabCDados/projeto-cnn/referencias/materiais_professor/3.2-Perceptron e MLP.ipynb>) · [Notebook da aula 3.4](<C:/trabCDados/projeto-cnn/referencias/materiais_professor/3.4-Redes Convolucionais.ipynb>) · :codex-file-citation{path="C:/trabCDados/projeto-cnn/referencias/materiais_professor/3.1-Redes Neurais Artificiais (RNA).pdf" purpose="source"} :codex-file-citation{path="C:/trabCDados/projeto-cnn/referencias/materiais_professor/3.3-Redes Neurais Convolucionais (CNNs).pdf" purpose="source"}

## 6. Comparação com os projetos externos

**CADI AI.** O clone está no commit `10e586b`. É um detector YOLOv5x de três categorias amplas em imagens de drone, com caixas delimitadoras. O artigo de Akogo, p. 2, descreve 3.788/710/238 imagens. A soma, 4.736, coincide com o README da coleta. O card local de dados, de outra revisão, informa 7.944/1.502/639, total 10.085. O artigo relata augmentation para classes minoritárias. Os materiais consultados não permitem reconstruir a correspondência das duas listagens ou certificar isolamento por fazenda. O card do modelo descreve YOLOv5x e exemplifica um peso com nome `yolov12x.pt`, outra razão para não tratá-lo como receita reproduzível.

O CADI documenta melhor a anotação com especialistas, as condições de campo e o uso pretendido. O CajuVision oferece melhor rastreabilidade local por imagem e por conjunto. O `app.py` do CADI faz inferência a partir de caminho local, gera caixas e salva uma imagem. Flask, Flutter, instaladores e mAP de detecção não acrescentam evidência à classificação pedida pelo professor. [README do CADI](C:/trabCDados/projeto-cnn/referencias/projetos/cadi-ai/README.md) · [Card local do modelo](C:/trabCDados/projeto-cnn/referencias/datasets_documentacao/cadi-ai/hf_model_card_README.md) · :codex-file-citation{path="C:/trabCDados/projeto-cnn/referencias/artigos/akogo2023_localized-data-work_arxiv2307.01767v1.pdf" purpose="source"}

**Cashew Leaf Disease Classification.** O clone está no commit `f7c4b66`. Usa o raw de caju, divisão estratificada aleatória por arquivo, PyTorch/timm, entradas 224×224, quatro backbones ImageNet, AdamW, agendamento cosseno, normalização ImageNet e transformações de treino. Oferece curvas, matriz normalizada, métricas por classe e comparação de experimentos. Esses são bons exemplos de comunicação de resultados.

Há três limitações concretas para a comparação:

- **Seleção pelo teste.** As células 26 e 29 avaliam várias configurações e escolhem qual destacar preferindo F1 e acurácia **de teste**. Somada à divisão sem grupos da célula 18, essa decisão impede usar os 98,58% publicados como referência quantitativa para o CajuVision. Não determinei quais pares caíram separados na execução externa.
- **Pesos por classe.** No script distribuído, `weights_by_name.get(c, 1.0)` usa os nomes de `ImageFolder`. O JSON traz `gummosis`, `leaf_miner` e `red_rust`, enquanto as pastas raw são `gumosis`, `leaf miner` e `red rust`. Com esses arquivos e nomes, três classes recebem o padrão 1,0. O notebook calcula pesos a partir de `train_df`; a falha do caminho do script não permite concluir quais pesos produziram a tabela publicada.
- **Diferença entre implementações.** O notebook tem parada com paciência cinco. O `src/train.py` salva o melhor F1 de validação, mas percorre todas as épocas. O README descreve a parada como característica geral. Para o CajuVision, convém registrar por modelo o checkpoint e o procedimento que realmente produziram a métrica.

[Notebook externo, células 18, 21, 23, 26 e 29](C:/trabCDados/projeto-cnn/referencias/projetos/cashew-leaf-disease-classification/cashew_leaf_disease_classification.ipynb) · [Script de treino](C:/trabCDados/projeto-cnn/referencias/projetos/cashew-leaf-disease-classification/src/train.py:68) · [Pesos distribuídos](C:/trabCDados/projeto-cnn/referencias/projetos/cashew-leaf-disease-classification/results/class_weights.json)

## 7. Comparação com as pesquisas científicas

| Fonte e localização | O que sustenta | Limite ou correção |
|---|---|---|
| **Mensah et al., CCMT**, seção *Experimental Design, Materials and Methods*, tabelas 2–3 | Coleta em Gana, anotação especializada, diferentes fundos e orientações, recorte e redução pelos autores | `raw` significa anterior ao aumento oficial. A publicação dá 1.701 antracnoses e 1.358 minadores, enquanto os arquivos contêm 1.729 e 1.378. Usar a listagem verificada. Não há ID de planta que valide o agrupamento. [Artigo](https://doi.org/10.1016/j.dib.2023.109306) |
| **Mohanty et al.**, *Methods*, *Results* e *Discussion* | O trabalho mantém juntas as vistas da mesma folha quando dispõe do mapeamento. Reporta 99,35% no domínio original e 31,40%/31,69% em duas coleções externas | Sustenta duas decisões do CajuVision, agrupar vistas relacionadas e limitar as conclusões ao domínio estudado. Não estima o desempenho no Ceará. [Artigo](https://doi.org/10.3389/fpls.2016.01419) |
| **Noyan**, pp. 4–6, e **Geirhos et al.**, §3 | Noyan extrai oito pixels específicos do PlantVillage e obtém 49,0% de acurácia em 38 classes. Geirhos caracteriza o problema de regras que funcionam no domínio observado e falham quando muda a distribuição | A faixa periférica do CajuVision inclui mais pixels, pode conter tecido e usa outra métrica. É um experimento inspirado na pergunta de Noyan. [Noyan](https://arxiv.org/abs/2206.04374) · [Geirhos](https://doi.org/10.1038/s42256-020-00257-z) |
| **Kapoor e Narayanan**, *Results*, Fig. 1 e categoria L1.4 | Duplicatas e dependência entre conjuntos ameaçam avaliações. Os autores sintetizam **22 estudos**, de 17 áreas, que identificaram problemas afetando 294 artigos | Tornar essa cadeia de evidência explícita na célula 5. Não usar a revisão como estimativa da frequência de vazamento no CCMT. [Artigo](https://doi.org/10.1016/j.patter.2023.100804) |
| **Martins et al., Monitora Caju**, pp. 1 e 7 | O usuário registra inspeções de campo e compara o que observa com figuras de referência. Há relevância para o contexto cearense, inclusive oídio | O manual não valida uma CNN nem disponibiliza uma base brasileira pronta para teste. A possibilidade de parceria é hipótese. :codex-file-citation{path="C:/trabCDados/projeto-cnn/referencias/artigos/martins2026_monitora-caju_embrapa-comt298.pdf" purpose="source"} |
| **Cashew Protect**, ICAR-DCR | O site institucional declara uso de visão computacional. Distingue o escopo-alvo da cobertura anunciada de nove pragas, duas doenças e uma deficiência | A página consultada não oferece protocolo, teste independente ou métricas suficientes para validar desempenho. Usar como contexto de aplicação. [ICAR-DCR](https://cashewresearch.in/cashewprotect/) |
| **Jayaprakash et al.**, pp. 9 e 12–15, e **Dey et al.**, *Materials and Methods* | O primeiro estuda saudável/antracnose, augmentation, GAN e transferência. O segundo descreve coleta por smartphone em Meghalaya e inclui oídio | No primeiro, a divisão 80/20 dos conjuntos descritos não demonstra isolamento de todos os derivados por imagem-fonte. No segundo, a existência da classe em outro estudo não altera as cinco classes do CCMT. Ganhos publicados não são metas para M3. [Jayaprakash](https://arxiv.org/abs/2304.08766) · [Dey](https://arccjournals.com/journal/indian-journal-of-agricultural-research/A-6479) |
| **Sandler**, §3; **Tan e Le**, §3; **Yosinski et al.**, experimentos de transferência; **Shorten e Khoshgoftaar**, pp. 7–10 | Fundamentam as arquiteturas candidatas, a investigação de transferência e a necessidade de transformações que preservem o rótulo | Não determinam a backbone vencedora, o LR ótimo, a resolução ótima nem a segurança de alterar matiz neste dataset. São decisões experimentais. [MobileNetV2](https://arxiv.org/abs/1801.04381) · [EfficientNet](https://arxiv.org/abs/1905.11946) · [Transferibilidade](https://arxiv.org/abs/1411.1792) · [Augmentation](https://doi.org/10.1186/s40537-019-0197-0) |
| **Selvaraju et al.**, pp. 4–5; **Adebayo et al.**, §§3–4; **Guo et al.**, §§3–4 | Grad-CAM localiza regiões que contribuem para uma saída. Testes de randomização ajudam a avaliar explicações. A confiança das redes pode estar mal calibrada | As regras R-03 e R-04 são adequadas. Um mapa sobre uma lesão não demonstra reconhecimento causal. Um escore de 0,95 não estabelece 95% de probabilidade de acerto em campo. [Grad-CAM](https://arxiv.org/abs/1610.02391) · [Sanity checks](https://arxiv.org/abs/1810.03292) · [Calibração](https://arxiv.org/abs/1706.04599) |

Gebru e Mitchell sustentam a documentação do dataset e dos modelos. Os JSONs por modelo continuam previstos. Os registros R13/R14 de Barbedo têm alcance limitado no acervo local, respectivamente resumo e metadados. Não os usei para validar procedimentos específicos. Os dados SIDRA preservados reproduzem, para 2024, **60,2% da quantidade** e **63,8% do valor** nacionais para o Ceará. A errata E-01 procede. [Datasheets](https://arxiv.org/abs/1803.09010) · [Model Cards](https://arxiv.org/abs/1810.03993) · [Dados locais do IBGE](C:/trabCDados/projeto-cnn/referencias/datasets_documentacao/ibge/sidra_1613_castanha_caju_BR_CE_2023-2025.json)

## 8. Auditoria do código

**Aquisição.** `dataset.py` reconstrói as pastas, verifica ID, versão, licença e digest canônico, normaliza rótulos por mapeamento explícito, rejeita caminhos inesperados e verifica tamanho e SHA-256 antes de promover o `.part` ao destino. O reaproveitamento de arquivos íntegros é apropriado para 6.549 downloads. Há três pontos a corrigir na próxima intervenção autorizada:

1. O comando indicado no README usa `resultados/auditoria/aquisicao.csv` como destino padrão. Uma nova execução pode **substituir a evidência do download original** por um relatório de reutilização. A CLI também grava o relatório e termina normalmente quando há linhas `falha`. Preservar o histórico e devolver código de saída de falha quando a aquisição ficar incompleta. [Destino da CLI](C:/trabCDados/projeto-cnn/src/dataset.py:502) · [Gravação do registro](C:/trabCDados/projeto-cnn/src/dataset.py:522)
2. `Retry-After` é limitado por `espera_maxima_s`, 120 s por padrão. A documentação promete respeitar o cabeçalho sem registrar essa exceção. Com espera solicitada maior, o programa pode tentar novamente cedo demais. Um segundo arquivo divergente também pode substituir o `.divergente` anterior. [Retentativas e preservação](C:/trabCDados/projeto-cnn/src/dataset.py:320)
3. A leitura de bytes ocorre antes do `try` de `inspecionar_imagem`. Um JPEG inválido gera uma linha de erro, mas um arquivo desaparecido ou sem permissão pode interromper o lote. É uma diferença entre corrupção e falha de acesso que merece mensagem explícita. [Inspeção](C:/trabCDados/projeto-cnn/src/audit.py:362)

**Duplicatas e split.** O hash de pixels incorpora modo, dimensões e bytes decodificados. O pHash usa DCT e oito simetrias D4. A correlação opera sobre detalhes em tons de cinza após alinhamento discreto. A separação com `StratifiedGroupKFold` é determinística com o ambiente e ordem usados. O ponto fraco observado vem **antes** da divisão, na formação de suas unidades.

Dois testes independentes em memória revelaram lacunas de defesa. Com três registros de pixels idênticos, dois arquivos byte a byte iguais com rótulos conflitantes foram excluídos, mas uma recodificação desses pixels permaneceu incluída. A função filtra os ativos entre as passagens por hash. Em outra entrada, `verificar_split` aceitou três linhas com chaves de grupo e hashes nulas, retornando `[]`. Não encontrei esses defeitos nas chaves do manifesto atual. Recomendo agrupar equivalências antes da decisão de rótulo e exigir chaves válidas nas incluídas. [Política de duplicatas](C:/trabCDados/projeto-cnn/src/audit.py:459) · [Verificação do split](C:/trabCDados/projeto-cnn/src/dataset.py:469)

## 9. Auditoria do dataset e do agrupamento

| Classe | Raw | Incluídas | Treino | Validação | Teste |
|---|---:|---:|---:|---:|---:|
| Antracnose | 1.729 | 1.725 | 1.216 | 259 | 250 |
| Gomose | 392 | 392 | 271 | 63 | 58 |
| Saudável | 1.368 | 1.365 | 957 | 206 | 202 |
| Minador das folhas | 1.378 | 1.377 | 963 | 207 | 207 |
| Ferrugem-vermelha | 1.682 | 1.681 | 1.157 | 258 | 266 |
| **Total** | **6.549** | **6.540** | **4.564** | **993** | **983** |

Os 6.549 caminhos e IDs são únicos. Não houve arquivos raw ausentes ou excedentes. Todos decodificaram como JPEG RGB. Conferiram o tamanho, as dimensões e os dois hashes. Há **6.510 imagens de 400×400** e 39 com outras dimensões, sendo 38 de minador. A única exclusão exata é `red rust1681`, representada por `red rust1345`. Oito imagens estão isoladas em três grupos de rótulos conflitantes. A exclusão é lógica. :codex-file-citation{path="C:/trabCDados/projeto-cnn/dados/manifest.csv" purpose="source"} :codex-file-citation{path="C:/trabCDados/projeto-cnn/resultados/auditoria/integridade.csv" purpose="source"}

**O que os grupos capturam.** São 901 ligações únicas, 5.666 grupos totais e 657 grupos com pelo menos dois membros. As 873 ligações sequenciais para Δ=1, 23 para Δ=2, 21 por correlação e quatro por conflito incluem sobreposições. O CSV conserva apenas o primeiro motivo de cada par. Por isso, apenas uma linha aparece nele com o tipo `mesma_fotografia`. A reconstrução dos componentes a partir das ligações resultou em **zero divergências** com o manifesto. :codex-file-citation{path="C:/trabCDados/projeto-cnn/resultados/auditoria/ligacoes_agrupamento.csv" purpose="source"}

**O que os grupos perderam.** Fiz uma busca independente limitada a imagens incluídas, consecutivas na mesma pasta, em grupos diferentes e com distância pHash-D4 até 24. A seleção dos candidatos não usou a partição. Em 4.472 pares, comparei detalhes em miniaturas de 48×48, com alinhamento D4 e deslocamentos de até três pixels. Examinei visualmente os 18 pares mais próximos. A tabela traz cinco casos em que o padrão de lesão, as nervuras ou a composição da cena correspondem fortemente. O escore é a similaridade normalizada dessa verificação auxiliar.

| Par de arquivos | Conjuntos no manifesto | pHash | Similaridade | Evidência local |
|---|---|---:|---:|---|
| `leaf miner1256 / 1257` | Treino / validação | 16 | 0,972 | A mesma configuração de lesão e nervuras aparece com pequeno deslocamento. [Manifesto, linhas 3774–3775](C:/trabCDados/projeto-cnn/dados/manifest.csv:3774) · [Imagem A](<C:/trabCDados/projeto-cnn/dados/brutos/leaf miner/leaf miner1256_.jpg>) · [Imagem B](<C:/trabCDados/projeto-cnn/dados/brutos/leaf miner/leaf miner1257_.jpg>) |
| `healthy1233 / 1234` | **Treino / teste** | 16 | 0,706 | Coincidem nervuras, borda da folha, ramos e fundo. [Manifesto, linhas 2381–2382](C:/trabCDados/projeto-cnn/dados/manifest.csv:2381) · [Imagem A](C:/trabCDados/projeto-cnn/dados/brutos/healthy/healthy1233_.jpg) · [Imagem B](C:/trabCDados/projeto-cnn/dados/brutos/healthy/healthy1234_.jpg) |
| `red rust1591 / 1592` | Validação / teste | 18 | 0,844 | Coincidem o contorno e o padrão de manchas. [Manifesto, linhas 5524–5525](C:/trabCDados/projeto-cnn/dados/manifest.csv:5524) |
| `anthracnose1528 / 1529` | Treino / validação | 16 | 0,832 | Correspondência da região da folha, das nervuras e do fundo. [Manifesto, linhas 587–588](C:/trabCDados/projeto-cnn/dados/manifest.csv:587) |
| `red rust1543 / 1544` | Teste / validação | 16 | 0,745 | Padrão de manchas e cena correspondentes, com alteração de enquadramento. [Manifesto, linhas 5471–5472](C:/trabCDados/projeto-cnn/dados/manifest.csv:5471) |

Os cinco pares ultrapassam o limite sequencial de 14 e ficam fora da seleção global de candidatos à correlação, limitada a 10. **Reduzir o limite de 14 para 10, alternativa registrada em D-030, não resolve esses casos.** Ampliar indiscriminadamente o limite também associaria folhas diferentes. A correção proporcional é revisar candidatos com evidência complementar e registrar as decisões por par.

**Confronto com a inspeção anterior.** As sete folhas de contato mostram recapturas convincentes e folhas de estúdio parecidas cuja identidade continua ambígua. No CSV há **78 registros de calibração e 45 pares de conflito**, total 123. Entre os primeiros, 40 receberam `mesma_origem`, 12 `distintas` e 26 `incerto`. O par `anthracnose1693/1694`, linha 63 da inspeção, já estava registrado como `mesma_origem` e ficou em dois grupos, ambos de treino. Dos 26 incertos, 17 registros atravessam conjuntos. Esses 17 merecem revisão, mas não são 17 vazamentos comprovados. No sentido oposto, o próprio relatório registra `anthracnose769` ligado à sequência de `770` apesar de a inspeção indicar outra folha. Há, portanto, evidência de falsos negativos e de agrupamento excessivo. [Inspeção, linha 63](C:/trabCDados/projeto-cnn/resultados/auditoria/inspecao_visual.csv:63) · [Metodologia do agrupamento](C:/trabCDados/projeto-cnn/docs/METHODOLOGY.md:193)

A revisão desta auditoria é visual e computacional. **A revisão humana continua pendente.** Correspondência fotográfica é evidência suficiente para proteger o split. Identidade biológica de planta, propriedade ou sessão de coleta permanece desconhecida. A busca foi direcionada, portanto os cinco exemplos não permitem estimar a prevalência de recapturas no acervo.

## 10. Auditoria dos resultados armazenados

**Manifesto e aquisição.** O SHA-256 do manifesto é `8b182a8c6877ab160fefd4cf3b7c981c5973341de6c3991668f3423c7be07f43`, igual ao `config.yaml`. A listagem canônica dos 130.472 arquivos de metadados reproduziu o digest `bfc1ff6d18ffce62e8c090b62a6c317a730ca608c0494b4d55f51402a5d1a50c`. As 6.549 entradas raw conferiram contra a fonte. O log registra 6.548 downloads com uma tentativa e um com duas. O registro preservado não permite determinar a causa dessa segunda tentativa. :codex-file-citation{path="C:/trabCDados/projeto-cnn/resultados/auditoria/aquisicao.csv" purpose="source"}

**Vazamento no aumentado oficial.** A listagem contém 18.910 arquivos de treino, com 18.909 hashes únicos, e 6.901 arquivos de teste, com 6.901 hashes únicos. **1.665 arquivos do teste têm SHA-256 publicado também no treino. O percentual correto é 1.665 ÷ 6.901 = 24,13%.** Nos dez arquivos efetivamente disponíveis no cache, recalculei os hashes e comparei os bytes. Os **cinco pares** são idênticos. A verificação byte a byte cobre esses cinco pares. A contagem de 1.665 provém dos hashes publicados. Manter o veto ao split aumentado oficial. :codex-file-citation{path="C:/trabCDados/projeto-cnn/resultados/auditoria/vazamento_split_oficial.csv" purpose="source"}

**Atalhos.** Reextraí os atributos a partir dos JPEGs e reajustei somente os classificadores leves da auditoria, usando treino e validação. Os valores abaixo reproduzem o CSV.

| Atributos | Nº | F1-macro majoritário | F1-macro logística | F1-macro gradient boosting |
|---|---:|---:|---:|---:|
| Aquisição | 8 | 0,082748 | 0,274123 | 0,287778 |
| Periferia | 28 | 0,082748 | 0,560214 | 0,672812 |
| Centro | 8 | 0,082748 | 0,603469 | 0,692717 |

A célula 57 passa ao ajuste e à predição apenas as máscaras de treino e validação. `f1_score(..., average="macro", zero_division=0)` é adequado aqui, com as cinco classes presentes. O baseline prevê antracnose, a classe majoritária do treino. Seu valor também confere analiticamente a partir de 259 antracnoses entre 993 imagens de validação. [Cálculo das métricas](C:/trabCDados/projeto-cnn/src/audit.py:495) · :codex-file-citation{path="C:/trabCDados/projeto-cnn/resultados/auditoria/diagnostico_atalhos.csv" purpose="source"}

Não há caminho, nome de arquivo ou rótulo entre os preditores. Há **proxies plausíveis**. Tamanho JPEG depende do conteúdo. Dimensões e compressão distinguem um lote concentrado em minador. Quatro dos oito atributos de aquisição foram constantes nesse treino/validação. A célula 59 atribui o sinal “sobretudo” a tamanho e lote, mas o experimento conjunto não estima a contribuição individual de cada atributo.

A “periferia” são quatro pixels da borda de uma miniatura **64×64**. Folha, lesão, tronco, mão e fundo podem ocupar essa faixa. O centro tem oito atributos e a periferia 28, com geometrias diferentes. Os valores próximos não quantificam a importância relativa das duas regiões. A gomose em troncos e galhos e as demais classes frequentemente em folhas oferecem outra explicação para parte da previsibilidade. A conclusão sustentada é que **cor e condições de aquisição contêm informação de classe**. Os valores devem ser identificados como resultados do manifesto atual e recalculados se ele mudar.

## 11. Auditoria dos testes

Com a `.venv`, cache do pytest desativado, bytecode desativado e diretório temporário exclusivo, executei o equivalente a:

```powershell
.\.venv\Scripts\python -B -m pytest -v -p no:cacheprovider --basetemp <temporário-exclusivo>
.\.venv\Scripts\python -B -m pip check
```

Saídas reais: **`collected 46 items`**, **`46 passed, 17 warnings in 11.04s`** e **`No broken requirements found.`** Foram 16 testes de auditoria, 23 de dataset contando parametrizações e sete de ambiente. **Zero falhas e zero ignorados.** O teste de TensorFlow fez predição em dois tensores sintéticos aleatórios e não treinou a rede.

**Diferença 47/46.** O checkout atual e a coleta comprovam 46. O cache histórico disponível tinha apenas seis identificadores antigos de `test_environment.py`. Não há commits nem relatório local da execução de 47 que permita apontar qual teste mudou. Atribuir a diferença a um teste removido, renomeado ou externo seria especulação. Essa contagem é uma questão independente da divergência **47/45 pares visuais**.

**Aviso SciPy.** O scikit-learn 1.6.1 passa `iprint` ao L-BFGS-B. O SciPy 1.18.1 local não reconhece essa opção e emite `OptimizeWarning: Unknown solver options: iprint`. Reproduzi o aviso na regressão logística e os três F1 salvos. Os outros 16 avisos da suíte vieram de APIs obsoletas de Pyparsing chamadas por Matplotlib. Não há evidência de falha de convergência nessa execução. A reprodução local não comprova equivalência numérica de qualquer futura execução no Colab.

**Cobertura comportamental.** A suíte testa hashes, caminhos, JSON inválido, retentativas com HTTP simulado, invariância D4, componentes, split reprodutível, política de duplicatas e manifesto real. Os vários casos de caminho inseguro exercitam entradas distintas. As lacunas mais importantes são um par visual adjudicado que precise permanecer unido, conflitos simultâneos de bytes/pixels, chaves ausentes no manifesto e preservação do log em reexecuções. O teste de manifesto pode ser pulado se o arquivo desaparecer. Na entrega que exige manifesto congelado, sua ausência deveria falhar. [Testes de dataset](C:/trabCDados/projeto-cnn/tests/test_dataset.py:264) · [Testes de auditoria](C:/trabCDados/projeto-cnn/tests/test_audit.py:156) · [Teste do ambiente](C:/trabCDados/projeto-cnn/tests/test_environment.py:59)

## 12. Auditoria de licenciamento e governança

- **CCMT.** Os metadados v1 declaram CC BY 4.0. README e `THIRD_PARTY_NOTICES.md` registram autores, DOI, licença e alterações. Existe uma falha material nas figuras: o rodapé das folhas de contato tem 664 px de largura e termina cortado em **“Alte…”** no exemplar verificado. A lista nominal de PNGs incorporados também omite `conflitos_rotulo.png`. Corrigir a quebra de linha e incluir o link da licença e as transformações de alinhamento nos créditos que acompanharem a entrega. [Notices](C:/trabCDados/projeto-cnn/docs/THIRD_PARTY_NOTICES.md:16) · [Folha de contato](C:/trabCDados/projeto-cnn/resultados/auditoria/inspecao/calibracao_01.jpg) · [Licença CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Referências externas.** O README CADI declara AGPL para dados, modelo e aplicação. O card dos dados declara CC BY-SA 4.0 e o do modelo AGPL. O clone não traz `LICENSE` próprio. O clone AlAsiri-Ali tampouco traz licença de reutilização. A política de estudo apenas é apropriada. Os binários e os notebooks externos estão fora dos 46 candidatos ao Git.
- **Artigos.** Os JATS de Mensah, Mohanty e Kapoor registram CC BY. O comunicado Embrapa registra direitos reservados na p. 10. O catálogo distingue licenças abertas, CC BY-NC-SA e autorização não exclusiva de distribuição do arXiv. Preservar citações sem redistribuir indiscriminadamente os PDFs. A licença do artigo de Akogo e as declarações sobre o dataset CADI são objetos distintos.
- **Dependências.** Conferi os metadados instalados. TensorFlow/Keras declaram Apache 2.0, pandas e scikit-learn BSD, NumPy identifica BSD, Pillow MIT-CMU, PyYAML/pytest MIT e ipykernel BSD-3-Clause. Matplotlib tem licença própria baseada na PSF. O ambiente instalado permanece separado dos arquivos do projeto.
- **Pesos de M3.** O site oficial do ImageNet permite verificar diretamente os termos de acesso à **base de imagens**. Isso melhora R28, que registra apenas fonte secundária. A licença específica de redistribuição de cada arquivo de pesos Keras continua sem comprovação neste levantamento. Manter origem, versão e hash do peso utilizado. Um checkpoint completo de M3 pode incorporar a backbone, inclusive quando congelada. Rever os termos antes de distribuí-lo externamente. A licença autoral do CajuVision continua como decisão do grupo. [Termos oficiais do ImageNet](https://www.image-net.org/download) · [Keras Applications](https://keras.io/api/applications/)

## 13. Avaliação arquitetural e portabilidade

A separação entre `dataset.py`, `audit.py` e notebook é adequada. O primeiro módulo cuida da fonte e da partição. O segundo fornece operações de inspeção. O notebook torna visível como essas operações produzem tabelas e decisões. `AGENTS.md` centraliza as regras, `CLAUDE.md` as referencia e `pytest.ini` restringe a coleta a testes autorais.

**O notebook é legível isoladamente, mas ainda não é reexecutável isoladamente.** A célula 8 exige `config.yaml` na raiz e importa `src`. As células 15 e 34 leem `aquisicao.csv` e `inspecao_visual.csv`. Incluir apenas o código dos módulos, como cogitado na metodologia, deixaria esses insumos faltando. A célula 54 também pode regravar um manifesto ausente ou divergente se a regeneração coincidir com o hash. Para uma entrega acadêmica, é preferível tornar explícita a diferença entre verificar o artefato e reconstruí-lo.

Proponho que a entrega tenha um caminho curto de execução com configuração, código auxiliar e manifesto aprovado acessíveis ao professor, além dos registros indispensáveis ao roteiro escolhido. A reconstrução forense completa pode ficar como percurso opcional. Fazer um ensaio em Colab limpo, com exatamente o material que acompanhará o `.ipynb`. A FAQ oficial confirma Python 3.13 e TensorFlow 2.21 no runtime 2026.10. A compatibilidade declarada ainda não substitui esse ensaio. [Célula 8 e dependências do notebook](C:/trabCDados/projeto-cnn/CajuVision.ipynb) · [Política de entrega](C:/trabCDados/projeto-cnn/docs/METHODOLOGY.md:352) · [Runtime oficial do Colab](https://research.google.com/colaboratory/runtime-version-faq.html)

## 14. Identificação de overengineering

| Prioridade | Componentes |
|---|---|
| **P0 — entrega acadêmica** | Problema e fonte claros, divisão defensável, preprocessing explicado, uma CNN treinada, avaliação final em teste, curvas, métricas interpretadas, notebook executado e apresentação no tempo. A correção das recapturas é P0 para **este** dataset pela evidência encontrada. |
| **P1 — diferencial relevante** | M2 comparável, auditoria de vazamento já realizada, diagnóstico de atalhos, métricas por classe, documentação do domínio e M3 se houver orçamento. Grad-CAM em poucos acertos e erros bem escolhidos. |
| **P2 — evolução** | Múltiplas sementes, ablação de dropout versus augmentation, bootstrap por grupo, calibração formal, validação brasileira e comparação entre duas backbones pré-treinadas. |
| **P3 — excesso para esta entrega** | Tornar a busca quadrática de pares obrigatória em toda execução, apresentar detalhes de calibração de paleta em aula, acrescentar GAN, YOLO, aplicativo, API ou outra camada de abstração para construir redes pequenas. |

O excesso está sobretudo **no tempo de execução e no tempo de palco**. A auditoria encontrou um problema que um split simples por pasta esconderia. Seu histórico merece ser preservado. Para uma apresentação de 12 minutos, uma divisão plausível é dois minutos para problema e dados, três para processamento e proteção do split, cinco para CNN e resultados e dois para erros e limitações.

## 15. Pontos fortes

1. **A proveniência é verificável.** Cada imagem local pôde ser reconciliada com o arquivo publicado, o registro de aquisição e o manifesto.
2. **A divisão é auditável em nível de arquivo.** Foi possível localizar um risco científico, identificar exatamente quais grupos falharam e propor uma correção sem descartar a aquisição.
3. **As métricas auxiliares são reproduzíveis.** A extração independente de atributos recuperou inclusive os valores não arredondados do diagnóstico.
4. **O projeto trata corretamente limitações substantivas.** Gana, ausência de oídio, recortes prévios, rótulos da fonte e falta de IDs de planta restringem o alcance da conclusão.
5. **As escolhas pedagógicas centrais são boas.** Uma CNN própria e sua variante regularizada correspondem de perto ao percurso da aula 3.4.

## 16. Fragilidades identificadas e severidade

| ID | Severidade | Evidência e impacto | Recomendação e momento |
|---|---|---|---|
| **A01** | **CRÍTICO** | Pares com forte correspondência de cena atravessam os três tipos de fronteira entre conjuntos. Exemplos e linhas na seção 9. Podem favorecer seleção e avaliação por familiaridade visual. A magnitude do efeito é desconhecida. | Revisão humana dirigida, decisão documentada e nova aprovação do split **antes de treinar**. |
| **A02** | **ALTO** | Células 29, 31 e 38. A descrição de D-030 indica NCC ≥ 0,8, mas o código só calcula NCC global para pHash ≤ 10. A célula 38 incorpora conflitos visuais e deixa de fora positivos de calibração. Seu filtro `veredito != "distintas"` também aceitaria um futuro `incerto` como confirmado. | Especificar exatamente a geração de candidatos, usar vereditos explícitos e testar os pares aceitos. **Imediato**, junto com A01. |
| **A03** | **ALTO** | Células 22, 24, 26 e 60. A EDA rotulada antecedeu o split. Reproduzi a amostragem ilustrada de 30 imagens: 19 acabaram em treino, seis em validação, **quatro em teste** e uma sem split. As estatísticas de cor e geometria por classe também abrangeram futuros exemplos de teste. | Documentar a exposição exploratória. Fixar as escolhas de preprocessing e as análises de modelo com treino/validação. **Antes de decidir o protocolo.** Não houve predição no teste nessa EDA. |
| **A04** | **ALTO** | README e CLI de aquisição. A reprodução recomendada pode sobrescrever o log histórico, e a CLI pode terminar com sucesso após falhas por arquivo. | Proteger o registro original e sinalizar execução incompleta. **Antes da próxima aquisição ou reprodução integral.** |
| **A05** | **ALTO para a entrega** | Células 8, 15 e 34 dependem de arquivos externos ao notebook. A apresentação final deve funcionar com o material acessível ao professor. | Decidir agora o formato da entrega. Validar em ambiente limpo antes do AVA. A05 isoladamente não impede desenvolver M1. |
| **A06** | **MÉDIO** | `METHODOLOGY.md` §4.8 registra corretamente 45 pares de conflito, mas L-10 e célula 40 falam em 47. O CSV contém 45 pares distintos, sendo 41 `distintas` e quatro `mesma_origem`, estes em três casos. A seleção por RMSE cromático 16×16 é descrita, mas o CSV não guarda escore nem origem de cada seleção. | Documentar sobreposição entre listas se confirmada, ou corrigir a contagem. Guardar critério e escore para os casos revistos. **Na revisão da Fase 2.** [L-10](C:/trabCDados/projeto-cnn/docs/METHODOLOGY.md:303) |
| **A07** | **MÉDIO** | R34/L-08 ainda registram materiais ausentes. R01 chama o vazamento oficial de preliminar. A garantia ampla da célula 61 excede o que grupos e hashes demonstram. | Atualizar referências, tempos verbais e alcance das garantias. **Antes de aprovar a narrativa.** [R34](C:/trabCDados/projeto-cnn/docs/REFERENCES.md:217) · [L-08](C:/trabCDados/projeto-cnn/docs/METHODOLOGY.md:301) |
| **A08** | **MÉDIO** | As duas sondagens da seção 8 demonstraram falhas em conflito por pixels e chaves nulas. A célula 59 atribui importância a atributos sem experimento que a isole. | Acrescentar as duas regressões específicas e moderar a interpretação dos atalhos. **Na próxima revisão autorizada dos módulos.** |
| **A09** | **MÉDIO** | Crédito truncado em folha de contato, PNG derivado ausente da lista nominal e alinhamento incompletamente descrito nos rodapés. | Corrigir a renderização e conferir os créditos dos artefatos usados na entrega. **Antes de distribuição.** |
| **A10** | **BAIXO** | Avisos de compatibilidade reproduzidos, ausência de histórico para explicar os 47 testes e documentação que chama os arquivos de versionados antes do primeiro commit. | Registrar a saída da suíte por marco e ajustar a terminologia. Commit depende de autorização específica. |

## 17. Problemas a corrigir antes da Fase 3 definitiva

1. **Revisar os candidatos sem consultar desempenho de modelos.** Começar pelos cinco pares da seção 9, pelo positivo já registrado na linha 63 e pelos incertos que atravessam conjuntos. Aplicar o mesmo procedimento aos candidatos equivalentes de todas as partições. Registrar `mesma cena provável`, `distintas` ou `inconclusivo`, responsável, fundamento e ação. Uma correspondência visual pode justificar manter arquivos juntos sem atribuir identidade de planta.
2. **Reaprovar a divisão.** Preservar o manifesto atual e seus resultados como evidência da primeira versão. Para a versão proposta, registrar as ligações aceitas ou isolamentos, o destino dos grupos afetados, a nova distribuição e o hash. Evitar introduzir no novo teste imagens já utilizadas nos diagnósticos de desenvolvimento quando houver alternativa. Nenhum ajuste deve buscar favorecer uma métrica.
3. **Validar a regra que falhou.** Além de grupo/hash sem interseção, todo par adjudicado para permanecer junto precisa acabar no mesmo grupo ou receber uma exclusão lógica documentada. Recalcular os diagnósticos leves na partição aprovada.
4. **Congelar o protocolo de M1/M2 e o histórico de aquisição.** Registrar métrica de seleção, checkpoint, empate, orçamento, transformações e política de teste. Proteger `aquisicao.csv` antes de executar o fluxo documentado.

Essas são propostas para aprovação do responsável. Nenhuma foi aplicada.

## 18. Melhorias que podem ser adiadas

Podem esperar a segunda backbone de transfer learning, múltiplas sementes, ablações isoladas, intervalos de confiança, calibração formal e validação externa. Também pode esperar uma investigação exaustiva de parentesco entre imagens. Sem IDs de planta, mais engenharia de similaridade não produzirá uma garantia biológica.

Para atalhos, basta inicialmente definir **na validação** uma amostra por classe com acertos e erros, anotar órgão e tipo de fundo quando identificáveis e informar o número de exemplos por estrato. Comparar a previsão com e sem uma faixa periférica padronizada pode acrescentar evidência de sensibilidade. A máscara também altera a distribuição da imagem, portanto a interpretação continua limitada. Grad-CAM pode complementar essa leitura depois de haver uma CNN treinada.

## 19. Arquitetura CNN recomendada

**M1 deve ser a primeira entrega funcional.** Minha proposta inicial usa RGB **128×128**, uma das resoluções já previstas no plano. A escolha reduz o custo e permite manter `Flatten` no exemplo didático. A preservação de lesões pequenas nessa resolução é uma hipótese a verificar no treino e na validação.

| Etapa | Proposta para M1 | Saída |
|---|---|---|
| Entrada | RGB, resize preservando proporção, regra comum para completar o quadro, `Rescaling(1/255)` | 128×128×3 |
| Bloco 1 | `Conv2D(16, 3×3, stride=1, padding="same", ReLU)` e `MaxPooling2D(2×2, stride=2)` | 64×64×16 |
| Bloco 2 | Mesmo padrão, 32 filtros | 32×32×32 |
| Bloco 3 | Mesmo padrão, 64 filtros | 16×16×64 |
| Classificador | `Flatten`, `Dense(64, ReLU)`, `Dense(5, softmax)` | Cinco escores na ordem do `config.yaml` |

Com vieses, são **1.072.549 parâmetros calculados** para essa configuração. A primeira densa concentra 1.048.640. Esse número ajuda a explicar em aula tanto a capacidade da rede quanto o risco de sobreajuste. `GlobalAveragePooling2D` com a mesma densa reduziria o total para **28.069**. É uma alternativa de arquitetura, apropriada sobretudo para M3. Se a comparação é M1 versus regularização, convém manter a mesma cabeça nos dois modelos.

**M2.** Mesmos blocos, resolução e cabeça. Aplicar apenas no treino flip horizontal e rotações discretas coerentes com as vistas observadas, após conferir exemplos. Começar com dropout 0,2 antes da saída ou da primeira densa, em posição registrada. Evitar alteração de matiz. O contraste experimental mede o pacote augmentation + dropout.

**M3.** Se o orçamento permitir, escolher previamente **MobileNetV2**, `include_top=False`, pooling global e saída de cinco classes. Usar a transformação específica para `[-1,1]`. EfficientNetB0 também é defensável, mas espera pixels em `[0,255]` e já contém rescaling. Escolher uma backbone evita transformar a atividade em busca de arquitetura. [MobileNetV2 no Keras](https://keras.io/api/applications/mobilenet/mobilenet_models/) · [EfficientNet no Keras](https://keras.io/api/applications/efficientnet/efficientnet_models/)

## 20. Protocolo experimental recomendado

Os valores abaixo são **propostas para aprovação**, sem resultado empírico atribuído a eles.

| Decisão | Proposta |
|---|---|
| Dados e controle de entrada | Usar exclusivamente linhas `incluida` do manifesto reprovado e posteriormente **substituído por uma versão aprovada para treinamento**. Validar hash, caminhos, contagens e ordem das cinco classes antes de criar lotes. Embaralhar apenas treino. Visualizar imagens da partição de desenvolvimento após resize. |
| Geometria | Preservar proporção nas 39 imagens não quadradas e fixar uma política de preenchimento independente do rótulo. Verificar visualmente se a faixa artificial cria um marcador de minador. Documentar a política antes de treinar. |
| M1 e M2 | Uma execução principal por modelo, seed 42, batch 32, Adam `1e-3`, `SparseCategoricalCrossentropy`, máximo inicial de 30 épocas e paciência cinco. Começar sem pesos por classe para manter a comparação simples. Se houver experiência ponderada, derivar os pesos somente do treino e identificá-la separadamente. |
| Seleção | Métrica principal **F1-macro de validação**, calculada sobre os 993 exemplos da versão atual ou sobre a nova contagem aprovada, agregando todas as predições da época. Evitar a média dos F1 de cada lote. Usar as cinco classes e ordem fixa. |
| Checkpoint e empate | `ModelCheckpoint(save_best_only=True)` e `EarlyStopping` acompanhando a mesma série de validação, no sentido de maximização. Recarregar o checkpoint escolhido. Empate de épocas no valor observado favorece a primeira. Para modelos, o grupo pode pré-fixar uma margem prática, por exemplo 0,005 de F1, e preferir o modelo menor dentro dela. Essa margem é convenção de decisão, sem significado de teste estatístico. |
| M3 | Primeira etapa com backbone congelada, até dez épocas, Adam `1e-3`. Fine-tuning opcional de um bloco superior, com recompilação e LR inicial `1e-5`, por até dez épocas adicionais. Manter BatchNorm em modo de inferência e preservar o melhor checkpoint entre as duas etapas. [Guia oficial do Keras](https://keras.io/guides/transfer_learning/) |
| Orçamento | Priorizar M1 e M2. Como teto inicial, propor uma sessão de GPU de até duas horas para a comparação principal e liberar M3 conforme o tempo medido. Registrar GPU, duração, épocas efetivas, versões, seed, parâmetros totais/treináveis e hash do manifesto. |
| Avaliação final | Selecionar pela validação, registrar a decisão e abrir o teste uma vez na Fase 4. Se o grupo quiser reportar os três modelos, congelar os três antes da abertura. Apresentar acurácia, precisão/recall/F1 e suporte por classe, F1-macro, matriz absoluta e normalizada, curvas de treino/validação e exemplos de erro. Preservar o vencedor escolhido antes do teste. |
| Notebook | Exibir loader, um lote, arquitetura, `summary`, `compile`, `fit`, callbacks, curvas e interpretação no corpo da seção 3. Reservar os módulos para operações auxiliares. |

## 21. Parecer final e solicitação ao Claude

**O CajuVision atende aos requisitos correspondentes à etapa atual e está metodologicamente próximo das aulas.** A engenharia de dados produziu evidência verificável e revelou uma falha importante no split oficial. A estrutura merece ser preservada. A apresentação e o caminho normal de reexecução precisam ser simplificados para que a CNN ocupe o centro do trabalho.

**O risco imediato está no split próprio.** A reprodução perfeita de grupos e hashes preserva também os erros de agrupamento. A inspeção independente encontrou candidatos fortes a recaptura nas fronteiras experimentais, inclusive treino/teste. Os F1 auxiliares permanecem resultados reais da primeira divisão. A independência necessária para usá-la em uma avaliação definitiva ainda não está suficientemente sustentada.

**Minha recomendação ao responsável é autorizar ao Claude uma revisão delimitada da Fase 2** com quatro entregas: conciliar os pares visuais e a contagem 45/47, apresentar uma divisão revisada com diferença e hash verificáveis, proteger a evidência da aquisição e atualizar R34/L-08 e a documentação do notebook. Depois da aprovação humana dessa revisão e do protocolo da seção 20, iniciar M1. M2 vem em seguida. M3 fica condicionado ao orçamento acadêmico.

**Estado final do Git.** `git status --short --branch` apresentou a mesma listagem no início e no fim: `No commits yet on main`, sem arquivos no índice. Como o Git sozinho não detectaria uma edição interna nesses arquivos ainda não rastreados, comparei também nomes e SHA-256 dos **46 arquivos candidatos**. A impressão digital agregada foi idêntica nas duas leituras: `3993c7e1fbaaf1277fed3ba18a048709e0eeb1b1061871492cfd04ccbfc1d44c`. O Git emitiu aviso de acesso ao arquivo global de exclusões do usuário. As regras locais foram lidas e passaram nos testes.

**Auditoria encerrada em modo READ/AUDIT/PLAN. O manifesto original e as evidências permanecem preservados para sua revisão.**
