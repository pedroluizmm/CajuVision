# CajuVision

Classificação **experimental** de doenças e pragas do cajueiro com redes neurais convolucionais (TensorFlow/Keras).

Projeto 3 — Aprendizado Profundo (CNNs) · Ciência dos Dados · Universidade de Fortaleza (UNIFOR) · Prof. Caio Ponte · Grupo **Mergulhadores da Deep Web**.

> **Aviso:** os resultados deste projeto são experimentais e servem para apoio à triagem. Não constituem diagnóstico agronômico nem recomendação de tratamento.

## Status das fases

| Fase | Situação |
|---|---|
| 0 — Planejamento | Concluída; relatório aprovado em 2026-11-24 |
| 1 — Fundação | Concluída; aprovada em 2026-11-24 |
| 2 — Engenharia de dados | **Concluída em 2026-11-26.** Auditada pelo Codex ([docs/AUDITORIA_CODEX_FASE_2.md](docs/AUDITORIA_CODEX_FASE_2.md)); correções A01–A10 aprovadas em 2026-11-25. Pares revistos por dois agentes de IA (Opus e Codex, [docs/REVISAO_VISUAL_CODEX_V2.md](docs/REVISAO_VISUAL_CODEX_V2.md)), sem revisão humana imagem a imagem. **Divisão oficial: v2, opção C+** (4.617 / 983 / 940; METHODOLOGY.md D-041), congelada; v1 e opção C preservadas em `dados/historico/`. Lista de 42 imagens de teste já exibidas congelada (D-042) |
| 3 — Modelagem | **Em preparação.** Quatro arquiteturas implementadas no notebook (M1, M2, M3A EfficientNetV2-S, M3B ConvNeXt Tiny; D-043) e aprovadas nos smoke tests em CPU. Infraestrutura no Colab com persistência e retomada (D-046). A primeira execução na GPU (Colab Pro, T4) falhou por XLA na métrica F1-macro; a falha foi corrigida e validada localmente (D-047). **Benchmark em GPU pendente de nova execução.** **Treinamento definitivo não autorizado** |
| 4 — Avaliação | Não iniciada |
| 5 — Entrega | Não iniciada |

## Escopo da V1

- **Dados:** CCMT (Mensah et al., 2023), apenas o subconjunto raw de caju.
  - 6.549 imagens em 5 classes (antracnose, gomose, saudável, minador das folhas, ferrugem-vermelha), segundo os metadados públicos.
  - Licença CC BY 4.0.
- **Modelos:** M1 (CNN própria), M2 (CNN regularizada), M3A (EfficientNetV2-S) e M3B (ConvNeXt Tiny), os dois últimos com transfer learning. Sem YOLO: o problema é classificação, não detecção.
- **Limitações conhecidas:** imagens apenas de Gana, nenhuma classe de oídio, nenhum identificador de planta ou propriedade. Detalhes em [docs/METHODOLOGY.md](docs/METHODOLOGY.md) §5.

## Estrutura do repositório

```text
.
├── AGENTS.md                        regras compartilhadas para agentes de IA
├── CLAUDE.md                        importa AGENTS.md (Claude Code)
├── README.md
├── CajuVision.ipynb                 notebook acadêmico (Seções 1–2 completas; Seção 3 com arquiteturas e protocolo)
├── CajuVision_Plano_de_Projeto.pdf  plano original (somente leitura)
├── config.yaml                      parâmetros compartilhados
├── requirements.txt                 dependências principais (local e Colab)
├── requirements-dev.txt             dependências apenas locais
├── pytest.ini                       restringe a coleta de testes a tests/
├── .gitattributes                   finais de linha LF (manifesto com hash estável)
├── src/
│   ├── dataset.py                   aquisição verificada, manifesto, divisão agrupada, pré-processamento e tf.data
│   ├── audit.py                     integridade, duplicatas, hash perceptual, vazamento, atalhos
│   ├── evaluation.py                F1-macro (métrica Keras e scikit-learn), métricas por classe e bootstrap por grupos
│   ├── inference.py                 predição e contrato de saída (aviso de uso experimental)
│   └── execucao.py                  execução no Colab, pacotes, persistência, retomada e medição de custo
├── colab/
│   ├── CajuVision_colab.ipynb       executor remoto (roda o notebook acadêmico num runtime com GPU)
│   └── pacotes/                     pacotes de código e imagens para o Colab (gerados; ignorado pelo Git)
├── dados/
│   ├── manifest.csv                 manifesto oficial congelado (v2, opção C+)
│   ├── historico/                   v1 e proposta C, preservadas byte a byte
│   ├── brutos/                      imagens originais do CCMT (ignorado pelo Git)
│   └── cache/                       verificações auxiliares (ignorado pelo Git)
├── resultados/
│   ├── auditoria/                   registros e tabelas da auditoria (inclui inspeção visual)
│   │   ├── historico/v1/            resultados associados à v1 (divisão, ligações, atalhos)
│   │   └── revisao_v2/              revisão das ligações: adjudicação, folhas, opções, diferenças
│   ├── graficos/                    figuras da análise exploratória e do aumento de dados
│   ├── smoke/                       relatórios dos smoke tests (verificações técnicas, não métricas)
│   ├── benchmark/                   resumos leves dos benchmarks importados do Colab
│   └── execucoes/                   execuções locais com checkpoints (ignorado pelo Git)
├── docs/
│   ├── AUDITORIA_CODEX_FASE_2.md    auditoria independente da Fase 2 (texto integral)
│   ├── REVISAO_VISUAL_CODEX_V2.md   revisão visual independente dos pares P1/P2 (texto integral)
│   ├── METHODOLOGY.md               decisões, errata do plano, evidências, limitações
│   ├── REFERENCES.md                catálogo rastreável de referências
│   └── THIRD_PARTY_NOTICES.md       licenças e atribuições
├── tests/                           test_environment, test_dataset, test_audit, test_evaluation, test_execucao, test_inference
└── referencias/                     biblioteca local de consulta (ignorada pelo Git)
```

Criado no treinamento definitivo: `modelos/` (`*.json` versionados; `*.keras` ignorados).

## Preparar o ambiente

### Local (Windows, CPU)

Requer Python 3.13.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -v
```

O TensorFlow no Windows nativo roda apenas em CPU. Use o ambiente local para desenvolvimento, auditoria e testes.

### Google Colab (treinamento em GPU, a partir da Fase 3)

Runtime **2026.10** (Python 3.13, TensorFlow 2.21.0). As versões de `requirements.txt` são as desse runtime, então a instalação deve ser um *no-op*:

```bash
pip install -r requirements.txt
```

Não instale `requirements-dev.txt` no Colab: ele substituiria o kernel Jupyter do ambiente.

### Executar no Colab (benchmark e, quando autorizado, treinamento)

O executor `colab/CajuVision_colab.ipynb` roda o notebook acadêmico num runtime com GPU. Antes, ele confere a GPU, os pacotes (SHA-256) e cada imagem contra o manifesto. Checkpoints, estados e medições vão para o Google Drive, e uma sessão interrompida é retomada ao rodar de novo (METHODOLOGY.md D-046 e D-047). **Sem Drive montado, a execução para**: não há armazenamento temporário silencioso.

1. **Gerar os pacotes** (na raiz do repositório):
   - primeira vez: `.venv\Scripts\python -m src.execucao empacotar`, com `colab/pacotes/` vazia;
   - atualização só do código, com o mesmo pacote de imagens: `.venv\Scripts\python -m src.execucao empacotar --reaproveitar-imagens`. O zip de imagens é conferido membro a membro contra o manifesto, e as versões anteriores vão para `colab/pacotes/anteriores/`.

   O comando também gera `colab/pacotes/celula_colab.py`, uma **célula única** com os SHA-256 desta geração embutidos.
2. **No Colab (navegador):**
   1. escolha *Ambiente de execução > Alterar o tipo de ambiente de execução > GPU T4*;
   2. monte o Drive numa célula: `from google.colab import drive; drive.mount('/content/drive')`;
   3. envie para `/content`, pelo painel *Arquivos*, `pacotes.json`, `CajuVision_codigo.zip` e `CajuVision_colab.ipynb`. Envie também `CajuVision_imagens.zip`, se ainda não estiver lá;
   4. cole o conteúdo de `celula_colab.py` numa célula e execute.

   A célula confere os arquivos pelo SHA-256 (aceita nomes como `pacotes (1).json`), reaproveita o Drive montado e roda o executor com um identificador novo.
3. **Resultados:** no Drive, em `CajuVision/execucoes/<id>/` e `CajuVision/resultados_<id>.zip`. A última linha diz `RESULTADO: SUCESSO` só se todos os modelos executaram as épocas previstas.

Com a extensão oficial "Colab" do VS Code (`google.colab`), o caminho equivale: *Select Kernel > Colab > New Colab Server > GPU*, *Upload to Colab* e a mesma célula. O agente de IA **não** consegue conectar nem executar o kernel do Colab por conta própria: a extensão não oferece API para isso (METHODOLOGY.md L-18).

## Dados

As imagens **não** são versionadas. Para obtê-las (cerca de 395 MB, apenas o subconjunto raw de caju), rode na raiz do repositório:

```powershell
.venv\Scripts\python -m src.dataset adquirir
```

O comando confere versão, licença e impressão digital dos metadados públicos e baixa cada arquivo pela URL oficial, verificando tamanho e SHA-256.
- É retomável: arquivos íntegros são reaproveitados.
- Cada execução grava um **registro novo** (`resultados/auditoria/aquisicao_<data UTC>.csv`); o registro do download original (`aquisicao.csv`) nunca é sobrescrito.
- Termina com **código 1** se algum arquivo ficar sem verificação.
- O notebook, no modo forense, refaz a mesma verificação na Seção 2.3.

Se o pytest acusar `PermissionError` na pasta temporária do sistema, rode-o com `--basetemp` apontando para uma pasta gravável.

## Executar o notebook

- **Modo acadêmico** (padrão): verifica o manifesto congelado e exibe as tabelas e figuras salvas da auditoria, sem as imagens. As Seções 1–2 rodam em cerca de 15 s.
- **Modo forense:** reconstrói toda a auditoria a partir das imagens brutas e confere o manifesto byte a byte, sem nunca regravá-lo. Para ativá-lo, defina `CAJUVISION_MODO=forense` antes de abrir o kernel.
- **Seção 3** (`CAJUVISION_EXECUCAO`): `apresentacao` (padrão: arquiteturas, protocolo e resultados salvos, sem treinar), `smoke` (verificações técnicas em CPU com amostra pequena), `benchmark` (custo em GPU) ou `treino` (bloqueado em `config.yaml` até a autorização). O conjunto de teste continua trancado em todos os modos.
- **Fora do repositório** (ex.: Colab): envie `CajuVision_suporte.zip` junto com o notebook. A célula 2.0 extrai o pacote.
  - O pacote contém só o que o modo acadêmico lê, mais o registro de licenças.
  - `referencias/`, imagens brutas, manifestos históricos e folhas de revisão ficam de fora (METHODOLOGY.md §9). Do histórico entra só a tabela de atalhos da v1, usada na comparação da Seção 2.9.
  - Para gerá-lo, de forma reprodutível, a partir de um commit aprovado:

  ```bash
  git archive --format=zip -o CajuVision_suporte.zip <commit> config.yaml src dados/manifest.csv \
      docs/THIRD_PARTY_NOTICES.md resultados/graficos resultados/auditoria/inspecao \
      ':(glob)resultados/auditoria/*.csv' resultados/auditoria/historico/v1/diagnostico_atalhos.csv \
      resultados/auditoria/revisao_v2/adjudicacao_pares.csv resultados/auditoria/revisao_v2/opcoes_manifesto_v2.csv \
      resultados/auditoria/revisao_v2/revisao_codex_p1p2.csv resultados/smoke
  ```

  Depois que houver um benchmark importado, acrescente `resultados/benchmark` à lista.

  Como o pacote chega ao professor ainda é decisão do grupo (METHODOLOGY.md §9).

**Atribuição:** Mensah, P. K. et al. (2023). *Dataset for Crop Pest and Disease Detection* (CCMT), Mendeley Data, v1. DOI: [10.17632/bwh3zbpkpv.1](https://doi.org/10.17632/bwh3zbpkpv.1). Licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Referências e licenças

- Referências consultadas: [docs/REFERENCES.md](docs/REFERENCES.md). O Apêndice B explica como reconstruir `referencias/`.
- Material de terceiros e atribuições: [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).
- **Licença do CajuVision:** ainda não definida (decisão do grupo). Enquanto não houver arquivo `LICENSE`, vale o regime padrão de direitos autorais.
