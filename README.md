# CajuVision

Classificação **experimental** de doenças e pragas do cajueiro com redes neurais convolucionais (TensorFlow/Keras).

Projeto 3 — Aprendizado Profundo (CNNs) · Ciência dos Dados · Universidade de Fortaleza (UNIFOR) · Prof. Caio Ponte · Grupo **Mergulhadores da Deep Web**.

> **Aviso:** os resultados deste projeto são experimentais e servem para apoio à triagem. Não constituem diagnóstico agronômico nem recomendação de tratamento.

## Status das fases

| Fase | Situação |
|---|---|
| 0 — Planejamento | Concluída; relatório aprovado em 2026-11-24 |
| 1 — Fundação | Concluída; aprovada em 2026-11-24 |
| 2 — Engenharia de dados | Executada em 2026-11-24; **aguardando revisão** do responsável (manifesto congelado, notebook com as Seções 1–2) |
| 3 — Modelagem | Não iniciada |
| 4 — Avaliação | Não iniciada |
| 5 — Entrega | Não iniciada |

## Escopo da V1

- **Dados:** CCMT (Mensah et al., 2023), apenas o subconjunto raw de caju.
  - 6.549 imagens em 5 classes (antracnose, gomose, saudável, minador das folhas, ferrugem-vermelha), segundo os metadados públicos.
  - Licença CC BY 4.0.
- **Modelos planejados:** M1 (CNN própria), M2 (CNN regularizada), M3 (Transfer Learning).
- **Limitações conhecidas:** imagens apenas de Gana, nenhuma classe de oídio, nenhum identificador de planta ou propriedade. Detalhes em [docs/METHODOLOGY.md](docs/METHODOLOGY.md) §5.

## Estrutura do repositório

```text
.
├── AGENTS.md                        regras compartilhadas para agentes de IA
├── CLAUDE.md                        importa AGENTS.md (Claude Code)
├── README.md
├── CajuVision.ipynb                 notebook acadêmico (Seções 1 e 2 nesta versão parcial)
├── CajuVision_Plano_de_Projeto.pdf  plano original (somente leitura)
├── config.yaml                      parâmetros compartilhados
├── requirements.txt                 dependências principais (local e Colab)
├── requirements-dev.txt             dependências apenas locais
├── pytest.ini                       restringe a coleta de testes a tests/
├── .gitattributes                   finais de linha LF (manifesto com hash estável)
├── src/
│   ├── dataset.py                   aquisição verificada, manifesto e divisão agrupada
│   └── audit.py                     integridade, duplicatas, hash perceptual, vazamento, atalhos
├── dados/
│   ├── manifest.csv                 manifesto congelado (status, grupo e conjunto de cada imagem)
│   ├── brutos/                      imagens originais do CCMT (ignorado pelo Git)
│   └── cache/                       verificações auxiliares (ignorado pelo Git)
├── resultados/
│   ├── auditoria/                   registros e tabelas da auditoria (inclui inspeção visual)
│   └── graficos/                    figuras da análise exploratória
├── docs/
│   ├── METHODOLOGY.md               decisões, errata do plano, evidências, limitações
│   ├── REFERENCES.md                catálogo rastreável de referências
│   └── THIRD_PARTY_NOTICES.md       licenças e atribuições
├── tests/                           test_environment.py, test_dataset.py, test_audit.py
└── referencias/                     biblioteca local de consulta (ignorada pelo Git)
```

Criados nas fases seguintes, quando tiverem conteúdo: `src/evaluation.py`, `src/inference.py` e `modelos/` (`*.json` versionados; `*.keras` ignorados).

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

## Dados

As imagens **não** são versionadas. Para obtê-las (cerca de 395 MB, apenas o subconjunto raw de caju), rode na raiz do repositório:

```powershell
.venv\Scripts\python -m src.dataset adquirir
```

O comando confere versão, licença e impressão digital dos metadados públicos e baixa cada arquivo pela URL oficial, verificando tamanho e SHA-256. É retomável: arquivos íntegros são reaproveitados. O notebook executa a mesma verificação na Seção 2.3.

Se o pytest acusar `PermissionError` na pasta temporária do sistema, rode-o com `--basetemp` apontando para uma pasta gravável.

**Atribuição:** Mensah, P. K. et al. (2023). *Dataset for Crop Pest and Disease Detection* (CCMT), Mendeley Data, v1. DOI: [10.17632/bwh3zbpkpv.1](https://doi.org/10.17632/bwh3zbpkpv.1). Licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Referências e licenças

- Referências consultadas: [docs/REFERENCES.md](docs/REFERENCES.md). O Apêndice B explica como reconstruir `referencias/`.
- Material de terceiros e atribuições: [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).
- **Licença do CajuVision:** ainda não definida (decisão do grupo). Enquanto não houver arquivo `LICENSE`, vale o regime padrão de direitos autorais.
