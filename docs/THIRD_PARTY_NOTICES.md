# THIRD_PARTY_NOTICES — Licenças, atribuições e material de terceiros

Este documento registra o material de terceiros **efetivamente incorporado** ao CajuVision e as obrigações de licença correspondentes.
O catálogo de tudo o que foi **consultado** está em [REFERENCES.md](REFERENCES.md).
Ignorar arquivos no Git não elimina nenhuma obrigação de licença.

**Situação em 2026-11-26 (preparação da Fase 3):** licença autoral do CajuVision **ainda não definida** (decisão do grupo). Enquanto não houver arquivo `LICENSE`, vale o regime padrão de direitos autorais.

---

## 1. Material de terceiros incorporado ao repositório

### 1.1 Figuras derivadas de imagens do CCMT (desde a Fase 2)

- **Componente:** imagens do subconjunto raw de caju do CCMT (REFERENCES.md R01). **Licença:** CC BY 4.0.
- **Onde aparecem (versionados):**
  - `CajuVision.ipynb`, nas saídas das células da Seção 2;
  - `resultados/graficos/exemplos_por_classe.png`, `resultados/graficos/calibracao_pares.png` e `resultados/graficos/conflitos_rotulo.png`;
  - folhas de contato da Fase 2 em `resultados/auditoria/inspecao/` (7 arquivos);
  - folhas de revisão em `resultados/auditoria/revisao_v2/folhas/` (22 arquivos);
  - `resultados/auditoria/revisao_v2/resolucao_entrada_128_treino.jpg`;
  - `resultados/graficos/aumento_d4.png` (uma imagem de treino e suas 8 simetrias; desde 2026-11-26);
  - o pacote de suporte `CajuVision_suporte.zip`, que redistribui as figuras de `resultados/graficos/` e `resultados/auditoria/inspecao/` acompanhadas deste arquivo (README, "Executar o notebook").
- **Alterações feitas pelo CajuVision:**
  - redimensionamento e enquadramento para exibição;
  - alinhamento por rotação de 90° e/ou espelhamento nas figuras de pares;
  - redução para 128×128 e ampliação por vizinho mais próximo, e recortes centrais, na figura de resolução;
  - montagem em grade.
- **Atribuição:** cada figura traz o crédito com autoria, fonte, DOI, **link da licença** e as alterações aplicadas (texto da seção 2.1).
  - **Correção de 2026-11-25 (A09):** o rodapé das folhas de contato tinha largura fixa e terminava cortado ("Alte…"). Agora quebra em linhas e sai completo (teste `test_rodape_de_creditos_nao_e_truncado`). As folhas e figuras foram regeneradas com os mesmos pares e vereditos; as versões anteriores continuam no commit `ca5bbaa`.
- **Fora do Git:** as imagens originais completas ficam só localmente em `dados/brutos/`, que é ignorado pelo Git e não é redistribuído. Elas são recuperáveis pelo procedimento de aquisição verificada (`src/dataset.py`).
- **Pacote de imagens para o Colab (D-046):** `colab/pacotes/CajuVision_imagens.zip` (ignorado pelo Git) contém as 6.540 imagens incluídas, sem alteração de conteúdo. Ele serve só para processamento no runtime e no Google Drive do próprio grupo (armazenamento privado, sem publicação). O `pacotes.json` registra o crédito e a licença CC BY 4.0. Qualquer compartilhamento além do grupo exige a atribuição da seção 2.1.

Nenhum código ou peso de terceiros foi copiado ou adaptado para os arquivos versionados. O material de terceiros consultado continua só em `referencias/`, que é ignorado e não é redistribuído.

## 2. Incorporações previstas e textos de atribuição

| Componente | Fase | Licença | Obrigações |
|---|---|---|---|
| Imagens do CCMT usadas em figuras, notebook e apresentação — R01 | 2 em diante | CC BY 4.0 | Creditar autores, título e DOI; link da licença; **indicar alterações** (resize, recorte, augmentation); não sugerir endosso |
| Pesos pré-treinados no ImageNet da **EfficientNetV2-S** e da **ConvNeXt Tiny** (Keras Applications), usados pelo M3A e pelo M3B desde 2026-11-26 — R28 | 3 | Arquivos de pesos sem licença própria. Código de origem: `google/automl` Apache-2.0; `facebookresearch/ConvNeXt` MIT; conversão `sayakpaul/keras-convnext-conversion` Apache-2.0. Termos do ImageNet restritos a uso não comercial de pesquisa e educação (verificação direta pendente) | Download em tempo de execução, com hash conferido; **não redistribuir os pesos base**; registrar origem, tamanho e SHA-256 nos metadados do modelo (`config.yaml` → `treinamento.pesos_pre_treinados`); reavaliar antes de qualquer uso não acadêmico. Os pesos ajustados pelo projeto (`.keras`) também não são versionados |

### 2.1 Texto de atribuição a usar para o CCMT

> Imagens: Mensah, P. K. et al. (2023). *Dataset for Crop Pest and Disease Detection* (CCMT), Mendeley Data, v1. DOI: 10.17632/bwh3zbpkpv.1. Licença CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Alterações feitas pelo CajuVision: [descrever, ex.: redimensionamento para exibição, alinhamento por rotação/espelhamento, data augmentation].

Forma curta usada nos rodapés das figuras do notebook: *"Imagens: CCMT, Mensah et al. (2023), Mendeley Data, v1, DOI 10.17632/bwh3zbpkpv.1, licença CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Alteração: redimensionadas para exibição."* Nas figuras de pares, a alteração inclui o alinhamento por rotação de 90° e/ou espelhamento.

## 3. Dependências de software (instaladas no ambiente, não redistribuídas)

Licenças lidas dos metadados dos pacotes instalados no `.venv` em 2026-11-24. As dependências são instaladas pelo usuário a partir do PyPI e não são incluídas no repositório.

| Pacote | Versão | Licença declarada |
|---|---|---|
| tensorflow | 2.21.0 | Apache 2.0 |
| keras | 3.13.2 | Apache License 2.0 |
| numpy | 2.1.3 | BSD (classificador "BSD License") |
| pandas | 2.2.3 | BSD 3-Clause |
| scikit-learn | 1.6.1 | BSD 3-Clause |
| matplotlib | 3.10.0 | Licença própria baseada na PSF ("Python Software Foundation License") |
| pillow | 11.3.0 | MIT-CMU |
| PyYAML | 6.0.3 | MIT |
| pytest | 8.4.2 | MIT |
| ipykernel (só local) | 7.4.0 | BSD-3-Clause |

Dependências transitivas: ver `pip freeze` do ambiente. Se algum código de dependência for copiado para o repositório (não previsto), sua licença deverá ser reproduzida aqui.

`src/execucao.py` usa, quando disponíveis, duas dependências transitivas já presentes no `.venv` (via `ipykernel`) e no Colab: `psutil` 7.2.2 (BSD-3-Clause), para medir a RAM, e `jupyter_client` 8.10.0 (BSD-3-Clause), para executar o notebook num kernel separado. Nenhuma foi instalada para isso.

**Ferramentas do usuário (não incorporadas):** extensão "Colab" para VS Code (`google.colab` 0.9.7, Google, Apache-2.0; REFERENCES.md R38), instalada com autorização em 2026-11-26. O uso do Colab segue os termos de serviço do Google Colab.

## 4. Material apenas consultado com restrições relevantes (não incorporar)

| Referência | Restrição |
|---|---|
| CADI AI — R03 | Licenças conflitantes: AGPL-3.0 (README do GitHub e card do modelo) × CC BY-SA 4.0 (card do dataset); sem arquivo LICENSE. **Somente estudo** (D-017) |
| AlAsiri-Ali/cashew-leaf-disease-classification — R04 | **Sem licença**: todos os direitos reservados. **Somente leitura** (D-017) |
| Embrapa — Comunicado Técnico 298 — R06 | "Todos os direitos reservados à Embrapa": apenas citação |
| Cashew Protect (ICAR-DCR) — R05 | © ICAR-DCR: apenas citação |
| Artigos do arXiv com licença não exclusiva — R08, R11, R12, R15–R18, R20, R21, R24 | Leitura e estudo; não redistribuir os PDFs |
| Hughes & Salathé (2015) — R22 | CC BY-NC-SA 4.0: se algum trecho for reutilizado, uso não comercial e compartilhamento pela mesma licença |
| Exemplo de Grad-CAM do keras-io — R27 | Apache-2.0: adaptar só com autorização, mantendo o aviso de licença e indicando modificações |
