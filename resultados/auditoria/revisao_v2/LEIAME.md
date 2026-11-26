# Revisão v2 das ligações: guia para a revisão humana

Estado em 2026-11-25: **vereditos propostos pelo agente; revisão humana pendente.** Opção C adotada como proposta preferencial. Método e números em `docs/METHODOLOGY.md` §4.12 (D-036/D-037).

## Ordem de revisão

`adjudicacao_pares.csv` está ordenado por prioridade.
- As colunas `folha` e `linha_folha` dizem onde está cada par: cada folha tem 10 pares, um por linha, identificados pelo código R.
- **Impacto** é o número de imagens que mudam de conjunto ou de status se o veredito proposto for invertido, com os demais fixos (`imagens_afetadas_se_invertido`). A coluna `teste_muda_se_invertido` conta as que entram no teste ou saem dele.

| Prioridade | Pares | O que decidir | Folhas |
|---|---:|---|---|
| **P1** | 26 | Mesma cena proposta entre conjuntos da v1, ou seja, as correções da v2. Confirmar `mesma_cena_provavel` ou marcar `distintas`. Se marcar `distintas`, as imagens voltam ao conjunto da v1; em 12 pares, uma delas volta ao teste | 01, 02 e 03 (linhas 1–6) |
| **P2** | 25 | O teste da v2 está em jogo. 11 `distintas` com um membro no teste: confirmar, senão a imagem sai do teste. 12 inconclusivos sequenciais já ligados: se forem `distintas`, voltam ao teste. 2 inconclusivos não sequenciais não ligados (R157 e R194, saudáveis, teste/treino): se forem `mesma_cena_provavel`, saem do teste | 08, 09, 10, 12, 16, 17 e 20 |
| **P3** | 31 | Inconclusivos cuja decisão muda só treino/validação | 08–12, 14 e 15 |
| P4 | 127 | Menor impacto. 111 pares não mudam a divisão; 16 mudam só treino/validação. Revisão opcional | demais |

## Como registrar

Em `adjudicacao_pares.csv`, preencha `veredito_humano` **só quando discordar ou quiser confirmar**, com um destes valores:
- `mesma_cena_provavel`: mesma cena fotográfica (não afirma que é a mesma planta);
- `distintas`;
- `inconclusivo`.

Preencha também `responsavel_humano` e, se quiser, `observacao_humana`. Veredito vazio mantém a proposta do agente.

Política para os inconclusivos: **C** (proposta preferencial) liga só os pares sequenciais, com Δ ≤ 2; **A** liga todos; **B** não liga nenhum. Impactos em `opcoes_manifesto_v2.csv`.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `adjudicacao_pares.csv` | 209 pares por prioridade: folha e linha; origem; grupos e conjuntos na v1 e na v2; pHash; similaridade deslocada; veredito e fundamento do agente; impacto da inversão; campos humanos |
| `ligacoes_v2_proposta.csv` | ligações da v1 + ligações adjudicadas (opção C), que reproduzem `dados/manifest_v2_proposto.csv` |
| `opcoes_manifesto_v2.csv` | opções A/B/C: grupos, distribuição, imagens que mudam de conjunto, SHA-256 |
| `diferencas_v1_v2.csv` | imagens que mudam de conjunto, de status ou de composição de grupo (opção C) |
| `divisao_v2_por_classe.csv` | contagens por classe e conjunto na v2 proposta |
| `controles_similaridade.csv` | controles negativos e distribuição do escore nos vereditos da Fase 2 |
| `conflitos_origem.csv` | os 45 pares de conflito da Fase 2, com lista de origem e escores (conciliação 45/47) |
| `exposicao_exploratoria.csv`, `amostra_eda_celula22.csv` | imagens do teste exibidas em figuras e folhas, na v1 e nas opções A/B/C |
| `resolucao_entrada_128_treino.jpg` | 400×400 × 128×128 em 15 imagens de treino (verificação da Fase 3) |

## Depois da aprovação

O agente fará, sob autorização:
1. recalcular a v2 com os vereditos humanos;
2. promovê-la a `dados/manifest.csv` e atualizar `config.yaml`;
3. recalcular os diagnósticos de atalho;
4. reexecutar o notebook nos modos forense e acadêmico.

A v1 permanece em `dados/historico/` e `resultados/auditoria/historico/v1/`.

Créditos das imagens nas folhas: CCMT, Mensah et al. (2023), Mendeley Data, v1, DOI 10.17632/bwh3zbpkpv.1, licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Alterações descritas no rodapé de cada folha.
