<!-- Procedência: texto integral da mensagem final da sessão do Codex "Revisar agrupamentos visuais" (id 01a215cc-57e3-75c0-829c-fdeab3cef858, 2026-11-26 03:00–03:09 UTC; originador codex_vscode, versão 0.171.0-alpha.13.2), extraído do registro local da sessão em 26/11/2026 porque o relatório não havia sido gravado em docs/. Revisão independente por IA, somente leitura; não é revisão humana. Conteúdo não editado; os caminhos absolutos são do original. SHA-256 do texto original (UTF-8): 6f6f030805e2336c70a5c47d6dd3b79c16b6b3c43f895aa6f02e6d6b3391e3a4. SHA-256 do arquivo de sessão no momento da extração: 47dc5c994edd5efc61a84b2ad27c5ff30d27388db0ef3d8022b7d2b968750f6a -->

**Recomendo aprovar a opção C como política de agrupamento e condicionar a aprovação definitiva do manifesto à decisão humana sobre R157 e R194.** Se os dois pares continuarem inconclusivos, recomendo agrupá-los por precaução. Essa decisão retiraria **quatro imagens** do teste, preservaria as cinco classes e resolveria os dois cruzamentos treino–teste conhecidos entre os candidatos inconclusivos da revisão. Não vejo motivo para reabrir a auditoria geral.

### Resultado da inspeção

Examinei individualmente os **51 pares solicitados**, correspondentes a **95 arquivos originais distintos**, todos de 400 × 400 pixels. Fiz a primeira leitura com os originais lado a lado, identificados apenas pelo código do par, sem exibir o veredito, o fundamento ou o escore do Opus. Nos casos ambíguos, comparei também rotações, espelhamentos e detalhes de nervuras. Em R101, a primeira leitura foi inconclusiva. Na segunda passagem, já após a comparação com o Opus, a rotação e o realce local de contraste revelaram bifurcações correspondentes que sustentam o parecer final.

| Prioridade | Inspecionados | Concordâncias | Divergências | Mesma cena provável pelo Codex | Cenas distintas pelo Codex | Inconclusivos pelo Codex |
|---|---:|---:|---:|---:|---:|---:|
| P1 | 26 | 26 | 0 | 26 | 0 | 0 |
| P2 | 25 | 14 | 11 | 1 | 21 | 3 |
| **Total** | **51** | **40** | **11** | **27** | **21** | **3** |

As **11 divergências** são casos que o Opus deixou inconclusivos. Em dez encontrei evidência a favor de cenas distintas. Em **R114** encontrei correspondência suficiente para manter a ligação por evidência visual. Os três pares que considero inconclusivos são **R013, R157 e R194**. R013 já está protegido no treino.

### R157 e R194

| Par | Leitura dos originais | Consequência de agrupar |
|---|---|---|
| **R157** · `healthy238` / `healthy332` | Após alinhar os pecíolos, as folhas têm dimensões, silhueta e espaçamento das nervuras semelhantes. O relevo perto do pecíolo e o perfil da extremidade diferem, mas a iluminação também muda. Falta uma marca localizada que permita reconhecer ou descartar a recaptura. **Inconclusivo.** | O grupo de teste contém `healthy331` e `healthy332`. As **duas** iriam para treino. |
| **R194** · `healthy418` / `healthy549` | A rotação aproxima o contorno e a disposição das nervuras principais. Há diferenças na curvatura do eixo e nas ramificações periféricas. Mesmo com contraste realçado e comparação espelhada, não identifiquei lesão ou detalhe local inequívoco para decidir. **Inconclusivo.** | O grupo de teste contém `healthy549` e `healthy550`. As **duas** iriam para treino. |

Há **duas imagens de teste diretamente implicadas** nos pares e **quatro imagens de teste afetadas** pela decisão sobre os grupos inteiros. Os grupos são distintos entre si. Minha recomendação é registrar a união como precaução metodológica, preservando o veredito visual *inconclusivo*. O custo conjunto é passar de 182 para 178 imagens saudáveis no teste. [Adjudicação dos pares](C:/trabCDados/projeto-cnn/resultados/auditoria/revisao_v2/adjudicacao_pares.csv) · [Manifesto proposto](C:/trabCDados/projeto-cnn/dados/manifest_v2_proposto.csv)

### Parecer por par

**M** = mesma cena provável · **D** = cenas distintas · **I** = inconclusivo. Na coluna de impacto, **Δ teste** indica quantas imagens entrariam no teste (`+`) ou sairiam dele (`−`) ao inverter **somente aquela ligação**, mantendo as demais decisões da opção C. Conferi os 51 impactos reconstruindo os grupos em memória. Um zero pode decorrer de outra ligação que mantém as imagens juntas.

#### P1 · 26 pares

| ID do par | Veredito do Opus | Veredito do Codex | Evidência visual | Impacto na divisão | Ação recomendada |
|---|---|---|---|---|---|
| R001 | M | M | Rasgos irregulares, ilhas verdes entre áreas marrons e abertura junto à nervura coincidem após deslocamento. | Juntos no treino. Δ teste 0 | Manter ligação |
| R002 | M | M | Coincidem a inserção no ramo diagonal, a curva da nervura central e as manchas difusas entre as mesmas nervuras. | Juntos no treino. Δ teste 0 | Manter ligação |
| R003 | M | M | O agrupamento de manchas claras e ferrugíneas reaparece dos dois lados da nervura, com pequeno reenquadramento. | Juntos na validação. Δ teste +1 | Manter ligação |
| R004 | M | M | Pontos escuros ocupam os mesmos espaços entre nervuras. Coincidem também o arco da margem superior e a curva da nervura central. | Juntos no treino. Δ teste 0 | Manter ligação |
| R005 | M | M | Coincidem as placas claras, os pontos escuros sobre o eixo e a reentrância da margem inferior direita. | Juntos na validação. Δ teste +1 | Manter ligação |
| R031 | M | M | Em lados opostos do eixo reaparecem a lesão clara, o ponto escuro com halo amarelo e as marcas na ponta. O fundo também corresponde. | Juntos no treino. Δ teste +1 | Manter ligação |
| R032 | M | M | A lesão clara lateral, a concentração de manchas no ápice e o ponto com halo perto da base acompanham o deslocamento da folha. | Juntos no treino. Δ teste 0 | Manter ligação |
| R036 | M | M | A placa marrom toca o mesmo trecho da borda. Dois pontos inferiores e a segunda folha no fundo confirmam a correspondência. | Juntos no treino. Δ teste +1 | Manter ligação |
| R037 | M | M | Ao girar a folha, a área amarela com pontos escuros e as pequenas manchas junto à nervura mantêm a mesma disposição. | Juntos no treino. Δ teste +1 | Manter ligação |
| R045 | M | M | Coincidem a marca marrom ramificada no limbo, a faixa estreita junto ao pecíolo e a falha na margem. | Juntos no treino. Δ teste 0 | Manter ligação |
| R053 | M | M | As bifurcações finas junto à borda e a folha avermelhada atrás da folha principal permanecem na mesma relação. | Juntos no treino. Δ teste +1 | Manter ligação |
| R054 | M | M | A dobra pronunciada na margem superior, o entalhe à direita e as sombras das nervuras se repetem. | Juntos no treino. Δ teste 0 | Manter ligação |
| R055 | M | M | O reenquadramento desloca em conjunto a dobra superior, o pequeno recorte lateral e o padrão de luz no limbo. | Juntos no treino. Δ teste 0 | Manter ligação |
| R056 | M | M | Coincidem o ramo acima da folha, a inserção do pecíolo, o traçado das nervuras e as áreas azuladas difusas. | Juntos no treino. Δ teste 0 | Manter ligação |
| R060 | M | M | As mesmas nervuras arqueadas projetam sombras sob o eixo. As bifurcações finas e o contorno acompanham o deslocamento. | Juntos no treino. Δ teste 0 | Manter ligação |
| R101 | M | M | Após rotação de 180° e realce de contraste, coincidem uma bifurcação em Y à esquerda, um pequeno traço curvo logo abaixo e a sequência das inserções no eixo. | Juntos no treino. Δ teste +1 | Manter ligação |
| R107 | M | M | A lesão marrom bilobada cruza a mesma nervura lateral. A dobra escura superior também coincide. | Juntos no treino. Δ teste 0 | Manter ligação |
| R119 | M | M | A trilha branca estreita, as manchas ao redor do eixo e uma falha na borda coincidem após rotação. | Juntos no treino. Δ teste +1 | Manter ligação |
| R120 | M | M | Coincidem o furo oval junto ao eixo, o ponto escuro central e as faixas de pontuações alaranjadas. | Juntos no treino. Δ teste +1 | Manter ligação |
| R124 | M | M | As placas esbranquiçadas de formas irregulares e os pontos alaranjados mantêm sua posição relativa às nervuras após rotação. | Juntos no treino. Δ teste +1 | Manter ligação |
| R129 | M | M | As faixas brancas granulares, a sombra escura lateral e os pontos sobre o eixo acompanham a rotação. | Um membro no treino e outro excluído. Δ teste 0 | Manter grupo e exclusão |
| R133 | M | M | Mesmo com foco diferente, coincidem a mancha branca arredondada acima do eixo e o agrupamento marrom abaixo dele. | Juntos no treino. Δ teste **+2** | Manter ligação |
| R134 | M | M | A distribuição de pontos brancos em torno das junções das nervuras e as marcas escuras sobre o eixo se repetem. | Juntos no treino. Δ teste +1 | Manter ligação |
| R149 | M | M | Coincidem o pecíolo em gancho, as dobras levantadas e o desenho ramificado das marcas marrons. | Juntos no treino. Δ teste 0 | Manter ligação |
| R151 | M | M | A rotação alinha a grande placa marrom fissurada, os lóbulos deformados e os furos junto à margem. | Juntos no treino. Δ teste 0 | Manter ligação |
| R156 | M | M | A placa fissurada tem o mesmo desenho interno. Reaparecem a área prateada e a sequência de recortes na borda. | Juntos no treino. Δ teste 0 | Manter ligação |

#### P2 · 25 pares

Nesta tabela, **revisar antes de separar** significa que meu parecer favorece cenas distintas, mas a ligação atual já protege a avaliação. Desfazê-la devolveria ao teste uma ou mais imagens. Recomendo decisão humana antes dessa devolução.

| ID do par | Veredito do Opus | Veredito do Codex | Evidência visual | Impacto na divisão | Ação recomendada |
|---|---|---|---|---|---|
| R009 | D | D | Uma folha tem reentrância inferior e placa clara perto da ponta. A outra apresenta margem contínua nessa região e manchas mais esparsas. | Teste/treino. Δ teste −1 | Manter separadas |
| R012 | I | D | Com as pontas orientadas no mesmo sentido, as placas marrons e a concentração de pontos brancos ocupam posições diferentes nas primeiras nervuras visíveis. | Juntos no treino. Δ teste +1 | Revisar antes de separar |
| R013 | I | I | Uma foto mostra a extremidade da folha e a outra privilegia o trecho médio. A área comparável é insuficiente e faltam marcas locais. | Juntos no treino. Δ teste +1 | Manter ligação cautelar |
| R014 | D | D | Uma imagem mostra trilha sinuosa que termina em pequenas áreas translúcidas. A outra tem uma grande placa marrom contínua na margem. | Teste/treino. Δ teste −1 | Manter separadas |
| R038 | D | D | Uma placa marrom avança da margem até perto do eixo. Na outra folha, a margem tem perda de tecido e o limbo correspondente permanece verde. | Treino/teste. Δ teste −1 | Manter separadas |
| R039 | D | D | Uma folha tem grande abertura junto à base. A outra apresenta rasgos transversais a meia altura e pontuação disseminada. | Teste/treino. Δ teste −1 | Manter separadas |
| R046 | D | D | Sobre o mesmo tipo de tecido, só uma folha apresenta a marca avermelhada junto ao eixo e o conjunto de pontos escuros abaixo. A venação também difere. | Teste/treino. Δ teste −1 | Manter separadas |
| R047 | D | D | A folha verde tem pequenos pontos agrupados. A folha castanha apresenta manchas extensas, outro padrão de nervuras e outra distribuição de marcas. | Treino/teste. Δ teste −1 | Manter separadas |
| R057 | I | D | No mesmo fundo rosa, uma folha afunila junto ao pecíolo. A outra tem uma saliência pronunciada na margem inferior e outra sequência de nervuras nessa região. | Juntos na validação. Δ teste +1 | Revisar antes de separar |
| R066 | D | D | Uma folha tem margem muito assimétrica, com reentrância lateral. A outra tem perfil mais regular e uma marca clara perto do pecíolo. | Teste/treino. Δ teste −1 | Manter separadas |
| R068 | D | D | Diferem o pequeno entalhe perto do pecíolo, a largura da parte inferior e a posição de uma marca escura junto ao eixo. | Teste/treino. Δ teste −1 | Manter separadas |
| R069 | D | D | Uma folha tem pequeno entalhe junto à base do limbo. Na outra, o pecíolo inclina-se em outra direção e as nervuras chegam de modo diferente à margem. | Teste/treino. Δ teste −1 | Manter separadas |
| R076 | D | D | Mesmo após rotação, diferem a terminação do pecíolo, as dobras transversais perto dele e o perfil da ponta. | Teste/treino. Δ teste −1 | Manter separadas |
| R083 | I | D | Uma folha tem marca clara perto da ponta. A outra tem pequena marca lateral e bifurcações diferentes na metade inferior esquerda. | Juntos no treino. Δ teste +1 | Revisar antes de separar |
| R085 | I | D | Diferem a curvatura da nervura central e as bifurcações laterais. O ponto claro sobre uma nervura direita e a falha periférica da outra folha ficam em locais diferentes. | Juntos na validação. Δ teste **+6** | Priorizar se houver desagrupamento |
| R090 | I | D | Uma folha apresenta desvio localizado no eixo e um pequeno ressalto na margem superior direita. A outra tem eixo mais regular e nervuras com outra inserção. | Juntos no treino. Δ teste +1 | Revisar antes de separar |
| R091 | I | D | A silhueta é próxima, mas divergem a sequência das bifurcações junto às margens, a inclinação do eixo na ponta e a forma terminal do limbo. | Juntos no treino. Δ teste +1 | Revisar antes de separar |
| R092 | I | D | Com os pecíolos voltados para o mesmo lado, uma nervura central segue quase reta e a outra se arqueia. Também diferem a margem inferior e a disposição das dobras. | Juntos no treino. Δ teste +1 | Revisar antes de separar |
| R095 | I | D | Uma folha tem ponta assimétrica com pequeno ponto castanho. A outra tem extremidade arredondada e nervuras inferiores mais regularmente distribuídas. | Juntos no treino. Δ teste **+2** | Priorizar se houver desagrupamento |
| R096 | D | D | Uma folha é mais estreita e tem pequeno ponto perto da ponta. A outra é mais larga, com ramificações laterais que alcançam a margem em outros pontos. | Treino/teste na v2. Δ teste **−2** | Manter separadas |
| R098 | I | D | Uma folha tem marca irregular junto à margem esquerda, sobre uma ramificação. Na outra, o contorno e as terminações das nervuras vizinhas diferem. | Juntos no treino. Δ teste +1 | Revisar antes de separar |
| R114 | I | M | Ao espelhar uma imagem, alinham-se a área lesionada, a sequência irregular de marcas marrons sobre o eixo e um ponto escuro afastado da lesão. | Juntos no treino. Δ teste +1 | Manter ligação por evidência visual |
| R130 | I | D | Com os eixos alinhados, diferem as bifurcações laterais, a largura do limbo e a distribuição dos pontos claros nos espaços entre nervuras. | Juntos na validação. Δ teste +1 | Revisar antes de separar |
| R157 | I | I | Silhueta e venação compatíveis após rotação, sem marca local decisiva. | Treino/teste. Δ teste **−2** | Decisão humana. Na dúvida, agrupar |
| R194 | I | I | O alinhamento aproxima a forma geral, mas deixa ambíguas as ramificações periféricas. | Treino/teste. Δ teste **−2** | Decisão humana. Na dúvida, agrupar |

Ao todo, **37 decisões individuais podem alterar o teste**: os 25 P2 e 12 P1. Os P1 são **R003, R005, R031, R036, R037, R053, R101, R119, R120, R124, R133 e R134**. A maior alteração individual é R085, com seis imagens. [Folhas de contato](C:/trabCDados/projeto-cnn/resultados/auditoria/revisao_v2/folhas) · [Guia de interpretação dos impactos](C:/trabCDados/projeto-cnn/resultados/auditoria/revisao_v2/LEIAME.md)

### Verificação da opção C

Os **25 pares de mesma cena provável com ambos os membros incluídos em conjuntos diferentes da v1** passaram ao mesmo grupo e ao mesmo conjunto: **23 no treino e 2 na validação**. Desses 25, **18 envolviam o teste**. O 26º P1, R129, liga uma imagem de treino a uma duplicata exata já excluída. Sua cópia incluída está no grupo correto no treino.

Reconstruí em memória os componentes das **1.039 ligações** e reapliquei a prioridade treino → validação → teste. A comparação com o manifesto proposto resultou em **zero divergências de conjunto**. Dos **5.584 grupos registrados**, **5.581** contêm imagens incluídas e **zero** atravessam conjuntos. O CSV de diferenças confere com os manifestos nos **224 caminhos** registrados. O SHA-256 calculado do manifesto proposto foi `cae7abcea78ad23559dec94bee3e20c393cf08fa72ce0b0411502ff8c9d93083`. As verificações usaram `.venv\Scripts\python -B -`, somente com leitura e cálculo em memória. [Manifesto v1](C:/trabCDados/projeto-cnn/dados/manifest.csv) · [Manifesto v2 proposto](C:/trabCDados/projeto-cnn/dados/manifest_v2_proposto.csv) · [Diferenças v1–v2](C:/trabCDados/projeto-cnn/resultados/auditoria/revisao_v2/diferencas_v1_v2.csv)

| Classe na opção C atual | Treino | Validação | Teste |
|---|---:|---:|---:|
| Antracnose | 1.226 | 252 | 247 |
| Gomose | 271 | 63 | 58 |
| Saudável | 978 | 205 | 182 |
| Minador | 973 | 203 | 201 |
| Ferrugem | 1.165 | 260 | 256 |
| **Total** | **4.613** | **983** | **944** |

As cinco classes permanecem nos três conjuntos. A menor célula é gomose no teste, com 58 imagens. Houve **29 movimentos de teste para treino, 10 de teste para validação e 20 de validação para treino**. Entraram **zero imagens novas no teste**. Os 6.540 registros incluídos, oito isolados e um excluído conservaram seus status. Isso verifica a representação por classe. A independência entre plantas ou propriedades continua desconhecida. [Distribuição por classe](C:/trabCDados/projeto-cnn/resultados/auditoria/revisao_v2/divisao_v2_por_classe.csv) · [Metodologia, §4.12 e L-03](C:/trabCDados/projeto-cnn/docs/METHODOLOGY.md)

**C continua sendo a melhor política geral entre A, B e C.** A opção A produz um grupo de 98 imagens na série de estúdio. A opção B desfaz a proteção dos inconclusivos sequenciais, inclusive em casos como R114, para o qual encontrei correspondência visual. A opção C limita o maior grupo a 11 e resolveu todas as 25 recapturas entre conjuntos confirmadas nesta revisão. Persistem, no registro, 24 candidatos inconclusivos não sequenciais entre treino e validação, além dos dois entre treino e teste aqui examinados. Os 24 ficaram fora do escopo visual solicitado. Também podem existir recapturas que a seleção de candidatos não recuperou. [Comparação das opções](C:/trabCDados/projeto-cnn/resultados/auditoria/revisao_v2/opcoes_manifesto_v2.csv) · [Auditoria que originou a revisão](C:/trabCDados/projeto-cnn/docs/AUDITORIA_CODEX_FASE_2.md)

### Exposição visual e decisão de aprovação

**Recomendo manter as imagens visualmente expostas na avaliação principal e pré-especificar a análise de sensibilidade.** Reconstituí a união dos caminhos exibidos nas fontes registradas. Na opção C atual, são **43 imagens únicas entre 944**: 14 de antracnose, 2 de gomose, 10 saudáveis, 9 de minador e 8 de ferrugem. A exclusão sistemática dessas imagens retiraria do teste justamente parte dos casos selecionados para investigar recapturas. Na abertura final, o mesmo modelo congelado pode produzir o F1-macro principal nas **944** e o F1-macro de sensibilidade nas **901** restantes, com suporte por classe. A comparação deve ser reportada qualquer que seja o sentido da diferença. [Registro de exposição](C:/trabCDados/projeto-cnn/resultados/auditoria/revisao_v2/exposicao_exploratoria.csv)

A lista e os denominadores devem acompanhar o **manifesto efetivamente aprovado**. Conferi também o cenário conservador recomendado, mantendo as demais ligações de C e acrescentando apenas R157 e R194. Ele resultaria em **4.617 / 983 / 940** imagens de treino, validação e teste, com **zero entradas novas no teste** em relação à v1. Das 940 de teste, **41** teriam exposição registrada e **899** comporiam a sensibilidade. Esses números descrevem um cenário calculado em memória.

Para encerrar a engenharia de dados, recomendo a seguinte decisão humana:

1. **Resolver R157 e R194 antes da aprovação definitiva.** São os únicos inconclusivos examinados ainda abertos entre treino e teste. Persistindo a dúvida, recomendo aprovar as duas uniões cautelares.
2. **Manter as ligações dos dez pares em que favoreço cenas distintas, salvo decisão humana de devolver imagens ao teste.** Isso permite encerrar a fase sem uma nova rodada ampla. Se o grupo quiser desfazê-las, priorize **R085** e **R095**. Desfazer as dez devolveria **16 imagens** ao teste da proposta, todas originalmente no teste da v1.
3. **Manter R013 e R114 agrupados.** R013 continua incerto e protegido. R114 tem evidência visual positiva. Nenhum dos dois exige nova inspeção humana para conservar a divisão atual.

Este é um **parecer independente por IA** sobre correspondência fotográfica. A adjudicação humana e a aprovação do responsável continuam pendentes. O trabalho foi integralmente de leitura: arquivos, manifesto e campos de revisão humana permanecem como estavam. **Aguardo sua aprovação.**
