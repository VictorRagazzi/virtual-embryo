# Roteiro do apresentador — Virtual Embryo (as três submissões E12.5)

10 slides · 10–12 minutos · tom de discussão, sem detalhar os filtros.

## 1. Task 1 · E12.5: as três submissões

O gráfico mostra o piso (50 = copiar o E10.5) e as três notas. A 1ª tirou 68,93 e a 2ª 65,09. A nota final da equipe é a melhor das duas oficiais, 68,93. A extra foi enviada pela conta do orientador, com permissão dele, e tirou 70,66. Ela não conta para a equipe, mas é a mais informativa. Escala: 50 = copiar o E10.5; maior é melhor.

## 2. Como o modelo foi treinado, usado e testado

Ler o desenho de cima para baixo (bolinha cheia = dia real; vazia = dia previsto):
- **Treino:** o modelo aprende "um dia de passo" com os pares reais E8.5 → E9.5 e E9.5 → E10.5.
- **Previsão E12.5 (o que foi submetido):** parte do E10.5 real e dá dois passos, E11.5 previsto → E12.5 previsto. O E11.5 não existe nos dados.
- **Teste interno, 1 passo:** modelo treinado só com E8.5 → E9.5; prevê o E10.5 a partir do E9.5 real e compara com o E10.5 real.
- **Teste interno, 2 passos:** mesmo treino; parte do E8.5 real, prevê o E9.5 e usa essa previsão para prever o E10.5. É o teste que mais se parece com a situação do E12.5 (dois passos encadeados).

Falar também: segundo o protocolo oficial, até E10.5 o coração veio com tecido em volta; no E12.5 a maior parte foi retirada. O teste interno não tem como medir isso (aparece no slide 6).

## 3. Um modelo, aplicado duas vezes, e filtros no final

Percorrer o desenho:
1. **E10.5 real:** matriz células × 32.285 genes.
2. **Codificador (autoencoder):** comprime cada célula em 48 números. Nestas submissões é um autoencoder, não o Nyström + PCA das apresentações anteriores (trocado no E069–E074, que deu +4 a +5 pontos no E10.5).
3. **K-means:** separa as células em 32 grupos. Cada grupo vira uma "ficha" com o seu centro e a sua fração de células.
4. **Transformer:** recebe as 32 fichas. Pela atenção, cada grupo "olha" os outros e o modelo prevê o novo centro e a nova fração de cada um.
5. **Decodificador:** volta das 48 coordenadas para os 32.285 genes.
6. Repete-se o passo duas vezes (E10.5 → E11.5 → E12.5). Depois vêm os filtros e o sorteio de 1.500 células.

Ponto central: **as três submissões usam o mesmo arquivo de pesos** (checkpoint do E075, seed 53). Só muda o pós-processamento.

## 4. Hemoglobina vaza para células que não são sangue

Problema que motivou os filtros. O decodificador soma um pouco de hemoglobina a todas as células a cada passo (E083). Assim, células de coração passam a parecer sangue. No E10.5 real, as duas medidas coincidem (15% das células são sangue e 15% têm hemoglobina ≥ 5% das leituras). Na 1ª, só 4% são sangue, mas 36% têm hemoglobina alta: 32% das células que não são sangue estão "pintadas". Com o passo maior (γ = 3, sem ajuste), chegava a 64%.

Na tabela, a coluna "nota" mostra o contraste: a 2ª é a mais limpa (0,9%, perto do 0,2% real) e mesmo assim teve a pior nota. Imitar o E10.5 nesse indicador não garante nota no E12.5.

**Pergunta provável:** "≥ 5% de quê?" Fração das contagens da célula que vem dos genes de hemoglobina.

## 5. Mesmo modelo, filtros diferentes

Ler a tabela sem entrar em números:
- **1ª:** passo pequeno nos centros (γ = 1) e um pouco maior nas frações (1,5). Nenhum filtro.
- **2ª:** passo maior (γ = 2), freio forte da hemoglobina, retirada de tecido ao redor, sangue forçado a 15%, zerar valores < 0,3 e ajustes no 2º passo (respeitar a composição prevista; partir da própria célula sorteada).
- **extra:** γ = 1,5, freio médio, retirada de tecido ao redor e zerar valores < 0,3.

## 6. Proporção dos 4 grupos de células

Os quatro grupos são os rótulos oficiais agrupados: coração, sangue, tecido ao redor e ambíguos (tipos de fronteira, que podem ou não entrar no coração depois). Os reais usam o rótulo oficial; os previstos usam um classificador kNN treinado com os rótulos oficiais (94% de acerto nos 4 grupos, em teste).

Leitura: nos dados, o coração cresce (29 → 45 → 49%) e o tecido ao redor cai. A 1ª tem um perfil parecido com o E10.5. A 2ª e a extra têm ~65% de coração por causa da retirada do tecido ao redor. A 2ª tem 15% de sangue porque ele foi forçado; a extra tem 5%, que é o que o modelo gera sozinho.

Reforçar a linha de baixo: pelo protocolo oficial, no E12.5 a maior parte do tecido ao redor foi retirada na coleta. Por isso a 2ª e a extra têm o filtro de retirada (as duas com o mesmo peso, 0,15). O modelo sem filtro (1ª) faz o contrário: 28% de tecido ao redor, mais do que os 21% do E10.5 real.

## 7. A extra ganha no MMD; a 2ª perde no variograma

- **extra − 1ª = +1,73.** O MMD subiu 6,7 pontos (+2,0 no total); os outros componentes ficaram parecidos. O MMD compara a distribuição inteira das células, o componente mais sensível à composição. É coerente com a hipótese da dissecção.
- **2ª − 1ª = −3,84.** O variograma caiu 13,1 (−2,6 no total). No nosso diagnóstico (E088), o variograma pesa sobretudo a fração de genes detectados por célula.

## 8. O nosso teste interno ordenou ao contrário

Dois testes locais, os únicos com resposta (ver slide 2):
- **1 passo (E9.5 → E10.5):** 1ª 58,6; extra 61,7 (E130, mesma receita sem retirar tecido); 2ª 69,5 (com o sangue reponderado para 13%, o máximo possível nesse teste). A 2ª ficava 10,9 pontos à frente da 1ª.
- **2 passos (E8.5 → E9.5 previsto → E10.5):** 1ª 55,1; 2ª 61,6; extra 58,5 (mesma receita sem a retirada de tecido e sem o corte, porque o E10.5 tem tecido ao redor). A 2ª ficava 6,5 pontos à frente.
- **Leaderboard (E12.5):** a ordem inverteu: extra 70,7 > 1ª 68,9 > 2ª 65,1.

Nos dois testes a ordem é 2ª > extra > 1ª; no leaderboard, o inverso para a 2ª.

**Hipótese (overfitting no teste interno):** o γ = 2, o sangue em 15% e o corte de valores pequenos foram escolhidos porque subiam a nota no E10.5. Eles se ajustaram a particularidades do E10.5 que não se repetem no E12.5. Exemplos: o gabarito E10.5 tem ~15% de sangue, e entre E9.5 e E10.5 houve um salto técnico no número de genes detectados por célula (E088, E111), que favorece o corte e o γ = 2.

## 9. O que pode ter faltado: maturação

O que é: depois da competição (E128), tentamos reconstruir um E12.5 "provável" que reproduzisse as notas de 5 arquivos, os 3 nossos e 2 de outros participantes. A reconstrução não fechou: ao deixar um arquivo de fora, ela erra a nota dele por até 19 pontos. Por isso o slide é uma pista, não uma prova.

O que apareceu: o arquivo do participante daniel0 (nota 67,72) muda os genes numa direção que nenhuma das nossas três cobre.
- **Hemoglobina embrionária** (Hbb-y, Hba-x): na previsão dele cai. Nesse período o sangue do embrião troca o tipo de hemoglobina, da embrionária para a adulta. As nossas faziam o contrário e inflavam hemoglobina (slide 4).
- **Divisão celular** (Ccnd2, Top2a, Hmgb1): na dele cai, nas nossas sobe.

Leitura em termos de dados: a previsão dele parece um tecido "mais maduro", e as nossas parecem um embrião "mais novo". Também sobem Meg3, Rian, Apoe, Mdk e Slc1a3 (não estão no slide).

## 10. Para debater

- **Pareceu funcionar:** retirar o tecido ao redor. A extra ganhou +1,73 da 1ª, quase tudo no MMD, a nota que mais sente a composição. "Pareceu" porque a extra também mudou o γ, o freio e o corte, então o efeito não está isolado.
- **Não funcionou:** escolher a receita pelo teste no E10.5. Foi overfitting: a 2ª liderava os dois testes e ficou em último.
- **Em aberto:** como validar uma previsão de E12.5 sem dados do E11.5 nem do E12.5.
- **Perguntas para a turma:** a maturação deveria entrar no modelo como uma tendência fixa? Quanto sangue esperar num coração E12.5 dissecado?
- Se perguntarem: a classificação geral da equipe (soma das 3 tasks) foi 55º lugar, com 183,3 pontos.
