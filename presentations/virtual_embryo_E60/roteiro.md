# Roteiro do apresentador — Virtual Embryo (continuação)

14 slides · duração sugerida 13–16 minutos · continuação da apresentação anterior (não repete o problema nem o pipeline completo).

Em cada slide: o que falar e, quando houver, a pergunta provável da turma com uma resposta curta.

## 1. Desde a última apresentação: +7,7 pontos

A nota do leaderboard vai de 50 a 100: a competição compara as células que prevemos para E10.5 (dia que não temos) com as células reais. 50 é o piso por construção: é a nota de simplesmente copiar E9.5. Maior é melhor.

O gráfico mostra o caminho de 50,6 (apresentação anterior) até 58,2. Os dois primeiros passos são ajustes já feitos (escolher a melhor seed e o β = 0,01). Os três trechos em verde são o tema principal de hoje, o γ. Anunciar os três blocos: como o PCA é feito (e o que se perde sem os marcos), tamanho do Transformer e γ.

## 2. Cada célula vira 32 números em três etapas

1. **Selecionar 512 genes.** Dos 32.285 genes, ficam os 512 que mais variam entre as células; cada um é padronizado (média 0, desvio 1) para que genes muito expressos não dominem.
2. **Semelhança com 256 marcos (512 → 256).** Explicado no slide 3.
3. **PCA (256 → 32).** Explicado no slide 4.

Tudo isso é ajustado com 2.048 células de treino (1.024 de E8.5 e 1.024 de E9.5) e depois aplicado às demais. Nessas 32 coordenadas, o K-means divide as células em 32 grupos, os mesmos nos dois dias. O Transformer recebe os grupos e prevê, para cada um, o novo centro e a nova fração de células. No fim, um decodificador linear volta das 32 coordenadas para os 32.285 genes.

**Pergunta provável:** "por que só 2.048 células?" São as células de treino; as demais ficam separadas para validação e para gerar a previsão.

## 3. Etapa 2: semelhança com 256 células-marco

Ponto central: o passo 512 → 256 **não corta genes nem tira média deles**. Ele troca o tipo de coordenada:

- sorteamos 256 das células de treino (de E8.5 e E9.5) como "marcos";
- para cada célula, calculamos a semelhança com cada marco: `e^(−0,002 · distância²)`, com a distância medida nos 512 genes padronizados;
- perto de um marco a semelhança é ≈ 1; longe, ≈ 0. O 0,002 é fixo e controla o alcance: a partir de que distância a semelhança cai para perto de zero.

Assim cada célula passa a ser descrita por "com quais células de referência ela se parece", e não por uma combinação linear de genes. O método se chama Nyström. O desenho é um esquema 2D com valores didáticos.

**Pergunta provável:** "mudar o sorteio dos marcos muda a nota?" Não medimos isso; o sorteio é fixo (mesma seed) em todos os testes.

## 4. Por que duas etapas, e não só um PCA?

- **PCA comum:** só encontra eixos retos. Se as células seguem uma trajetória curva, ela fica achatada e populações diferentes podem se sobrepor.
- **PCA não linear exato (kernel PCA):** segue as curvas, mas compara cada célula com todas as outras. É caro e cresce com o número de células.
- **Marcos + PCA (o que usamos):** aproxima o PCA não linear comparando só com 256 marcos. Depois o PCA comprime as 256 semelhanças nos 32 eixos que mais variam.

Por que 32: numa grade de 16/32/64 dimensões × 16/32/64 grupos, 32 × 32 foi o melhor equilíbrio no teste interno.

Atualização, para dizer abertamente: isso era uma suposição até testarmos. O próximo slide mostra o teste com PCA comum no leaderboard.

## 5. Sem os marcos, o leaderboard cai 4 a 6 pontos

Teste feito depois: trocar marcos + PCA por PCA comum (sem o Nyström), tudo o mais igual (seed 43, β = 0,01). Dois pares:

- **γ = 1 para todos:** 55,21 (marcos + PCA) → 50,83 (só PCA, E062): −4,4.
- **γ = 2 com perfil por grupo (melhor receita):** 58,23 (E060) → 52,57 (só PCA, E061): −5,7.

A perda aparece nas quatro notas e é maior no MMD (distribuição inteira): −7,5 e −9,7. No E061 não basta trocar o codificador: toda a cadeia foi refeita no espaço do PCA comum (24 modelos retreinados e o perfil γ recalculado), então a comparação é justa para o PCA comum. Dizer só PCA = 50,83 está perto do piso de 50 (copiar E9.5).

**Pergunta provável:** "é ruído de seed?" Os dois pares usam a mesma seed e a diferença (4 a 6 pontos) é maior que a variação entre seeds da mesma rede (~1,2). Só testamos a seed 43; o sentido é consistente nos dois pares e nas quatro notas.

## 6. A arquitetura atual continua sendo a melhor

Testamos Transformers menores e um maior que o atual, mantendo todo o resto igual. Para cada arquitetura treinamos 10 seeds e enviamos a de menor erro de validação. Na tabela:

- **Atual:** 2 camadas, largura 64, 77,5 mil parâmetros → 55,21 (γ = 1) e 57,30 (γ = 2).
- **Mais estreita:** 2 camadas, largura 32, 22,4 mil → 51,41.
- **Mais estreita e rasa:** 1 camada, largura 32, 13,9 mil → 52,96 e 53,22.
- **Maior:** 4 camadas, largura 128, 551 mil → 47,03.

"Largura" é o tamanho do vetor com que o Transformer representa cada grupo. "—" = não enviado.

**Pergunta provável:** "isso não é ruído entre seeds?" Seeds diferentes da mesma rede variam até ~1,2 ponto; as perdas aqui são de 2 a 8 pontos. No nosso teste interno (prever E9.5 a partir de E8.5), as redes estreitas ganhavam; na competição, perderam. É um primeiro sinal de que o teste interno não serve para escolher modelo.

## 7. γ estica ou encurta o passo que o modelo prevê

Para cada grupo, Δ é o deslocamento do centro previsto pelo Transformer, nas 32 coordenadas. O centro final é `E9.5 + γ · Δ`. A mudança prevista na fração de células de cada grupo também é multiplicada por γ, e as frações voltam a somar 100%. O espalhamento das células dentro do grupo não muda. Com γ = 1, o resultado é exatamente o modelo original.

**Pergunta provável:** "por que não treinar o modelo já com o passo certo, em vez de multiplicar depois?" Só existe um passo de treino (E8.5 → E9.5). O tamanho do passo seguinte não está nos dados, então não há como aprendê-lo.

## 8. γ único para todos os grupos: o melhor valor é 2

Mesmo modelo treinado (seed 43), β = 0,01; só o γ muda: 55,21 / 56,81 / 57,07 / 57,30 / 56,15 para γ = 1 / 1,25 / 1,5 / 2 / 2,5. O ganho vem principalmente do MMD (distribuição inteira mais parecida); a direção cai um pouco. Em 2,5, tudo recua. γ = 3 não foi testado.

A nota total é 25% DE (acertar os genes que mais mudam) + 25% direção (genes sobem/descem no sentido certo) + 30% MMD (distribuição inteira) + 20% variograma (genes variando juntos).

Em outra seed (53), γ = 2 também ganhou: 54,01 → 56,53 (+2,5; na seed 43 foi +2,1).

**Pergunta provável:** "a diferença entre γ = 1,5 e 2 é só 0,23; isso é real?" Como o modelo é o mesmo e só o γ muda, o ruído relevante é o de reenviar o mesmo arquivo, ≈ 0,04. Mas o pico entre 1,5 e 2 é estreito; o importante é que γ > 1 ajuda claramente.

## 9. O nosso teste interno não consegue escolher γ

No teste interno (prever E9.5 a partir de E8.5, com células separadas), o melhor γ é ≈ 0,4: no passo que o modelo já viu no treino, ele anda um pouco demais. No leaderboard (E10.5), o melhor γ é 2: no passo que nunca viu, ele anda de menos.

Hipótese: o ritmo do desenvolvimento acelera de um dia para o outro (os intervalos são iguais, um dia cada, mas a mudança de E9.5 para E10.5 parece maior). Não temos E10.5 para confirmar; a única evidência é a nota. Consequência: γ só pode ser escolhido pela nota do leaderboard.

**Pergunta provável:** "então você está ajustando ao leaderboard?" Sim, e é uma limitação real: o leaderboard avalia E10.5, mas a avaliação final é em outro dia. Por isso γ > 1 confirmado em duas seeds é mais confiável que o valor exato de γ.

## 10. γ por grupo (1): esticar quem segue reto

Ideia: cada um dos 32 grupos recebe o seu γ. Como os grupos são os mesmos em E8.5 e E9.5, cada grupo tem um caminho observado (para onde o centro andou de E8.5 para E9.5) e uma previsão (para onde o modelo diz que ele vai depois).

- se a previsão **continua reta** em relação ao caminho, o grupo parece seguir um processo contínuo de desenvolvimento: confiamos mais e esticamos (× 1,5);
- curva de 90°: × 1; se **volta para trás**: × 0,5.

O multiplicador incide sobre γ = 1,25, o melhor γ único conhecido naquele momento (feito antes de testarmos γ = 2). A regra foi fixada antes de ver a nota.

Resultado: 56,79 contra 56,81, um empate. Motivo: quase todos os grupos seguiam quase reto, então o γ ficou praticamente igual para todos.

## 11. γ por grupo (2): primeiro, aplicar direto

Passo 1: no teste interno, medimos para cada grupo qual γ acerta melhor E9.5. Passo 2: usamos esse γ diretamente, reescalado para média 1,25. Nos grupos em vermelho, onde o modelo exagerava no teste interno, o γ ficou menor que a média (encolhido); nos verdes, maior. Os grupos cinza têm poucas células para medir e ficam na média.

Resultado: 56,02, pior que γ = 1,25 para todos (56,81), nas quatro notas. Mais uma vez o teste interno apontou na direção errada.

Os grupos estão na mesma ordem do próximo slide, para comparar.

## 12. γ por grupo (2): depois, inverter

Como aplicar direto piorou tudo, testamos o contrário (passo 3): γ do grupo proporcional a 1 / (melhor γ interno). Com média 1,25, deu 56,97 (melhor que 56,81). O passo 4 é o mesmo perfil com média 2: 58,23, contra 57,30 de γ = 2 para todos.

No gráfico (passo 4), o perfil virou de cabeça para baixo: os grupos em que o modelo mais exagerava no teste interno agora são os mais esticados (até 3,48). Leitura: os grupos que parecem instáveis entre E8.5 e E9.5 são justamente os que mais mudam depois. Esses mesmos grupos são aqueles em que seeds diferentes mais discordam.

Dizer abertamente: a inversão foi decidida depois de ver o passo 2 falhar. Não era a hipótese original.

## 13. A ideia 2 melhora o total e as quatro notas

Ganho do γ por grupo sobre γ = 2 para todos, no mesmo modelo treinado: total +0,93; DE +0,46; direção +1,30; MMD +0,78; variograma +1,30.

**Pergunta provável:** "+0,93 é maior que o ruído?" Como o modelo é o mesmo nas duas colunas, o ruído de reenvio é ≈ 0,04, bem menor. Mas a ideia surgiu depois do resultado e só foi testada na seed 43: é promissora, não comprovada.

## 14. O que fica desta rodada

- **Sólido:** o modelo prevê mudança de menos; γ = 2 ganhou +2,1 e +2,5 em duas seeds.
- **Sólido:** marcos + PCA (Nyström) vale a pena: sem ele (só PCA), −4 a −6 pontos no leaderboard, nas quatro notas.
- **Sólido:** a arquitetura atual fica; redes menores e a maior perderam de 2 a 8 pontos.
- **Em aberto:** γ por grupo (+0,93), porque a ideia surgiu depois do resultado e foi testada em uma seed só.

Limitação geral: γ foi escolhido pela nota do leaderboard (E10.5), e a avaliação final é em outro dia.

Próximo passo: repetir o γ por grupo na seed 53. Se não repetir, fica o γ = 2 para todos.
