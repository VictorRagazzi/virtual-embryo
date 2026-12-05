# Roteiro do apresentador — Virtual Embryo / E32

15 slides · duração sugerida 15–20 minutos · português brasileiro.

## 1. Virtual Embryo: previsão temporal de expressão gênica

Apresente o problema da Task 1. Cada estágio corresponde a células dissociadas de embriões distintos; não se rastreia uma célula ao longo dos dias. O desenvolvimento usa E8.5→E9.5 em partições reservadas; a candidata extrapola E9.5→E10.5. E10.5 é validação oculta da competição, e E12.5 é o alvo final do desafio, fora do recorte desta apresentação. E32 é a melhor candidata pelo total informado desta sequência, não uma garantia de generalização.

Fonte resumida: Fontes: SPEC; E32 config final; scores informados.

## 2. Cada linha é uma célula; cada coluna, um gene

As dimensões e a densidade efetiva vêm da auditoria M0. Os zeros são entradas exatamente nulas, incluindo zeros armazenados explicitamente. E8.5 tem 87,9332% de zeros e E9.5 87,7788%. O desenho é uma matriz didática, não amostra medida. Os zeros não provam ausência biológica do gene: são zeros da medição. Os genes têm mesma ordem entre estágios. O modelo interno usa 512 genes selecionados por variância, mas reconstrói todos os 32.285.

Fonte resumida: Fonte: docs/M0_AUDIT.json · desenho ilustrativo.

## 3. O E32 transforma células em resumos populacionais

O agrupamento e a representação são comuns aos dois estágios de treino. A rede vê 32 tokens, um por grupo, contendo proporção, centro, dispersão e indicador de vazio, além do embedding do ID do grupo. A geração seleciona células segundo as proporções previstas, sem reposição; desloca e escala os desvios latentes em torno dos centros. Grupos sem células-fonte são excluídos da amostragem e as massas renormalizadas. A correção E32 altera o caminho de reconstrução em zeros; não é uma etapa que treina outra rede. Este caminho usa Nyström/PCA, não o scGPT histórico.

Fonte resumida: Fontes: nonlinear_pca.py; run_e029_grouped_official.py; run_e031_selective_activation.py.

## 4. Comprimir preserva padrões, mas perde informação

PCA não linear é a abreviação do kernel RBF aproximado por Nyström, seguido de PCA. A seleção de 512 genes, média e escala são ajustadas com 1.024 células de treino por estágio. O decoder resolve regressão linear com penalização ridge e intercepto não penalizado, e limita a reconstrução a valores não negativos. Não é um autoencoder. O resíduo de expressão é calculado pela diferença da expressão real e da expressão reconstruída da referência; não afirmamos que ele seja salvo separadamente em arquivo. Os valores do exemplo são didáticos.

Fonte resumida: Fontes: E32 config; ApproximateKernelPCA · exemplo ilustrativo.

## 5. Os grupos compartilham um mesmo mapa latente

O K-means usa seed 42, n_init=5 e batch_size=512. É ajustado somente nas células de treino dos dois estágios, não no alvo reservado. Os centros do agrupador definem a atribuição; os centros populacionais por estágio são recalculados pela média das células daquele grupo naquele estágio. O esquema bidimensional não é UMAP nem projeção dos dados reais. Cores codificam grupos, enquanto formas distinguem estágios. O mesmo ID não implica correspondência célula-a-célula.

Fonte resumida: Fonte: E29/E32 implementação e config · visualização 2D esquemática.

## 6. Uma ficha por grupo resume a população

Os tokens têm 66 atributos: uma proporção, 32 médias, 32 dispersões e um indicador de vazio. As proporções somam um. Grupos vazios têm contagem zero e centro/dispersão zero; a perda nos centros e dispersões observa somente grupos presentes no alvo. A geração reutiliza desvios de células reais em relação ao centro e escala pela razão das dispersões, limitada ao intervalo 0–3. Esse desvio individual no espaço latente é diferente do resíduo no espaço de expressão mostrado no slide 4. Não confundir dispersão, desvio e erro de reconstrução.

Fonte resumida: Fontes: group_state; generate; E29/E32 K32.

## 7. Small foi a rede escolhida para a candidata E32

Small e medium reutilizam checkpoints E29, e o E32 também compara o baseline group_delta. Big é large no código e não foi utilizado no ramo E32. O checkpoint small selecionado tem índice de época 246 e loss de validação 0,00613003084436059. A arquitetura é TransformerEncoder com GELU, dropout 0,05 e embedding de grupo; não um modelo de linguagem. E29 usa AdamW, learning rate 0,001, weight decay 1e-4, até 250 épocas, patience 25. A loss é soma de erros quadráticos médios nas três saídas. Mais capacidade não garante melhor avaliação; E28 testou células individuais, não o mesmo desenho agrupado de E29. Históricos reais completos estão em data/historicos_E29.csv.

Fonte resumida: Fontes: E29 metrics/config/history; E32 checkpoints; ARCHITECTURES.

## 8. O E32 aprende mudanças nos centros dos grupos

A classe PopulationTransformer em temporal.py tem saída direta de centro, enquanto GroupTransitionTransformer em nonlinear_pca.py aplica o delta aprendido ao centro de entrada. A comparação acima explica duas parametrizações, não apresenta um experimento controlado entre elas. O baseline group_delta usa centro_fonte + (centro_E9.5_treino − centro_E8.5_treino), e ajusta dispersão de modo semelhante. Na avaliação local usa proporções do treino E9.5; na extrapolação final extrapola proporções a partir da diferença entre estágios. O delta do Transformer não é esse cálculo fixo. Os estágios não possuem pares celulares.

Fonte resumida: Fontes: temporal.py; GroupTransitionTransformer; baseline E29.

## 9. O resíduo recupera detalhes da referência

A referência é o vizinho latente mais próximo dentro das células-fonte selecionadas pela geração. Ela não é uma célula-alvo emparelhada. A fórmula é equivalente a expressão_referência + decoder(previsto) − decoder(referência), limitada a zero. As porcentagens do decoder cru e da referência selecionada vêm da auditoria V003 registrada em EXPERIMENTS, não de novo ajuste nesta tarefa; seus artefatos de auditoria não estão presentes na árvore atual e não foram regenerados. O 59,805698% foi confirmado por contagem do arquivo small_decoder.h5ad. O E32 trata o suporte zero de forma diferente da correção E29; a saída é renormalizada para log1p(CP10k).

Fonte resumida: Fontes: decode_variants; EXPERIMENTS V003 · auditoria registrada.

## 10. β = 0,20 reduz a intensidade da nova ativação

A confirmação de beta vem do config final, não do default. A máscara de suporte usa any(expressão>0) no grupo de treino E9.5 ao qual pertence a referência mais próxima. Um grupo vazio não tem suporte. Os limiares de prevalência 0,10/0,05, expressed_scale 0,25 e limite 256 pertencem ao ramo E31; embora presentes no config compartilhado, não controlam a saída do ramo zero-change-scales. Se o gene zero tem delta negativo, máximo(delta,0)=0. Um delta positivo multiplicado por beta positivo continua positivo; beta 0,10 e 0,20 produzem os mesmos zeros. Os exemplos são anteriores à renormalização final, que pode mudar as amplitudes.

Fonte resumida: Fontes: config final E32; decode_zero_weighted_change; group_support.

## 11. O E32 recuperou parte da esparsidade perdida

As contagens foram recalculadas nesta tarefa, sem treino, a partir dos arquivos derivados salvos. Os heatmaps mostram as primeiras 32 linhas e 160 genes igualmente espaçados na ordem oficial; mesma seleção de genes e mesma escala nas três matrizes. As linhas não representam pares celulares. A referência E8.5 aqui é reference.h5ad, não exatamente o conjunto de vizinhos selecionados do slide 9; por isso sua porcentagem pode diferir. A comparação E29/E32 usa as mesmas condições locais do ramo E32 e o modelo small. Beta 0,10 e 0,20 têm exatamente 73,323053% de zeros. O alvo reservado E9.5 está separado da referência E8.5 e não determina a máscara de suporte. Dados brutos da figura estão em heatmaps.csv e zeros_contagem_exata.csv.

Fonte resumida: Fontes: arquivos locais E29 reference/target e E32 small · contagem exata.

## 12. E33 e E34 refizeram representação e treinamento

A grade testa componentes em {16,32,64} e K em {16,32,64}, com group_delta, small e medium. Ela não modifica apenas beta. E33 inclui nove estágios externos permitidos E6.5–E8.5, com até 512 células por arquivo, e a transição oficial. E34 usa --official-only no mesmo script. EXPERIMENTS registra nove execuções E34, mas somente PCA32/K16 e PCA32/K32 têm métricas e scorer presentes; sete posições são resultado não disponível e permanecem n/d. O small E34 PCA32/K32 obteve DE 0,5323, direção 0,4296, MMD 0,01852 e variograma 0,000934: melhora em algumas métricas locais frente ao E32, portanto não se deve afirmar queda local uniforme. Os scores informados do site são mostrados separadamente. Não atribuímos causalidade definitiva à diferença entre versões.

Fonte resumida: Fontes: configs e veckit E33/E34 · n/d = artefato não disponível.

## 13. O E32 recuperou variograma e manteve o MMD

Os resultados vêm dos arquivos veckit da execução E32, inclusive seu controle decoder E29, evitando misturar números de execuções com normalização diferente. O baseline group_delta beta0,20 está no terceiro conjunto de barras. O gate exigia ao menos 85% de retenção de DE e 90% de direção em todos os três modelos, MMD no máximo 10% pior, variograma ao menos 20% melhor, 95% de células únicas e contrato válido. A direção do group_delta reteve 87,8%, abaixo dos 90%; por isso nenhum beta passou o gate comum. Todos os nove arquivos E32 tiveram 512 perfis únicos e contrato válido. A perda de treinamento do checkpoint não é uma dessas métricas. A avaliação usa o mesmo par de estágios da supervisão, com células separadas, e não demonstra generalização temporal para E10.5.

Fonte resumida: Fontes: E32 veckit_small_decoder/zero_0.2 e group_delta_zero_0.2.

## 14. O E32 teve o melhor total informado desta sequência

Separe a escala de score do site da escala de erro local. E32 teve componentes 45,5/54,9/56,1/43,1 e total ponderado 50,55. O baseline copy-last 50,0 é informado pela documentação. O ganho de 0,55 ponto não tem intervalo de confiança nem confirmação entre sementes. E29/E30 usam small, E31 tem variante não identificada; E33/E34 têm scores na apresentação histórica e configs finais existentes, mas não há exportação original que ligue inequivocamente cada score ao arquivo submetido. E32 tem 1.500 células, enquanto as candidatas anteriores citadas têm 2.500; isso limita uma comparação estritamente controlada. A candidata E32 foi gerada por pedido explícito apesar do gate comum reprovado. Não inferir propriedades do alvo oculto a partir dos scores.

Fonte resumida: Fontes: EXPERIMENTS E29–E32; apresentação histórica E33/E34; E32 metrics final.

## 15. A melhor versão observada equilibrou mudança e suporte

Conclua com o que foi sustentado e suas limitações. O sistema gera distribuições de células sintéticas, não uma célula média. E32 equilibra o caminho de reconstrução com uma regra de suporte e intensidade nos genes zero. O melhor total informado não estabelece superioridade estatística ou melhor desempenho em todos os componentes. As tentativas E33/E34 mudam várias etapas e seus resultados não isolam a causa da queda de score informado. Próximos passos são recomendações, não execuções realizadas nesta tarefa. Não houve novos treinamentos, scorer, downloads de dados ou alterações de .h5ad originais.

Fonte resumida: Fontes: E32 config/metrics e registros E29–E34 · síntese dos resultados.

## Pendências de evidência

- Sete posições E34 não têm artefatos locais.
- Scores do site são informados, sem exportação original; variante E31 não identificada.
- Auditoria do decoder cru/âncoras é registrada em V003; artefatos dessa auditoria não estão disponíveis na árvore atual.
- Ausência de evidência de estabilidade em múltiplas sementes ou significância do ganho final.
