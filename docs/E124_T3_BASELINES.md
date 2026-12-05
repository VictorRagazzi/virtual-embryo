# E124 — Task 3: baselines e modelo do efeito de experimento no quadro local do Gata4

Desenho escrito antes de rodar (2026-11-19). Aprovado pelo responsável na mesma data. Sem rede neural.

## Pergunta

Quanto da nota vem de cada parte do Δ, num cenário que imita o teste?

- composição/recorte;
- desvio dentro do estado (viés de medição);
- efeito específico do gene no mesoderma.

Cenário que imita o teste: mesma série (lâmina M164), efeito do gene desconhecido. A réplica 1 do Gata4 (D024) é a "fonte"; a réplica 2 (D025) é o gabarito; o WT é o D018. É a configuração que reproduz o piso oficial (E120).

## Construção das previsões

Toda previsão parte de células reais. Clusterização como no E123: PCA 30 + MiniBatchKMeans K = 32, seed 0, ajustada **sem a réplica 2**; a linhagem vem do rótulo majoritário do WT. n = 7.000 células por previsão (limite oficial 1.000–7.449). Sorteios com seeds 42/43/44. Expressão final ≥ 0, `float32`.

- **Composição "rep1":** sorteio de células WT com peso por cluster pK1_k / pW_k. Clusters com < 20 células WT e ≥ 20 na rep1 (só KO) recebem células reais da rep1, na proporção da rep1.
- **Desvio por cluster:** soma-se `d_k` às células do cluster k.

| Braço | Composição | Desvio somado | Papel |
|---|---|---|---|
| B0 | WT | nenhum | piso |
| B1 | sorteio direto da rep1 | — | teto prático: mesmo gene e mesma série |
| B3c | rep1 | nenhum | só recorte/composição |
| B3w | WT | d_k da rep1 em todos os clusters | só viés dentro do estado (inclui o efeito do Gata4 no mesoderma) |
| B3 | rep1 | d_k da rep1 em todos os clusters | cópia por estado (inclui o efeito do Gata4) |
| B2 | rep1 fora do mesoderma; nos clusters `meso_card`/`meso_outro`, a proporção do WT reescalada para a massa total que esses clusters têm na rep1 | `nao_meso`: d_k da rep1. Demais clusters: `d̂_k` do modelo de ganho | **cenário da β-catenina**: não usa nada do Gata4 dentro do mesoderma, exceto a massa total |
| B2c | igual a B2 | `nao_meso`: d_k; demais: c (vetor comum global do E123) | controle do modelo de ganho |

## Modelo de ganho

Por gene g, ajustado só nos clusters `nao_meso` compartilhados da rep1, por mínimos quadrados ponderados (peso = células da rep1):

`d_kg ≈ a_g + b_g · μW_kg`

com ridge λ = 1 sobre (a_g, b_g − b̄), onde b̄ é a inclinação comum de todos os genes. Também se registra o FE de `d̂_k` contra os d_k reais da rep1 nos clusters `meso_card`, para comparar com o FE 0,06 do vetor global no E123.

Variante B2x: o mesmo ajuste usando também os clusters `excl` (42% das células); fica registrada.

## Placar

Métricas oficiais (`common.core_metrics`) e pesos do site (DES 30, DCS 25, PSS 25 com |log β|, MMD 12, variograma 8), âncoras publicadas do Gata4. É o mesmo cálculo do E120 (`metrics_panel`, `total_score`). Reporta-se média ± dp em 3 sorteios.

## Critérios (declarados antes)

- **Sanidade:** B0 entre 48 e 52.
- O viés por estado vale muito se **B2 ≥ B0 + 10**.
- O viés sozinho rende a maior parte da nota se **B2 ≥ B1 − 15**.
- O modelo de ganho ajuda se **B2 > B2c** e FE(meso_card) > 0,06.

## Decisões decorrentes

- B3c × B3w mostram se recorte ou viés de medição domina. Isso decide se o Δ_comum ainda vale numa rodada diferente com o mesmo protocolo.
- B2 vira o baseline da submissão "mesma rodada". O Transformer (E125) tem de superá-lo.

## Artefatos

`outputs/t3/E124/{results.json,summary.md,run.log}`. Comando: `uv run --no-sync python -m src.scripts.run_e124_t3_baselines --seed 0`.

## Emenda (2026-11-19, antes da rodada completa)

Na revisão do código vi que os pesos do ridge são contagens de células (~10³ por cluster). Assim, λ = 1 não regulariza: o modelo de ganho vira um ajuste de 2 parâmetros por gene em 6–8 clusters, e o teste rápido deu FE = −1,1 no `meso_card`. A rodada declarada (λ = 1) fica mantida. Acrescenta-se uma segunda rodada idêntica com `--lam 1300` (≈ peso médio de um cluster, ou seja, prior com força de 1 cluster), em `outputs/t3/E124_lam1300/`. Ela só altera B2 e B2x. A escolha entre as duas é pelo FE no `meso_card` (diagnóstico interno, sem o gabarito), não pela nota.
