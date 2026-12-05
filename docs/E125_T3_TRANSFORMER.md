# E125 — Task 3: cadeia da Task 1 (redução + K-means + Transformer de delta + decodificador + filtros) no quadro local do Gata4

Desenho escrito antes de rodar (2026-11-19). Aprovado pelo responsável na mesma data.

## Pergunta

A cadeia da Task 1, adaptada para WT → KO, supera os baselines por regra do E124?

- Cenário β-catenina: **B2x = 69,66**.
- Só composição: **B3c = 71,85**.
- Cópia por estado: **B3 = 74,83**.

## Adaptação (entrada → saída)

- **Redução:** StandardScaler + PCA 30, seed 0. Troca o AE da Task 1 por um encoder linear para que o delta latente volte aos genes de forma exata (`Δgene = Δz · components · scale`). O E115 mostrou que o decodificador não linear perde o sinal.
- **Agrupamento:** MiniBatchKMeans K = 32, ajustado em WT E8.75 + Gata4 rep1 + WT E9.5 + Mab21l2. **A rep2 fica fora** (é o gabarito).
- **Entrada do Transformer:** os 32 tokens de grupo de uma amostra ("bag") de células WT (`group_state` do E029: proporção, centro, dispersão, vazio), mais um **embedding de condição** somado a todos os tokens:
  - 0 = sem KO (WT → WT);
  - 1 = série M164/E8.75 (Gata4);
  - 2 = série M125/E9.5 (Mab21l2).
- **Saída:** proporção por grupo + centro latente por grupo + dispersão (como na Task 1). Perda: `state_loss` do E029.
- **Classe nova:** `ConditionedGroupTransitionTransformer` em `nonlinear_pca.py`, que estende `GroupTransitionTransformer` sem alterá-la. Arquitetura `small`, model seeds 53/54/55.
- **Pares de treino:** bags de 2.048 células, sorteadas de forma independente na fonte e no alvo.
  - WT875 → rep1 (condição 1): 64 de treino + 8 de validação;
  - WT95 → Mab21l2 (condição 2): 64 + 8;
  - WT875 → WT875 e WT95 → WT95 (condição 0, bags disjuntas): 32 + 4 cada.
  - Ablação: o mesmo modelo **sem os pares do Mab21l2** (`noMab`).
- **Previsão para o gabarito:** entrada = todas as células do WT875, condição 1.

## Decodificador (células reais)

As contagens por grupo vêm da proporção prevista, com arredondamento pelo maior resto (n = 7.000). Para cada grupo k:

- se há ≥ 20 células WT, sorteiam-se células WT do grupo e soma-se `γ·Δgene_k`, onde `Δgene_k = (ẑ_k − z_k^WT) · components · scale`;
- senão (grupo só do KO), sorteiam-se células reais da rep1, sem deslocamento.

Na produção, essas células virão do Gata4. Depois: `max(·, 0)`, `float32`.

## Braços (cada um com 3 model seeds × sorteio 42)

| Braço | Proporção | Deslocamento |
|---|---|---|
| T_comp | do modelo | nenhum |
| T_full γ ∈ {0,25; 0,5; 1} | do modelo | γ·Δgene_k em todos os grupos |
| **T_mask** (cenário β-catenina) | do modelo fora do mesoderma; nos grupos `meso_card`/`meso_outro`, a proporção relativa do WT reescalada para a massa total prevista pelo modelo | grupos não meso: γ*·Δgene_k; grupos meso: `d̂_k` do modelo de ganho do E124 (λ 1300, ajustado em `nao_meso` + `excl` da rep1) |
| T_comp_noMab, T_mask_noMab | idem, modelo sem Mab21l2 | idem |

γ* = o melhor γ de T_full **na validação interna** (perda de estado nos pares de validação WT875 → rep1, decodificada para os genes). **Não** é escolhido pela nota da rep2. A rep2 não entra em nenhuma escolha.

## Placar e critérios (declarados antes)

Mesmo do E124: métricas e pesos oficiais, âncoras do Gata4, rep2 inteira como gabarito, WT875 inteiro como referência.

- O Transformer acrescenta algo no cenário β-catenina se **T_mask ≥ B2x + 1 (70,66)**.
- A cabeça de composição funciona se **T_comp ≥ B3c − 1 (70,85)**.
- O Mab21l2 ajuda se T_mask > T_mask_noMab por mais de 1 dp entre seeds.
- Estabilidade: dp entre model seeds ≤ 1,5.

**Expectativa honesta:** com uma única transição WT → KO na condição 1, o modelo tende a reproduzir a rep1, ficando perto de B3c/B3. Se T_mask não superar B2x, a submissão "mesma série" usa B2x (regra) e o Transformer fica registrado como sem ganho.

## Artefatos

`outputs/t3/E125/{results.json,summary.md,run.log,checkpoints}`. Comando: `uv run --no-sync python -m src.scripts.run_e125_t3_transformer --seed 0`.
