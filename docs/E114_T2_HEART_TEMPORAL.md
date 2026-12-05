# E114 — Task 2 coração: validação temporal honesta (E8.25…E9.5 → E10.5) com âncoras oficiais

Especificação do agente principal (Opus), 2026-11-13. Implementação: Antigravity (Gemini 4 Hydrogen),
por pedido do responsável. Revisão e execução completa: agente principal.

## Por que

O E113 avaliou na própria transição de treino. Agora há todos os estágios do coração:

| estágio | arquivo | células | papel no E114 |
|---|---|---|---|
| E8.25 | `data/T2/E8.25_late.h5ad` | 58.716 | treino |
| E8.5 | `data/T2/E8.5.h5ad` | 23.710 | treino |
| E8.75 | `data/T2/E8.75.h5ad` | 24.826 | treino |
| E9.5 | `data/T2/E9.5.h5ad` | 53.742 | treino **e** fonte da geração |
| E10.5 | `data/T2/E10.5.h5ad` | 167.864 | **só alvo** (nunca entra no treino, na normalização, no encoder, no K-means nem na escala) |

Mesmos 500 genes na mesma ordem em todos (verificado). Prever E10.5 a partir de E9.5 (1 dia) é o
análogo honesto do teste oficial (E10.5 → E12.5) e é exatamente o quadro oficial `T2:heart:val_extrap`
(referência = E9.5, alvo = E10.5). Por isso o placar usa as **âncoras oficiais** desse quadro.

Atenção: o tamanho do tecido (rms) não cresce monotonicamente (E8.25 354, E8.5 255, E8.75 217,
E9.5 335, E10.5 441), provavelmente por diferenças de dissecção. A escala extrapolada é um palpite.

## Código

Novo script `src/scripts/run_e114_t2_heart_temporal.py`. **Reaproveite** o que já existe em
`src/scripts/run_e113_t2_heart_v0.py` (importe `compute_rms`, `inherit_positions`, `_load_t2_stage`,
`_save_t2_h5ad`, `_build_pairs`, `TASK2_BLOCKS`, `score_replicate_skills`, `summarize_arm_replicates`
etc.; se precisar generalizar uma função de lá, faça com parâmetro opcional sem mudar o comportamento
padrão). Leia o E113 inteiro antes. Também valem `fit_multi`, `group_support_of`, `rollout_step`
(com `return_selected=True`) de `run_e075_rollout_e125.py`.

## Desenho

1. **Partição de treino** (seed 0), em cada um dos 4 estágios de treino: 90% treino / 10% validação.
2. **Normalização** (média/desvio por gene): só nas células de treino dos 4 estágios.
3. **Autoencoder** igual ao E113 (latente 48, hidden 256, 200 épocas, seed 42), `fit_embedding` em
   40.000 células = 10.000 de cada estágio de treino (seed 42); `fit_decoder` nas células de treino dos
   4 estágios.
4. **K-means** K = 32 (seed 42) nas mesmas 40.000 células.
5. **Transformer** small (model_seed 53), mesmos hiperparâmetros do E113. Três transições:
   E8.25→E8.5, E8.5→E8.75, E8.75→E9.5. Para cada transição, 8 pares de treino (1.024 → 1.024) e 2 de
   validação (256 → 256, das partições de validação). Loss = média de todos os pares (`fit_multi`).
6. **Alvo e referência do placar** (como o placar oficial, 10%): alvo = 16.786 células de E10.5
   (seed 0); referência = 5.374 células de E9.5 (seed 0). Grave os dois `.h5ad` com `obs["celltype"]`
   e `obsm["spatial_3D"]`.
7. **Escala extrapolada** `s_fit`: regressão linear de log(rms) contra o estágio (8,25; 8,5; 8,75; 9,5)
   nos 4 estágios de treino; `s_fit = exp(inclinação · 1,0)`. Salve inclinação, intercepto e `s_fit`.
   Não use o rms do E10.5 para nada além de reportar `s_oracle = rms(E10.5)/rms(E9.5)` como diagnóstico.
8. **Geração**: fonte = E9.5 inteiro; `n_out = 16.786`; seeds 42/43/44; β = 0.
9. **Braços** (3 réplicas cada):
   - `B0_copy`: 16.786 células de E9.5 sorteadas uniformemente, xyz como está (= piso oficial).
   - `B1_copy_sfit`: B0 com xyz centrado × `s_fit`.
   - `M_g1_s1`: modelo γ = 1, xyz herdado sem escala.
   - `M_g1_sfit`: modelo γ = 1, xyz herdado × `s_fit`.
   - `M_g2_sfit`: modelo γ = 2, xyz herdado × `s_fit`.
   - `C_ceiling`: 16.786 células de E10.5 **disjuntas** do alvo.
10. **Placar**: `veckit.score("T2", input, target, reference, setting="heart", seed=0)`.
    - **Principal — âncoras oficiais `T2:heart:val_extrap`** (piso, teto):
      `de_score` (0, 0,942); `de_direction` (0, 0,9915); `mmd_u` (0,02455, 0,00011);
      `variogram` (0,031712, 0,000696); `d2_shape` (0,00933, 0,00342); `occupancy_dice` (0,7747, 0,9465);
      `scale_log_ratio` (0,268, 0,0074) em valor absoluto; `neighborhood_mmd` (0,07184, 0,0004).
      Skill com `common.core_metrics.skill`, pesos oficiais (4 blocos de 25%).
    - Secundário: piso/teto locais (B0 e C), como no E113.
    - Grave também as métricas extras que o `veckit` devolve (`count_log_ratio`, `energy_distance` etc.).

## Critérios declarados antes de rodar

1. **Sanidade das âncoras**: `B0_copy` com âncoras oficiais entre 47 e 53 no total.
2. **Modelo agrega sobre copiar no tempo**: `M_g1_sfit` ≥ `B1_copy_sfit` + 2,0 (âncoras oficiais).
3. γ = 2 e escala: só reportar (nenhuma escolha de produção neste experimento).

## Entregáveis

- Script com um comando (`uv run --no-sync python -m src.scripts.run_e114_t2_heart_temporal`),
  opção `--quick` (tamanhos pequenos, 1 réplica, poucas épocas) para teste rápido.
- `tests/test_e114_t2_temporal.py`: testes rápidos sem ler `data/` (regressão de escala em dados
  sintéticos; skill com âncoras oficiais: valor = piso → 50, valor = teto → 100; E10.5 fora do treino,
  testando a função que monta os estágios de treino).
- `outputs/t2/E114/config.json`, `results.json`, `summary.md`.

## Restrições

- Não modificar `data/`; não ler `.env`; sem rede; sem `git commit`.
- Não imprimir valores de expressão de células individuais.
- Não mudar o comportamento padrão de funções existentes; rode `tests/test_e113_t2.py` e o teste novo.
- **Não use execução em segundo plano.** Rode testes e o `--quick` em primeiro plano e espere terminar.
  **Não rode o experimento completo** (o agente principal roda).
- Se algo do desenho for inviável, registre o bloqueio em vez de inventar outra abordagem.
