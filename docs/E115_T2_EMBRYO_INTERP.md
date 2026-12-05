# E115 — Task 2 embrião: validação da interpolação E7.25 → E7.5 (← E8.0) com âncoras oficiais

Especificação do agente principal (Opus), 2026-11-13. Implementação: Antigravity (Gemini 4 Hydrogen).
Revisão e execução completa: agente principal.

## Por que

O quadro do embrião é **interpolação**: treino E6.75, E7.25, E8.0; validação E7.5; teste oculto E7.75.
Um quadro não tentado vale zero no ranking, então este quadro tem alto valor. Aqui validamos no quadro
oficial `T2:embryo:val_interp` (alvo E7.5, piso = copiar E7.25), sem usar o E7.5 para nada além do alvo.

| estágio | arquivo | células | genes | papel |
|---|---|---|---|---|
| E6.75 | `data/T2/E6.75.h5ad` | 7.093 | 498 | treino |
| E7.25 | `data/T2/E7.25.h5ad` | 13.295 | 498 | treino e fonte da geração |
| E7.5 | `data/T2/E7.5.h5ad` | 11.665 | 500 | **só alvo** |
| E8.0 | `data/T2/E8.0.h5ad` | 31.671 | 500 | treino (ponta de cima da interpolação) |

**Painel**: use os 498 genes de E6.75/E7.25, na ordem deles (E7.5 e E8.0 têm 2 a mais, `Casp4` e
`Pnliprp1`; descarte-os; a ordem dos demais é a mesma, verificado). O quadro oficial de validação usa 498.

Tamanho (rms): E6.75 122,7; E7.25 147,3; E7.5 200,1; E8.0 326,6.

Notação: `a = (7,5 − 7,25) / (8,0 − 7,25) = 1/3` (fração do passo E7.25 → E8.0).

## Código

Novo script `src/scripts/run_e115_t2_embryo_interp.py`. Reaproveite `run_e113_t2_heart_v0.py` e
`run_e114_t2_heart_temporal.py` (importe; generalize só com parâmetros opcionais sem mudar o padrão).
Também `fit_multi`, `group_support_of`, `rollout_step(return_selected=True)` de `run_e075_rollout_e125.py`,
`group_state` e `generate_zero_weighted(return_selected=True)` de `run_e029_grouped_official.py`,
`scale_prediction` de `run_e031_selective_activation.py`, `normalize_log1p_cp10k` de `run_e029_generate.py`.

## Desenho

1. Carregue E6.75, E7.25, E8.0 (498 genes). Partição 90/10 por estágio (seed 0) para treino/validação.
2. Normalização por gene, autoencoder (latente 48, hidden 256, 200 épocas, seed 42; `fit_embedding` em
   até 10.000 células de treino de cada estágio; `fit_decoder` nas células de treino), K-means K = 32
   (seed 42), tudo **só com E6.75, E7.25 e E8.0**.
3. **Transformer** small (model_seed 53), transições E6.75→E7.25 e E7.25→E8.0, 8 pares de treino
   (1.024 → 1.024) e 2 de validação (256 → 256) por transição. Se um estágio de validação tiver menos
   células que o par pede, use reposição e registre.
4. **Escala interpolada** `s_interp = (rms(E8.0) / rms(E7.25)) ** a` (geométrica; = 1,304 esperado).
   Reporte `s_oracle = rms(E7.5) / rms(E7.25)` só como diagnóstico.
5. **Placar** (como o oficial, 10%): alvo = 1.167 células de E7.5 (seed 0); referência = 1.330 células
   de E7.25 (seed 0). Ambos com `obs["celltype"]` e `obsm["spatial_3D"]`, 498 genes.
   `veckit.score("T2", input, target, reference, setting="embryo", seed=0)`. Predições com 1.167
   células (limites do quadro: 583 a 5.000). Seeds 42/43/44.
6. **Braços**:
   - `B0_copy`: 1.167 células de E7.25 sorteadas, xyz como está (piso oficial).
   - `B1_copy_scale`: B0 com xyz centrado × `s_interp`.
   - `I_state`: **interpolação de estado, sem Transformer.** Estados de grupo (`group_state`) de E7.25
     e de E8.0 inteiros no latente comum. Estado previsto: proporção ∝ exp((1−a)·log p₇.₂₅ + a·log p₈.₀)
     (piso 1e-8, renormalizada); centro = c₇.₂₅ + a·(c₈.₀ − c₇.₂₅) (grupo vazio em E8.0 → centro de
     E7.25); dispersão = (1−a)·d₇.₂₅ + a·d₈.₀ (mesma regra para vazio). Gere a partir de E7.25 com o
     mesmo caminho de `rollout_step` (sorteio por composição, âncora = célula sorteada, decoder,
     `normalize_log1p_cp10k`), mas usando esse estado no lugar da saída do Transformer: escreva uma
     função `generate_from_state(...)` que reaproveite `generate_zero_weighted(return_selected=True)`.
     xyz herdado × `s_interp`. β = 0.
   - `M_model`: Transformer a partir de E7.25 com γ = a = 1/3 (`scale_prediction`), xyz herdado × `s_interp`.
   - `M_model_g1`: o mesmo com γ = 1 (equivale a prever E8.0; diagnóstico).
   - `MIX_cells`: mistura de células reais: round(1.167·(1−a)) de E7.25 e o resto de E8.0 (sorteio
     uniforme). Posições: cada nuvem é **canonicalizada** separadamente (centrar; girar para os eixos
     principais em ordem decrescente de variância; sinal de cada eixo escolhido para a terceira
     potência média ser ≥ 0; dividir pelo rms) e então multiplicada por `s_interp · rms(E7.25)`.
   - `C_ceiling`: 1.167 células de E7.5 **disjuntas** do alvo.
7. **Skill** com as **âncoras oficiais `T2:embryo:val_interp`** (piso, teto):
   `de_score` (0, 0,8413); `de_direction` (0, 0,9185); `mmd_u` (0,08571, 0,00307);
   `variogram` (0,053533, 0,001264); `d2_shape` (0,05306, 0,00268); `occupancy_dice` (0,7047, 0,7661);
   `scale_log_ratio` (0,3063, 0,0053) em valor absoluto; `neighborhood_mmd` (0,21105, 0,01128).
   Pesos oficiais. Secundário: piso/teto locais (B0, C). Grave as métricas extras do `veckit`.

## Critérios declarados antes de rodar

1. Sanidade: `B0_copy` entre 47 e 53 (âncoras oficiais).
2. Interpolação vale a pena: max(`I_state`, `M_model`) ≥ `B1_copy_scale` + 3,0.
3. Regra de escolha para a produção do teste E7.75 (registrada agora): o braço com maior total médio
   entre `B1_copy_scale`, `I_state`, `M_model` e `MIX_cells`.

## Entregáveis

- Script com um comando e `--quick`; `tests/test_e115_t2_embryo.py` (rápidos, sem `data/`): interpolação
  de estado (a = 0 devolve E7.25, a = 1 devolve E8.0, proporções somam 1), canonicalização (rms 1,
  centróide 0, invariância a rotação e translação), `s_interp`, seleção do painel de 498 genes.
- `outputs/t2/E115/config.json`, `results.json`, `summary.md`.

## Restrições

- Não modificar `data/`; não ler `.env`; sem rede; sem `git commit`; não imprimir expressão de células.
- Não mudar o comportamento padrão de funções existentes; rode `tests/test_e113_t2.py`,
  `tests/test_e114_t2_temporal.py` e o teste novo.
- **Não use execução em segundo plano.** Rode testes e `--quick` em primeiro plano e espere terminar.
  Não rode o experimento completo.
- Se algo for inviável, registre o bloqueio em vez de inventar outra abordagem.
