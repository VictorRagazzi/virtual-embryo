# E117 — Task 2 coração v2: células reais do E10.5 reponderadas na direção prevista (entropy balancing)

Especificação do agente principal (Opus), 2026-11-13. Implementação: Antigravity (Gemini 4 Hydrogen).
Revisão e execução: agente principal. Segunda opinião do desenho: Fable 5.2 (só leitura). **Nada é submetido.**

## Por que

Submissão `heart_P1` (E116) = 50,86 no LB: DE 51,1 / dir 60,6 / mmd 40,7 / vario 52,2 / d2 60,9 / occ 49,3 /
escala 77 / vizinhança 45,5. A direção da mudança prevista pelo modelo pontuou (dir 60,6), mas as células
sintéticas do decoder ficaram **abaixo do piso** em MMD e vizinhança.

Fatos que motivam o desenho (verificados em 2026-11-13):
- `de_score` e `de_direction` dependem só da **direção** de `pb(pred) − pb(ref)` (ranking / correlação parcial).
  Guarda: retornam 0 se `std(dp) < 0,01·std(dt)`.
- Protocolo oficial: MERFISH E10.5 e E12.5 = coração dissecado inteiro (mesmo protocolo); E8.25–E9.5 = porção do
  embrião. Deltas de pseudobulk entre transições consecutivas não se correlacionam (ρ −0,12…+0,07); dentro do tipo
  celular ρ ≈ −0,3 (lote por estágio). Extrapolar mudanças por gene não é confiável.
- Protótipo (scratch, placar `T2:heart:val_extrap`, E9.5 → E10.5, δ = pb(M_g1_sfit E114) − pb(E9.5)):
  reponderação α=2 = 52,01 (≈ modelo decoder 52,00; copiar × s 49,79), com MMD/vario/vizinhança melhores que o
  decoder, mas d2 pior (36 vs 44): o sorteio reponderado deforma a nuvem. Sorteio estratificado por voxel
  corrige isso (ver resultados no EXPERIMENTS).

## Método

Dado um pool de células reais `X` (n_pool × 500, log1p CP10k), posições `xyz` e um deslocamento-alvo de
pseudobulk `δ` (500,):

1. **Entropy balancing**: resolver `θ = argmin log Σ_i exp(x_i·θ) − θ·μ* + (λ/2)‖θ‖²`, com
   `μ* = mean(X) + α·δ`, `λ = 1e-3`, L-BFGS-B (`scipy.optimize.minimize`, `jac=True`, `maxiter=500`), em float64
   com log-sum-exp estável. Pesos `w_i ∝ exp(x_i·θ)`. Registrar convergência, ESS = 1/Σw², max(w)·n.
2. **Sorteio**:
   - `iid`: `rng.choice(n_pool, n, replace=False, p=w)`;
   - `strat` (padrão): voxelizar `xyz` centrado em grade `G×G×G` sobre a caixa (padrão G=8); cota por voxel =
     `n · count_v / n_pool` (parte inteira + resto sorteado proporcional à fração, seed); dentro de cada voxel,
     sorteio sem reposição com `p ∝ w` restrito ao voxel.
3. **Saída**: expressão = linhas reais `X[idx]` (sem decoder, sem renormalizar); posição = `(xyz[idx] − centróide
   do pool) × s`; `obs["celltype"]` só para diagnóstico.
4. Diagnósticos por arquivo: deslocamento realizado `sh = mean(X[idx]) − mean(X)`: `cos(sh, δ)`,
   `‖sh‖/‖δ‖`; ESS; genes/célula mediano; rms.

### Emenda (agente principal, antes da validação completa): modo `sbal`

Protótipo exploratório (scratch, seeds 42–44, n 8.393): o `strat` com pesos globais preserva a forma (d2 ≈ 50),
mas perde direção (cos 0,84, dir 50,7), porque parte de δ é composição entre regiões. O modo `sbal` resolve o
balanceamento já sob a restrição do sorteio estratificado: `w_i = π_v · softmax_{i∈v}(x_i·θ)`, com
θ = argmin Σ_v π_v·logsumexp_{i∈v}(x_i·θ) − θ·μ* + (λ/2)‖θ‖² (`voxel_balance_weights`). No protótipo: cos 0,97–0,99,
d2 ≈ 48–50, total 52,5 (α 1) / 53,4 (α 2, 2 seeds). Como esses números foram vistos antes da validação completa, o
critério abaixo é aplicado aos braços `sbal` (α ∈ {0,5; 1; 2; 4}), sem mudar os limiares, e a escolha é registrada
como pós-exploração. A produção usa `--mode sbal` por padrão.

## Validação (`val`) — quadro `T2:heart:val_extrap`, âncoras oficiais (as do E114)

- Pool = `data/T2/E9.5.h5ad` inteiro; alvo/referência = `outputs/t2/E114/target.h5ad` e `reference.h5ad`.
- δ = média sobre as seeds 42/43/44 de `pb(outputs/t2/E114/predictions/M_g1_sfit_seed{s}.h5ad)` − `pb(E9.5)`.
- s = `s_fit` do E114 = 1,0469672194044297. n = 8.393 (meia-verdade do quadro de validação).
- Braços (3 seeds de sorteio 42/43/44): `copy_strat` (α=0), `bal_iid` α∈{1,2}, `bal_strat` α∈{1,2,4,8}.
- Placar: `veckit.score("T2", ..., setting="heart", seed=0)` + `score_replicate_skills` com
  `OFFICIAL_VAL_EXTRAP_FLOOR/CEILING` (do E114). Referências já medidas: B1_copy_sfit 49,79; M_g1_sfit 52,00.

### Critério de escolha de α (declarado antes de rodar; adaptado do Fable)

Entre os braços `bal_strat`, escolher o **menor α** que cumpra, na média das 3 seeds:
1. `cos(sh, δ) ≥ 0,95` em todas as seeds;
2. bloco de expressão ≥ M_g1_sfit − 1 (≥ 51,65);
3. blocos de estados e de organização local ≥ B1_copy_sfit − 1;
4. bloco forma/escala ≥ B1_copy_sfit − 1,5;
5. ESS ≥ 3n.
Aceitar a v2 se o total do α escolhido ≥ B1_copy_sfit + 1,5 (≥ 51,29). Não exigir ≥ M_g1_sfit: no teste o decoder
ficou abaixo do piso em MMD/vizinhança, ao contrário da validação; a v2 é uma troca de risco **informada pelo
teste** (usa a direção de `heart_P1`, que sabemos ter pontuado 60,6) e assim será registrada.

## Produção (`prod`) — E12.5

- Pool = `data/T2/E10.5.h5ad` inteiro (167.864). δ = `pb(outputs/t2/E116/heart/heart_P1.h5ad)` − `pb(E10.5)`.
- α = escolhido na validação (passado por `--alpha`), modo `strat`, G = 8, n = 11.547, s = 1,318 (`s_day` do E116,
  = rms(E10.5)/rms(E9.5); ver ressalva de escala). Seed 42. Também gerar `heart_v2_copy` (α=0, mesmo sorteio
  estratificado) como referência.
- Saída `outputs/t2/E117/heart_v2_a{α}.h5ad` e `heart_v2_copy.h5ad`: `var_names` exatamente =
  `data/T2/panels/T2__heart__test_extrap.genes.txt`, `X` float32 finito ≥ 0, `obsm["spatial_3D"]` float32,
  validado com `validate_task2_output(adata, genes, min_cells=1000, max_cells=34641)` de `src/m0_contract.py`.
- Diagnóstico (não é nota): `veckit` contra `outputs/t2/E116/heart/diagnostic_target.h5ad` /
  `diagnostic_reference.h5ad`, só para checar carga e finitude. `manifest.json` com SHA-256, n, rms, cos/ratio,
  ESS, config.

Ressalva de escala: o docstring de `size_fidelity` no `veckit` instalado lista um RMS do E12.5 (dado do estágio
retido). **Não usar** sem decisão explícita do responsável; manter 1,318.

## Código

`src/scripts/run_e117_t2_heart_reweight.py` com subcomandos `val` e `prod` (e `--quick`: 1 seed, poucos braços,
n pequeno). Funções puras testáveis: `entropy_balance_weights(X, mu_target, lam, maxiter) -> (w, info)`,
`stratified_weighted_sample(w, xyz, n, seed, grid) -> idx`, `realized_shift_stats(X, idx, delta)`.
Reaproveitar `score_replicate_skills`, `_save_t2_h5ad`/`validate_task2_output`, âncoras do E114 (importar).

## Testes (`tests/test_e117_t2_reweight.py`, rápidos, sem `data/`)

- balanceamento em dados sintéticos: média ponderada atinge `μ*` (erro < 1e-3 com λ pequeno); α=0 → pesos uniformes;
- sorteio estratificado: n exato, sem índices repetidos, cota por voxel ≈ proporcional (|erro| ≤ 1 por voxel),
  determinístico por seed;
- com w uniforme, o deslocamento realizado tem norma pequena (ruído);
- saída de produção passa `validate_task2_output` (painel exato, float32, limites).

## Restrições

- Não modificar `data/`; não ler `.env`; sem rede; sem `git commit`; não imprimir expressão de células.
- Não mudar o comportamento padrão de funções existentes; rodar testes de E113–E117.
- **Rode em primeiro plano; não use execução em segundo plano.** Rode os testes e `--quick` de `val` e `prod`.
  Não rode a validação completa nem a produção completa (o agente principal roda).
