# E113 — Task 2 coração, v0: Transformer de população da Task 1 + posição herdada

Especificação escrita pelo agente principal (Opus) em 2026-11-13; implementação delegada ao Antigravity
(Gemini 4 Hydrogen) por pedido do responsável. Revisão e registro final: agente principal.

## Contexto

Task 2 = MERFISH 3D, 500 genes log-normalizados (log1p CP10k), `obsm["spatial_3D"]` (x, y, z por célula,
referencial local de cada embrião, sem alinhamento entre estágios). A submissão é um `.h5ad` com
expressão (500 genes, mesma ordem do painel) + `obsm["spatial_3D"]` (n × 3, float32, finito). Sem
correspondência célula a célula. O placar soma 4 blocos de 25%:

| bloco (25%) | métricas (peso no bloco) | chave no `veckit` |
|---|---|---|
| mudança de expressão | DES 0,5; DCS 0,5 | `de_score`, `de_direction` (maior é melhor) |
| distribuição de estados | MMD 0,6; CSS 0,4 | `mmd_u`, `variogram` (menor é melhor) |
| forma e escala | SDD, ODS, TSR (1/3 cada) | `d2_shape` (menor), `occupancy_dice` (maior), `scale_log_ratio` (comparado em valor absoluto, menor) |
| organização local | NFS 1,0 | `neighborhood_mmd` (menor) |

Confirme os nomes das chaves imprimindo o dicionário que `veckit.score("T2", ...)` devolve; se diferirem,
adapte o mapeamento e registre.

Dados disponíveis agora (somente estes; não baixe nada):
- `data/T2/E8.5.h5ad`: 23.710 células × 500 genes, `X` esparso CSC.
- `data/T2/E10.5.h5ad`: 167.864 células × 500 genes, `X` esparso CSC (denso cabe: ~336 MB em float32).
- Mesma ordem de genes nos dois (verificado). `obs["celltype"]` existe (só diagnóstico).

Os estágios de treino oficiais (E8.25, E8.75, E9.5) **não** estão na máquina. Por isso o E113 tem uma
única transição real (E8.5 → E10.5). A avaliação local é **na mesma transição em células disjuntas**:
mede se a cadeia funciona e se o modelo agrega sobre copiar, **não** mede extrapolação temporal.

## Desenho

Reaproveitar o código da Task 1, sem mudar o comportamento padrão de nenhuma função existente
(acréscimos só como parâmetros opcionais com padrão que preserva o comportamento atual).

Referências de código (leia antes):
- `src/scripts/run_e075_rollout_e125.py`: `fit_multi`, `group_support_of`, `rollout_step`, `main()`
  (normalização `normalize`, construção do encoder em ~l.229–233, defaults do argparse).
- `src/scripts/run_e029_grouped_official.py`: `group_state`, `state_loss`, `generate_zero_weighted`.
- `src/approaches/population_transformer/nonlinear_pca.py`: `build_encoder`, `AutoencoderEncoder`,
  `GroupTransitionTransformer`, `decode_zero_weighted_change`.
- `src/scripts/run_e031_selective_activation.py`: `scale_prediction` (γ).
- `src/scripts/run_e029_generate.py`: `normalize_log1p_cp10k`.
- `src/scripts/run_e028_official_only.py`: `ARCHITECTURES["small"]`, `seed_all`.
- Placar oficial: `veckit.score("T2", input=..., target=..., reference=..., setting="heart", seed=0)`
  e `common.core_metrics.skill(value, floor, ceiling, lower_is_better)`.

### Passos

1. **Partição de células (seed 0)**, separadamente em cada estágio: treino 60% / validação 10% /
   teste 30%. Salve os índices.
2. **Normalização**: padronização por gene (média/desvio) ajustada nas células de treino dos dois
   estágios, todos os 500 genes (não há seleção de HVG: o painel já tem 500 genes).
3. **Embedding**: autoencoder como no E075 (`build_encoder("autoencoder", 256, 48, .002, .01, 42,
   hidden=256, epochs=200, layers=1, noise=0.0, lr=1e-3, dropout=0.0)`), `fit_embedding` em até
   40.000 células de treino amostradas meio a meio dos dois estágios (seed 42).
4. **Grupos**: `MiniBatchKMeans(n_clusters=32, random_state=42)` no latente das células de treino
   (as mesmas 40.000).
5. **Transformer**: `GroupTransitionTransformer` arquitetura `small`, dropout 0,05, lr 1e-3, até 250
   épocas, paciência 25, `model_seed=53`, `state_loss`. Como só há uma transição, monte **16 pares de
   treino** (amostra de 1.024 células de E8.5-treino → amostra de 1.024 de E10.5-treino, seeds
   distintas) e **4 pares de validação** (256 → 256 das partições de validação). Loss = média por par
   (como `fit_multi`). Salve histórico e checkpoint.
6. **Geração (um passo, γ = 1, β = 0)**: fonte = E8.5-teste (≈ 7.113 células); `n_out = 5.000`;
   seeds de geração 42/43/44. Use o caminho de `rollout_step`/`generate_zero_weighted` (âncora =
   célula sorteada; padrão do código). Para herdar a posição, você precisa dos **índices das células
   sorteadas**: acrescente um parâmetro opcional `return_selected=False` a `generate_zero_weighted`
   (e repasse em `rollout_step` se usar) que, quando `True`, devolve também `selected`. Com `False` o
   comportamento deve ser idêntico bit a bit. Saída de expressão passa por `normalize_log1p_cp10k`.
7. **Posição herdada**: `xyz_pred = (xyz_src[selected] − centróide(xyz da fonte)) · s`, com
   `s = 1` (braço sem escala) ou `s = ŝ = rms(E10.5-treino centrado) / rms(E8.5-treino centrado)`,
   onde `rms` = raiz da média do quadrado da distância ao centróide. Salve `ŝ`.
8. **Contrato de saída** de cada predição: `.h5ad` com `X` float32 finito ≥ 0, `var_names` = os 500
   genes na ordem do painel, `obsm["spatial_3D"]` float32 (n × 3) finito, 1.000 ≤ n ≤ 25.179.
   Escreva uma função `validate_task2_output(adata, genes)` que levante erro se falhar.

### Placar local

- **Alvo**: amostra de 16.786 células (10% do E10.5 completo, como o placar oficial) do E10.5-teste,
  seed 0. **Referência** (`reference=`): E8.5-teste inteiro. Grave os dois como `.h5ad` em
  `outputs/t2/E113/` (com `obsm["spatial_3D"]` e `obs["celltype"]`, que o placar usa no classificador).
- **Braços** (3 réplicas cada: seeds de geração ou de sorteio 42/43/44; 5.000 células cada):
  - `B0_copy`: sorteio uniforme de 5.000 células de E8.5-teste, expressão e xyz como estão (piso).
  - `B1_copy_scale`: B0 com xyz centrado e multiplicado por ŝ.
  - `M1_model`: modelo, xyz herdado sem escala.
  - `M2_model_scale`: modelo, xyz herdado × ŝ (braço principal).
  - `C_ceiling`: 5.000 células de E10.5-teste **disjuntas** do alvo (teto).
- **Skill local** por métrica: `skill(valor, piso, teto, lower_is_better)` com piso = média de B0 e
  teto = média de C. `scale_log_ratio` entra em valor absoluto (piso, teto e valor). Total =
  100 · Σ_bloco 0,25 · Σ_métrica peso · skill. Reporte também as métricas brutas e os 4 blocos.

### Critério declarado antes de rodar

- **Modelo agrega sobre copiar**: total médio de `M2_model_scale` ≥ total médio de `B1_copy_scale` + 2,0.
- **Posição herdada não estraga o espaço**: blocos "forma e escala" e "organização local" de M2 no
  máximo 1,0 abaixo de B1.
- **Escala ajuda**: `B1` > `B0` no bloco "forma e escala".

Ressalva obrigatória no relatório: avaliação na própria transição de treino (células disjuntas);
não é validação temporal.

## Entregáveis

- `src/scripts/run_e113_t2_heart_v0.py` (um comando roda tudo; seeds e configuração gravadas em
  `outputs/t2/E113/config.json`). Comando: `uv run --no-sync python -m src.scripts.run_e113_t2_heart_v0`.
- `tests/test_e113_t2.py`: testes pequenos e rápidos (sem ler `data/`): posição herdada e escala
  (rms da saída = ŝ · rms da entrada), `validate_task2_output` (aceita válido; rejeita NaN, negativo,
  genes fora de ordem, sem `spatial_3D`), agregação do skill com pesos oficiais (caso com piso → 50,
  teto → 100), e `return_selected=False` idêntico ao comportamento antigo.
- `outputs/t2/E113/results.json` (métricas brutas, skills, blocos, totais por braço e réplica, ŝ,
  histórico resumido do treino, tempos) e `outputs/t2/E113/summary.md` (tabela).

## Restrições

- Não modificar `data/`; não ler `.env`; não acessar rede; não fazer `git commit`.
- Não imprimir linhas/valores de expressão de células individuais no terminal; só estatísticas agregadas.
- Não alterar o comportamento padrão de funções existentes; rode os testes que importam arquivos
  alterados (`uv run --no-sync pytest -q tests/test_e113_t2.py` e os testes existentes que tocam
  `run_e029_grouped_official.py`/`run_e075_rollout_e125.py`, se houver).
- Memória: a máquina tem 27 GB de RAM e GPU de 6 GB; densifique E10.5 uma vez só.
- Se algo do desenho não for viável, não invente outra abordagem: registre o bloqueio no relatório.
