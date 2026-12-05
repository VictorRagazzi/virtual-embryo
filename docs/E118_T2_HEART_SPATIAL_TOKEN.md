# E118 — Task 2 coração: posição no token do Transformer (prever o deslocamento espacial dos grupos)

Ideia do responsável (2026-11-13): mesma cadeia que funcionou no E12.5 da Task 1 (AE + K-means + Transformer de
grupos), com o campo de posição adicionado ao token, para que o modelo preveja também a movimentação.
Especificação do agente principal (Opus). Implementação: Antigravity (Gemini 4 Hydrogen). Revisão e execução:
agente principal. **Nada é submetido.**

## Contexto e ressalvas (registradas antes de rodar)

- Hoje (E114/E116) a posição não entra no modelo: a célula prevista herda o xyz da célula-âncora × escala.
- Não há registro entre estágios (cada um em referencial próprio; RMS oscila 355 → 255 → 216 → 335 → 441). O
  "movimento" só existe num referencial canônico por estágio, com ambiguidade de eixos.
- Poucas transições (3 no treino da validação); E9.5 → E10.5 mistura troca de dissecção (fica fora do treino da
  validação, mas entra no treino de produção).
- Expectativa declarada: ganho pequeno; o teste é barato.

## Referencial canônico (por estágio, fixo)

`canonical_frame(xyz)` → (`mu`, `R`, `rms`): centróide; eixos principais em ordem decrescente de variância; sinal de
cada eixo pelo 3º momento ≥ 0; **se det(R) < 0, inverter o 3º eixo** (rotação própria, sem espelhar); `rms` = raiz da
média do quadrado da distância ao centróide. Coordenada canônica `z = (xyz − mu) @ R / rms`. Calculado uma vez por
estágio sobre **todas** as células do estágio (não por amostra de par). Reaproveite/generalize `canonicalize_coords`
do E115 se possível, sem mudar o padrão dela.

## Modelo

Nova classe `SpatialGroupTransitionTransformer` (em `src/approaches/population_transformer/nonlinear_pca.py`, sem
alterar `GroupTransitionTransformer`): entrada = features atuais de `group_state` (proporção, centro latente,
dispersão latente, flag vazio; 2L+2) **+ 6 features espaciais por grupo**: centróide canônico (3) e desvio-padrão
canônico por eixo (3) das células do grupo (zeros para grupo vazio). Saídas = as atuais + `spatial_center`
(entrada + delta linear, 3) + `spatial_dispersion` (softplus, 3).

Perda: `state_loss` + `w_sp · [MSE(spatial_center) + MSE(spatial_dispersion)]` nos grupos observados no alvo, com
`w_sp = 1,0` (padrão; argumento `--w-sp`). `fit_multi` generalizado por parâmetro opcional ou função nova
`fit_multi_spatial` (preferível: função nova, sem tocar no padrão).

Pares de treino: como no E114 (8 treino + 2 validação por transição, 1.024/256 células), agora com as coordenadas
canônicas de cada célula sorteada (do referencial do **seu** estágio).

## Geração da posição (por célula prevista, a partir da célula-âncora de origem, grupo g)

`z' = ĉ_g + (z_src − c_g) · clip(ŝ_g / s_g, 0,5, 2,0)` (por eixo), onde `c_g`, `s_g` = centróide/desvio do grupo na
fonte inteira e `ĉ_g`, `ŝ_g` = previstos. Saída `xyz = z' · rms_src · s` (referencial canônico da fonte; as métricas
são invariantes a rotação/translação). A expressão é gerada exatamente como no E114 (`rollout_step`, γ 1, β 0,
`return_selected=True`).

## Validação (`val`) — quadro `T2:heart:val_extrap`, âncoras oficiais

Mesmo protocolo do E114 (`docs/E114_T2_HEART_TEMPORAL.md`): treino E8.25, E8.5, E8.75, E9.5 (partição 90/10,
seed 0), AE latente 48 / hidden 256 / 200 épocas / seed 42, K-means 32, small, model_seed 53, fonte = E9.5 inteiro,
alvo/referência = `outputs/t2/E114/target.h5ad` / `reference.h5ad`, s = `s_fit` = 1,0469672194044297,
n_out = 16.786, seeds 42/43/44. Importar o que existir no E114 (`build_train_stages`, `split_train_val`,
`build_temporal_transitions`, âncoras `OFFICIAL_VAL_EXTRAP_*`, `score_replicate_skills`, `summarize_arm_replicates`).

Braços (3 réplicas):
- `M_inherit`: modelo espacial, posição herdada × s (= E114 `M_g1_sfit`, mas com os pesos do novo modelo);
- `M_spatial`: modelo espacial, posição pela fórmula acima × s (**braço principal**);
- `M_spatial_center`: só o deslocamento do centróide (sem fator de dispersão);
- `R_spatial`: células reais do E117 (os arquivos `outputs/t2/E117/val/predictions/<braço escolhido>_seed{s}.h5ad`,
  se existirem; se não, pular e registrar): atribuir grupo a cada célula real pelo K-means no latente, aplicar a
  fórmula de posição usando as coordenadas canônicas dessas células no referencial do E9.5. Expressão inalterada.
- Referências já medidas (não rodar de novo): E114 `B1_copy_sfit` 49,79; `M_g1_sfit` 52,00.

Diagnóstico extra: erro previsto vs real do centróide/dispersão por grupo na transição E9.5 → E10.5 (os grupos do
E10.5 pelo mesmo K-means e coordenadas canônicas do E10.5) contra o "não mover" (erro de `c_g`, `s_g` da fonte).
Só leitura, depois das predições.

### Critério (declarado antes de rodar)

1. **Posição prevista ajuda:** média de (forma/escala + organização local) de `M_spatial` ≥ `M_inherit` + 1,0, e
   bloco de expressão de `M_spatial` ≥ `M_inherit` − 0,5 (deve ser igual: a expressão não muda).
2. **Movimento aprendido:** erro do centróide previsto menor que o de "não mover" no E9.5 → E10.5.
3. `R_spatial` só é reportado contra o braço E117 correspondente (mesma expressão; posição herdada).
Se 1 e 2 passarem, propor produção (subcomando `prod` só gera arquivo; o agente principal decide se roda).

## Produção (`prod`, opcional, só gerar)

Treino como no E116 (5 estágios, 4 transições; decoder com até 60.000 células do E10.5), fonte E10.5, n_out 11.547,
s = 1,318 (`s_day` do E116), seed 42. Arquivos: `outputs/t2/E118/heart_sp.h5ad` (modelo espacial completo) e, se
existir `outputs/t2/E117/heart_v2_a*.h5ad`, `heart_v2_sp.h5ad` (células reais do E117 + posição prevista).
Validar com `validate_task2_output(..., min_cells=1000, max_cells=34641)`; `manifest.json` com SHA-256.

## Código e testes

`src/scripts/run_e118_t2_heart_spatial.py` (`val`, `prod`, `--quick`). `tests/test_e118_t2_spatial.py` (rápidos, sem
`data/`): `canonical_frame` devolve rotação própria (det = +1), rms 1 nas coordenadas canônicas, e é invariante a
rotação própria + translação + escala da entrada (até sinal de eixo resolvido pelo 3º momento); features espaciais
por grupo (centróide/desvio corretos; grupo vazio = 0); forward do novo modelo com shapes corretos e
`spatial_dispersion` > 0; fórmula de posição (ĉ = c e ŝ = s → posição inalterada; clip respeitado).

## Restrições

- Não modificar `data/`; não ler `.env`; sem rede; sem `git commit`; não imprimir expressão de células.
- Não mudar o comportamento padrão de funções/classes existentes; rodar os testes de E113–E118.
- **Rode em primeiro plano; não use execução em segundo plano.** Rode os testes e `--quick` de `val`. Não rode a
  validação completa nem a produção (o agente principal roda). Se houver negação de comando no modo sem interface,
  pare e relate o que ficou faltando.
