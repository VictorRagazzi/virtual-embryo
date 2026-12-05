# E116 — Task 2: arquivos candidatos de submissão (coração E12.5 e embrião E7.75)

Especificação do agente principal (Opus), 2026-11-13. Implementação: Antigravity (Gemini 4 Hydrogen).
Revisão e execução: agente principal. **Nada é submetido**: só o responsável submete.

## Base empírica

- E114 (coração, validação honesta E9.5 → E10.5, âncoras oficiais): modelo γ 1 = 52,00 vs copiar
  com escala 49,79; γ 2 não ajuda.
- E115 (embrião, validação E7.25 → E7.5 ← E8.0, âncoras oficiais): mistura de células reais
  (`MIX_cells`) = 64,14, melhor braço; regra pré-registrada → produção do embrião com `MIX_cells`.

## Painéis oficiais (já baixados)

`data/T2/panels/T2__heart__test_extrap.genes.txt` (500 genes = ordem dos `.h5ad` do coração) e
`data/T2/panels/T2__embryo__test_interp.genes.txt` (497 genes = painel de 498 do embrião sem
`AI646519`). A saída deve ter `var_names` **exatamente** igual ao arquivo de painel, na mesma ordem.
Limites de células: coração 1.000 a 34.641; embrião 1.000 a 5.000.

## Código

Novo script `src/scripts/run_e116_t2_production.py` com dois subcomandos: `heart` e `embryo`.
Reaproveite E113/E114/E115 (importe; generalize só com parâmetros opcionais sem mudar o padrão).
Validador: `validate_task2_output(adata, genes, min_cells=..., max_cells=...)` de `src/m0_contract.py`.

### `heart` (E12.5, a partir de E10.5)

1. Estágios: E8.25 (`E8.25_late.h5ad`), E8.5, E8.75, E9.5, E10.5 — **todos** entram no treino.
   Partição 90/10 por estágio (seed 0).
2. Normalização, AE (latente 48, hidden 256, 200 épocas, seed 42; `fit_embedding` em 10.000 células
   de treino por estágio = 50.000), `fit_decoder` nas células de treino (para E10.5, use no máximo
   60.000 células de treino sorteadas, seed 42, para limitar memória; registre), K-means 32.
3. Transformer small (model_seed 53): 4 transições (E8.25→E8.5, E8.5→E8.75, E8.75→E9.5,
   E9.5→E10.5), 8 pares de treino e 2 de validação por transição, como no E114.
4. Escala: `s_day = rms(E10.5) / rms(E9.5)` (crescimento do último dia observado).
5. Candidatos (fonte = E10.5 inteiro; `n_out = 10.000`; seed 42):
   - `heart_P1`: um passo, γ = 1, xyz herdado × `s_day`.
   - `heart_P2`: dois passos (rollout como `run_e075_rollout_e125`): E10.5 → E11.5 previsto
     (20.000 células, γ = 1) → E12.5 previsto (10.000 células, γ = 1); a posição herdada é encadeada
     (a célula do passo 2 herda o xyz da célula prevista do passo 1, que herdou de E10.5), × `s_day`
     em cada passo (total `s_day²`).
   - `heart_B`: copiar E10.5 (10.000 células sorteadas) × `s_day` (referência de segurança).
6. Diagnóstico (não é validação): pontue os três com `veckit.score("T2", setting="heart")` contra uma
   amostra de 8.393 células de E10.5 como "alvo" (e referência = 5.374 de E9.5). Serve só para checar
   que o arquivo carrega e que as métricas saem finitas; **não** use para escolher.

### `embryo` (E7.75)

1. Estágios disponíveis: E6.75, E7.25, E7.5, E8.0. Os mais próximos de E7.75 são E7.5 e E8.0:
   `a = (7,75 − 7,5) / (8,0 − 7,5) = 0,5`.
2. Painel: os 497 genes do arquivo de painel do teste (descarte `AI646519`, `Casp4`, `Pnliprp1`).
3. Escala: `s = (rms(E8.0) / rms(E7.5)) ** a`; rms alvo = `s · rms(E7.5)`.
4. Candidatos (`n_out = 2.000`; seed 42):
   - `embryo_P1`: `MIX_cells` (função do E115) entre E7.5 e E8.0 com `a = 0,5`, posições
     canonicalizadas × rms alvo.
   - `embryo_P2`: `MIX_cells` entre E7.25 e E8.0 com `a = (7,75 − 7,25)/(8,0 − 7,25) = 2/3`
     (mesmos estágios da validação do E115; rms alvo pela mesma fórmula geométrica entre E7.25 e E8.0).
5. Diagnóstico: pontue os dois com `veckit` (setting `embryo`) contra 583 células de E7.5 (alvo) e
   1.330 de E7.25 (referência), só para checar carga/finitude. **Não** use para escolher.

### Saída

`outputs/t2/E116/heart/{heart_P1,heart_P2,heart_B}.h5ad`, `outputs/t2/E116/embryo/{embryo_P1,embryo_P2}.h5ad`;
cada um validado (finito, ≥ 0, float32, genes = painel exato e na ordem, `obsm["spatial_3D"]` float32
n × 3, limites de células). `outputs/t2/E116/manifest.json` com, por arquivo: SHA-256, n de células,
n de genes, rms das coordenadas, config e o diagnóstico do `veckit`. `config.json` com tudo.

## Testes

`tests/test_e116_t2_production.py` (rápidos, sem `data/`): leitura do painel e reordenação exata;
encadeamento de posição em dois passos (índices compostos corretamente); rejeição de saída com gene
fora de ordem ou fora dos limites de células.

## Restrições

- Não modificar `data/`; não ler `.env`; sem rede; sem `git commit`; não imprimir expressão de células.
- Não mudar o comportamento padrão de funções existentes; rode os testes de E113–E116.
- **Não use execução em segundo plano.** Rode os testes e um `--quick` (tamanhos pequenos, poucas
  épocas) de cada subcomando em primeiro plano. Não rode a produção completa.
