# Arquivo morto — próximos passos até 2026-11-10

Criado em 2026-11-11 a partir de `docs/NEXT_STEPS.md`. Texto literal de todas as seções anteriores a "Estado em 2026-11-11" (inclui "Pendências de higiene", todas datadas de outubro, e a fila E12.5 após E086, executada em parte no E087 e superada pelas decisões de 2026-11-11).

---

# Próximos passos planejados

Fila de trabalho discutida e ainda **não executada**. Não autoriza execução por si só: cada item entra em `docs/STATUS.md` como marco/experimento quando o responsável liberar. Criado em 2026-10-15.

## Contexto que motivou a fila

- Melhor leaderboard: E036 beta 0,10, total **51,00** (copy_last = 50,00). Ganho vem de direção e MMD; **nenhuma candidata passou de 50 em DE nem em variograma**.
- E039: direção local prevê direção oficial (Spearman 0,95); **DE local não prevê DE oficial** (0,02); nenhuma métrica local prevê o total. O leaderboard é o único seletor confiável para DE/variograma.
- E034 × E035: dois treinos equivalentes (mesmo código lógico, seed e dados) deram checkpoints diferentes e **47,3 vs 50,6** no leaderboard. A variação entre treinos (~3 pontos) é maior que todo o ganho sobre o copy_last (+1,0).
- Regras (virtualembryo.ai/challenge/rules, lidas em 2026-10-15): variar parâmetros e escolher pelo score é permitido; resolver propriedades do alvo a partir dos scores não é. Fase final E12.5: **apenas 2 submissões oficiais**. Prazo final: 2026-12-02.

## E040 — magnitude γ e ruído entre checkpoints (liberado pelo responsável em 2026-10-15, após o E042)

**Hipótese.** A extrapolação E9.5→E10.5 tem magnitude mal calibrada (γ=1 é herdado da transição E8.5→E9.5); γ<1 deve recuperar DE/variograma e γ>1 ganhar direção. Independentemente, a escolha do checkpoint explica parte relevante do score.

**Desenho pré-registrado.**

- Base: pipeline do E036 (Nyström+PCA32, K=32, small, beta 0,10, 1.500 células, seed 42), checkpoint congelado.
- Parâmetro único novo γ: escala o deslocamento previsto dos centros e a mudança de log-proporção dos grupos.
- Sanidade obrigatória: γ=1,0 reproduz o arquivo E036 (senão a varredura não é comparável).
- Dia 1 (7 de 8 submissões): γ ∈ {0,5; 0,75; 1,25; 1,5} no checkpoint E036 + 3 checkpoints de seeds diferentes em γ=1.
- Critério: total do leaderboard. Se o melhor γ estiver no extremo da grade, estender a grade no dia seguinte.
- Dia 2 (se a variação entre checkpoints for grande): ensemble de checkpoints (média dos deltas previstos por várias seeds) no melhor γ.

**Por que importa para E12.5.** Com 2 submissões finais, precisamos de uma configuração robusta (γ e ensemble) escolhida em E10.5, não de um checkpoint sortudo.

## E041+ — dados tardios para interpolar (depende do download do GSE150817)

**Hipótese.** Um ponto observado posterior a E13.5 transforma a extrapolação em interpolação e informa *quais genes continuam mudando* depois de E9.5 — exatamente a informação de DE que falta.

Passos previstos, em ordem:

1. Auditoria do GSE150817 (Feulner et al. 2024; E14.5–P7, Drop-seq): genes, normalização, anotações, efeito de plataforma frente aos dados oficiais.
2. Harmonização para os 32.285 genes oficiais e `log1p(CP10k)`; medir batch/plataforma.
3. Diagnóstico simples antes de modelar: os genes que mudam E9.5→E14.5 coincidem com os de E8.5→E9.5? Qual fração do caminho E9.5→E14.5 corresponde a E10.5/E12.5?
4. Modelos, do mais simples ao mais complexo: (a) interpolação de pseudobulk/grupos por tempo; (b) interpolação por OT entre E9.5 e E14.5; (c) Transformer temporal condicionado em E8.5, E9.5 e E14.5+ com o tempo como token.
5. Segunda fonte para controle de plataforma: Feng et al. 2022 (GSE193346, 10x), **somente** com remoção comprovada das células E10.5–E13.5 (regra oficial exige remover e descrever).

Toda submissão que usar estes dados deve declarar fonte e estágios.

**Resultado do passo 1–3 (E041, 2026-10-15; detalhes em `docs/EXPERIMENTS.md`).**

- Cobertura: 19.320 dos 32.285 genes oficiais (59,8%), mas 494 dos 500 genes que mais mudam em E8.5→E9.5.
- Plataforma domina: distância de pseudobulk D012–E9.5 ≈ 0,18 contra 0,006 entre E8.5 e E9.5; ~96% da variância de Δ(E14.5−E9.5) está num deslocamento comum; genes housekeeping deslocam −0,26.
- Continuidade fraca: corr(Δ E8.5→E9.5, Δ E9.5→E14.5) = 0,20 (top-500: 0,31), significativa, mas cai a ~0 após remover o deslocamento comum. Contagem 49.769 do GEO não reproduzida.
- Conclusão: interpolação quantitativa direta E9.5→E14.5 seria guiada por plataforma. Uso só qualitativo até haver correção.

**E042 executado (2026-10-15): NEGATIVO** — E036β0,10 + deslocamento D012 = 47,13 no LB (variograma 45,5→29,5). Texto original do plano abaixo, mantido como histórico.

**Próximo candidato (E042, não liberado).** Usar o D012 apenas como *prior de quais genes mudam*, sem interpolar magnitudes: peso por gene derivado de Δ(E14.5−E9.5) corrigido por plataforma (ranks/quantis por gene), aplicado ao delta do E036 só nos genes compartilhados. Critério: leaderboard em E10.5, comparado com E036 (51,00). Alternativa mais barata: priorizar o E040 (γ e seeds), que não depende do D012.

## Pendências de higiene

- Os sete pontos da grade E034 ausentes de `outputs/` (só existem PCA32/K16 e PCA32/K32).
- Confirmar o seed do scorer do E034 reescorando `E034/pca32_k32_seed42_n512/small.h5ad` com seed 0.
- `tests/test_mouse_geneformer.py` e `tests/test_subset_heart.py` não coletam.
- Código E035–E039 ainda não versionado no Git.

## Estado em 2026-10-19 e fila nova

- E040/E043/E044 concluídos: seed43 (54,38) é o melhor; a seed domina o score; nenhuma validação E8.5→E9.5 seleciona checkpoint (regra "menor val loss" invalidada no E044); ensemble e treino reamostrado/longo pioram.
- O responsável decidiu **não** fazer busca de seeds/parâmetros no leaderboard e mudar a loss de treino.

**E045 — loss no espaço dos genes (próximo).** Somar à `state_loss` um termo de direção no espaço gênico: deltas de centro decodificados pelo decoder linear vs. deltas reais de pseudobulk por grupo (1 − cosseno ponderado). Mesmo treino do E036/E043 em todo o resto. Seeds 42, 43, 44, 45, 53 (as cinco com LB na loss antiga) para comparação pareada; critério: média do LB nova vs. antiga (51,8).

**E047 — penalidade de magnitude + pesos balanceados (depois do E045; antes numerado E046).** `+ λ‖Δcentro‖²` e normalização de cada termo pela sua escala; mesmas cinco seeds; λ fixado por regra antes do treino.

**E046 — calibração do score local (2026-10-19, executado; ver `docs/EXPERIMENTS.md`).** Passo 1: total local na escala do LB (fórmula oficial de skill, copy_last = 50). Passo 2: ruído do score local (8 alvos E9.5 disjuntos × 3 seeds de geração × 13 checkpoints; ICC; réplicas necessárias; Spearman local × LB).

**Passo 3 (futuro, não liberado) — backtest de extrapolação na série externa D003–D011.** O score local mede o ajuste à transição E8.5→E9.5, não a extrapolação. Treinar/gerar com estágios iniciais da série D003–D011 (já permitida em `docs/DATA_POLICY.md`) e pontuar a extrapolação de um estágio retido, para obter um proxy de extrapolação e recalcular ICC e Spearman contra o LB. **Avaliado no E048 (2026-10-19): INVIÁVEL** (plataforma 37× maior que a mudança oficial, continuidade nula/negativa, tendência nunca bate copy_last). Não executar.

---

## Fila de submissões E10.5 (registrada em 2026-10-20 para execução por outro agente)

Referência atual: **seed43 γ=1 β=0,01 = 55,21** (49,7/57,8/60,3/51,2), arquivo `outputs/population_transformer/E040/seed43_g1_beta0.01/e10_5_small_zero_0.01_1500.h5ad`, SHA-256 `b13b86e5…7daf17`. Ler antes: `AGENTS.md`, seções E040 (teste de β), E049–E053 de `docs/EXPERIMENTS.md`. Toda submissão é feita pelo responsável; o agente gera, valida e registra. LB informado deve ser anotado no experimento de origem e em `docs/STATUS.md`.

### 1. E053 M1 — DECIDIDO PELO RESPONSÁVEL: submeter (gerar o arquivo)

Decisão de 2026-10-20, apesar do gate local negativo (variograma local 0,001215 vs 0,000975; MMD pior), motivada pelo maior DE/direção locais já vistos (DE 0,371→0,452; direção 0,382→0,450). É uma sondagem de LB.

Passos:
1. Sanidade final: o mesmo comando abaixo com `--marginal-mode none` deve reproduzir bit a bit o arquivo de 55,21 (comparar `.X` com `np.array_equal` e/ou SHA-256 do arquivo). Se não reproduzir, parar e registrar.
2. Gerar M1:
   ```bash
   uv run --no-sync python -m src.scripts.run_e031_selective_activation \
     --output-dir outputs/population_transformer/E053/final_M1 \
     --small-checkpoint outputs/population_transformer/E040/train_modelseed43/small_checkpoint.pt \
     --models small --zero-change-scales 0.01 --magnitude-gamma 1.0 --latent-dim 32 --groups 32 \
     --seed 42 --threads 4 --device auto --final-e10 --n-cells 1500 --final-source-pool-cells 5000 \
     --marginal-mode shift
   ```
   Arquivo esperado: `e10_5_small_zero_0.01_mshift_1500.h5ad`. Na geração final, a fonte é o pool E9.5 (5.000 células), α é calibrado em E8.5→E9.5 treino e Δμ vem dos centros E10.5 previstos.
3. Validar: 1.500 × 32.285, genes na ordem oficial, float32, finito, ≥0, 1.500 células únicas; registrar fração de zeros, α e SHA-256 no E053 (`metrics.json` → `marginal_mapping`).
4. Previsões a registrar ANTES do LB (pelo local, que só orienta sinal com checkpoint fixo): DE ↑ e direção ↑; MMD ↓ e variograma ↓ vs 55,21.
5. Após o LB: anotar total e componentes no E053 e no STATUS. Se o total superar 55,21, M1 vira referência; se DE/direção subirem mas o total cair, registrar e considerar o híbrido (M1 só nos genes de maior |Δμ|, A0 no resto) como novo experimento pré-registrado.

### 2. Pendentes que fazem sentido (em ordem de prioridade)

| # | Candidato | Situação | Por que vale | Ação |
|---|---|---|---|---|
| 2a | E052 — arquiteturas menores: submeter só d32_h4_l2_seed51 e, condicional, d32_h4_l1_seed51 (β=0,01) | Gerados e válidos em `outputs/population_transformer/E052/final/`, **aguardando LB** | d32 tem val loss bem menor (mediana 0,0053/0,0052 vs 0,0069 do small; mínimos 0,0045/0,0047 < 0,0049 do seed43); no E043 a val loss quase ordenou o LB (Spearman 0,90) | Ver detalhamento 2a abaixo |
| 2b | seed43 β=0,01 com **γ=1,25** | **Não gerado** | No seed42, γ=1,25 deu +0,26 no LB (51,30 vs 51,04) e maximizou a direção local; o E043 propôs testar γ=1,25 nas seeds do topo | Gerar com o comando do 55,21 trocando `--magnitude-gamma 1.25` (`run_e031_selective_activation`, `--zero-change-scales 0.01`, sem `--marginal-mode`), validar, submeter |
| 2c | seed43 **β=0** (zeros fora do suporte ficam zero) | Gerado, não submetido: `outputs/population_transformer/E040/seed43_g1_beta0/e10_5_small_zero_0_1500.h5ad` | Testa a hipótese "zeros devem continuar zero" e a confiabilidade do sinal local com checkpoint fixo (local e E051 preveem PIOR que 55,21) | Opcional, valor informativo |
| 2d | seed53 (F1, 53,4 com β=0,1) com **β=0,01** | **Não gerado** | β=0,1→0,01 deu +0,83 no seed43; aplicado ao seed53 deve ficar ~54,2, abaixo de 55,21 | Baixa prioridade |

#### 2a — Detalhamento das submissões E052 (pipeline do 55,21; só a arquitetura muda)

Ordem de submissão (arquivo `outputs/population_transformer/E052/final/<nome>/e10_5_small_zero_0.01_1500.h5ad`):

| ordem | nome | arquitetura (dim/heads/camadas) | parâmetros | val loss | SHA-256 (prefixo) | local DE/direção/MMD/variograma |
|---|---|---|---|---|---|---|
| 1 | d32_h4_l2_seed51 | 32/4/2 | 22.401 | 0,004517 | 467886c002d4 | 0,419/0,419/0,0195/0,0008 |
| 2 | d32_h4_l1_seed51 | 32/4/1 | 13.857 | 0,004680 | e4d9c0aaa350 | 0,355/0,414/0,0178/0,0009 |
| 3 | d64_h4_l1_seed43 | 64/4/1 | 44.033 | 0,004789 | ca10eef6bcbe | 0,339/0,394/0,0231/0,0009 |
| 4 | d16_h2_l1_seed50 | 16/2/1 | 4.913 | 0,007085 | de269c4d48ac | 0,339/0,347/0,0215/0,0010 |

Referência: small seed43 β=0,01 = 55,21 (49,7/57,8/60,3/51,2); local 0,371/0,382/0,0213/0,0010.

- **Decidido pelo responsável (2026-10-20): só duas submissões.** 1 (d32_h4_l2) é firme; 2 (d32_h4_l1) só se 1 superar ou ficar perto de 55,21, para separar o efeito da largura 32 do da profundidade. 3 e 4 não serão submetidos (ver seção 3).
- Após cada LB: anotar total e componentes no E052 (`docs/EXPERIMENTS.md`) e no STATUS; registrar se a ordem da val loss se manteve (teste da regra do E043 entre arquiteturas).
- **Se um d32 superar 55,21:** (i) retreinar a largura 32 com mais épocas (ex.: 500, paciência 50), porque quase todas as seeds pararam nas épocas 247–249 (não convergidas); (ii) testar a 2.ª melhor seed da mesma arquitetura (d32_h4_l2 seed49, val 0,00498; d32_h4_l1 seed49, val 0,00473) para separar efeito de arquitetura de sorte de seed.
- **Se nenhum d32 superar 55,21:** registrar como negativo; a arquitetura não é a alavanca e o small seed43 segue como referência.

### 3. Não vale submeter (registrado para não repetir)

- γ=0,75 e γ=1,5 do seed42 (`E040/g0.75`, `E040/g1.5`): checkpoint inferior (seed42, β=0,1); γ=0,5 e 1,25 já mapearam a curva.
- seed43 β=0,001 (`E040/seed43_g1_beta0/`): praticamente igual a β=0,01 (diferença só de amplitude).
- E045 seeds 42/44/45/53: abordagem negativa no LB (52,1 vs 54,38).
- E049 A1/A2/A3 e E053 M0/M1f: gates locais negativos; M1 representa a família.
- E052 d64_h4_l1_seed43 e d16_h2_l1_seed50: 64/4/1 empata com o small na val loss; 16/2/1 subajusta (val loss pior em todas as seeds). Decisão do responsável em 2026-10-20.
- E038 large β=0,1 (`E038/final_large_beta0.1_seed42_n1500/`): pipeline antigo (β=0,1, representação E037), sem LB registrado; perguntar ao responsável se foi submetido antes de qualquer ação.

## Pendente: γ por grupo pela concordância entre checkpoints (tática 1, registrada em 2026-10-21)

Após E054 (perfil local, negativo) e E055 (continuidade, neutro). Ideia: usar os 24 checkpoints de encoder/K-means compartilhados (seeds 42–65) e, por grupo, a razão sinal/ruído do deslocamento E9.5→E10.5 previsto: SNR_k = ‖média dos deltas‖² / variância entre seeds. Grupos com seeds concordantes recebem γ maior; discordantes são atenuados (shrinkage tipo James–Stein), p.ex. γ_k = γ_LB·r_k com r_k ∝ SNR_k/(SNR_k+λ) e média ponderada 1. Pré-registrar λ e a forma antes de calcular; gate: correlação baixa com perfis E054/E055 e separação de grupos raros (E055 confundiu continuidade com tamanho do grupo). Critério: LB > 56,81. Uma submissão.

> **Nota E064 (2026-11-01):** a seção "Não vale submeter" se baseava no proxy local antigo. Com o score do E063, use os resultados do E064 para decidir a fila.

## Fila E12.5 após E086 (2026-11-10, não executada)

**Estado.** 1ª submissão oficial: `E080/prod_g1_g1_p15_none` → **68,93** (DE 65,8 / direção 73,5 / MMD 68,0 / variograma 68,5). Candidata mais provável para a 2ª (escolha do responsável, ainda **não submetida**): `outputs/population_transformer/E086/arms/mid15/e12_5_dissection_mid15_1500.h5ad` (SHA-256 `0adf78f6…f717257`; γ_center 1,5, gate de linhagem all com fator 0,5, filtro de dissecção com tecido ao redor de peso 0,15). Alternativas: `E086/arms/partial`, `E086/arms/strong`, `E085/prod_g1.5_all_f0.5` (sem filtro). Prazo final 2026-12-02. Problema central: não há métrica para o E12.5; cada mudança abaixo deve ganhar uma métrica antes de entrar numa submissão.

**Fatos que motivam a fila** (ver E083–E086 e a pesquisa de protocolo no STATUS):
- O E12.5 foi dissecado "more specifically, with most of the surrounding tissue removed"; E8.5–E10.5 com tecido ao redor. Dados são núcleos (10x Multiome).
- Tecido ao redor pelos rótulos oficiais: 38% (E8.5) → 30% (E9.5) → 22% (E10.5); o modelo prevê 27–30% no E12.5.
- O "sangue" previsto é sobretudo globina somada pelo decoder a células de outros tipos (rótulo Blood 4–5% vs globina ≥5% em 15–36%).
- γ é a única alavanca conhecida de MMD/variograma (E081); ensemble de seeds não ajuda em 2 passos (E082).
- O painel T1:test não publica âncoras nem o estágio de referência do DE: notas E12.5 e E10.5 não são comparáveis.

### 1. E087 — Ensaio de dissecção (prioridade; dá a métrica que falta)
**Hipótese.** Num alvo com menos tecido ao redor, o filtro de dissecção aplicado a células *geradas* melhora a nota, e existe um peso robusto ao valor real desconhecido.
**Desenho.**
- Alvos simulados: E10.5 real com tecido ao redor reduzido pelos rótulos oficiais a 0%, 5%, 15% e original (22%), mantendo o sangue real.
- Previsões: proxy de 2 passos (E8.5 → E9.5 → E10.5) da receita da 2ª submissão (γ 1,5, gate all, f0,5), geradas com 5.000 células e filtradas pelo mesmo classificador do E086 com pesos {1; 0,25; 0,15; 0}.
- Pontuar todas as combinações no `score_e105_local` contra cada alvo simulado. Ajustar o scorer para aceitar o alvo simulado sem mudar o comportamento padrão.
- Seed 53 primeiro; se o sinal for claro, as 11 seeds do E081.
**Mede.** Se o classificador em células geradas atrapalha; quanto vale (em MMD/DE/direção) errar a composição por X pontos; qual peso é robusto entre os alvos; se 75 é plausível por esse caminho.
**Limitação.** O alvo simulado usa o mesmo mapa de classes do filtro, então o ensaio tende a favorecê-lo. Mede a mecânica e o tamanho do efeito, não se o E12.5 real é assim.

### 2. Variantes do filtro sugeridas na revisão (Fable 5.2)
- Pericárdio é citado no protocolo como estrutura ao redor, mas está em "ambíguos" com peso 1. Testar pericárdio e pSHF/aSHF com peso reduzido, mantendo endotélio, macrófago e NCC (que tendem a crescer no E12.5).
- Avaliar no E087, não por plausibilidade.

### 3. Globina falsa do decoder
Mesmo com gate f0,5, 10–15% das células previstas têm globina ≥5% sem serem sangue. Opções:
- gate decidido pelo rótulo do classificador (sangue de verdade) em vez do limiar de globina da âncora;
- fator menor que 0,5 combinado com mais sangue pela composição.
Medir no E087, com alvos simulados que mantêm o sangue real.

### 4. Separar γ e filtro
O filtro só muda quais células entram; a maturação dentro de cada tipo vem do γ. No E087, cruzar γ {1; 1,5; 2} com os pesos do filtro para ver se o ótimo de γ muda quando a composição está corrigida.

### 5. Fechamento
Escolher a combinação final (γ, gate, fator, peso do filtro) pela robustez entre os alvos simulados do E087, sob regra declarada antes de olhar. Comparar com a mid15 já salva e decidir a 2ª submissão.

