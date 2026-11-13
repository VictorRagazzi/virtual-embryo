# Arquivo morto — STATUS até 2026-11-10

Criado em 2026-11-11 a partir de `docs/STATUS.md`. Texto literal das seções antigas (estado atual de outubro, marcos M0–M5, autorizações e decisões de setembro/outubro, comunicações do projeto, bloqueios, decisões abertas). As entradas datadas de 2026-11-01 em diante permanecem em `docs/STATUS.md`.

---

## Estado atual

**Marco ativo:** M5/M7 — E038 deltas e saída celular dentro dos grupos

**Situação:** E038_CONCLUÍDO_PARCIAL — saída celular melhora DE/variograma; large melhora direção, mas MMD piora frente à referência small. Deltas aprendidos são quase uniformes por grupo.

**Última atualização:** 2026-10-20

**E040 (2026-10-15):** LB parcial: seed43 = **54,38 (novo melhor)**, γ1,25 = 51,30, γ1 = 51,04, γ0,5 = 49,74; checkpoint domina γ; hipótese pré-registrada: val loss ordena o LB (seed44/45 devem ficar < 51). Arquivos — 7 arquivos E10.5 em `outputs/population_transformer/E040/` (γ∈{0,5; 0,75; 1,25; 1,5} no checkpoint E036 e seeds de modelo 43/44/45 em γ=1); γ=1 reproduz E036 bit a bit; detalhes e manifesto em `docs/EXPERIMENTS.md`. LB e040_seed43_g1.25_beta0.01: 56.8065. LB e040_seed43_g1_beta0: 55.5896. LB e040_seed43_g1.5_beta0.01: 57.0748. LB e040_seed43_g2_beta0.01: 57.2982. LB e040_seed43_g2.5_beta0.01: 56.1462. LB e040_e052_d32_h4_l1_seed51_g2_beta0.01: 53.2158.

**E044 (2026-10-19):** treino com reamostragem + zero-init + validação em 10 subamostras (24 seeds). Pré-registrado (250/25): critérios NÃO atendidos (sd da val 2,7e-4 vs 1,6e-4 antigo; dispersão de centros 0,13 vs 0,53 e mediana 0,00187 ok); suplemento post hoc 500/100 atende os três critérios mas não convergiu. Nova métrica não reproduz a ordem do LB nas seeds antigas (Spearman 0,90→0,20). Arquivos N1 seed48, N2 seed63 (+ S1 seed55, S2 seed52) em `outputs/population_transformer/E044/files/`, aguardando leaderboard; ver `docs/EXPERIMENTS.md`. **LB:** seed55_500 47,1; seed52_500 48,0; seed48 45,0 — NEGATIVO: melhor ajuste E8.5→E9.5 piora E10.5; regra 'menor val loss' do E043 invalidada; melhor segue seed43 (54,38). LB E043 seed53 β=0,01 γ=1: 54,01.

**E045 (2026-10-19, em andamento):** loss de direção no espaço de 32.285 genes implementada (`gene_space_loss.py`, `--gene-direction-weight`); λ=0 reproduz seed43/E040 bit a bit; sondagem: modelos antigos têm 1−cos gênico ≈0,8 (teto oráculo 0,445); λ cresce → gene cai, state sobe. λ=0,01 e checkpoint por `state_loss` (decisão do responsável); 5 seeds (42/43/44/45/53) treinadas e arquivos E10.5 válidos em `outputs/population_transformer/E045/files/`, **LB seed43: 52,1** (49,1/54,3/59,9/41,4) vs 54,38 antigo, pior nos 4 componentes. CONCLUÍDO_NEGATIVO, sem submeter as demais seeds. Ver E045 em `docs/EXPERIMENTS.md`.

**E046 (2026-10-19, concluído, NEGATIVO):** calibração do score local. Mapeamento oficial para a escala do LB encontrado (fórmula de skill, copy_last = 50). 13 checkpoints x 8 alvos disjuntos x 3 seeds de geração: ICC do total 0,88 (confiabilidade 0,97 com R=8,G=3), mas Spearman local x LB do total 0,02 (igual ao alvo único); sem E044, -1,0 (n=5). O local é preciso e mede o ajuste E8.5→E9.5, não o E10.5; não usar para selecionar. Flag `--generation-seed` adicionada (padrão bit a bit idêntico). Próximo: passo 3 (backtest D003–D011). Ver `docs/EXPERIMENTS.md`.

**E048 (2026-10-19):** backtest de extrapolação na série `_ex` INVIÁVEL. Plataforma 37× maior que a mudança oficial, continuidade nula/negativa, tendência nunca bate copy_last e composição instável. Não há juiz local de extrapolação; o LB E10.5 é o único seletor. Ver E048 em `docs/EXPERIMENTS.md`.

**Teste β no seed43 (2026-10-20, sem nova versão):** β=0,01 nas ativações em zeros, demais configurações iguais ao seed43_g1 → **LB 55,21 (novo melhor)**, 49,7/57,8/60,3/51,2 (variograma +4,6 vs 54,38). Arquivo `outputs/population_transformer/E040/seed43_g1_beta0.01/e10_5_small_zero_0.01_1500.h5ad`. β=0 e β=0,001 gerados (`E040/seed43_g1_beta0/`), não submetidos; o local prevê β=0 pior. Com checkpoint fixo, o local acertou o sinal dos componentes nas mudanças de β (n=2). Ver "Teste adicional de β" no E040 em `docs/EXPERIMENTS.md`.

**E052 (2026-10-20, aguardando LB):** Transformers menores que o small no pipeline do 55,21 (β=0,01, γ=1), 10 seeds cada. Val loss mediana: small 0,0069; 32/4/2 0,0053; 32/4/1 0,0052; 64/4/1 0,0069; 16/2/1 0,0078. Modelos d32 não convergem em 250 épocas. Sanidade 64/4/2 reproduz o 55,21 bit a bit. 4 arquivos E10.5 (menor val loss por arquitetura) em `outputs/population_transformer/E052/final/`. Ver E052 em `docs/EXPERIMENTS.md`. LB e052_d32_h4_l2_seed51: 51.4142. LB e052_d32_h4_l1_seed51_forced: 52.9571.

**E049 (2026-10-20, CONCLUÍDO_NEGATIVO local):** geração em três classes por entrada (512 / zeros fora / expressos fora) com regressão por correlação nos expressos fora dos 512. Localmente (checkpoint seed43, β=0,01 fixos) copiar a âncora ou usar a regressão piora variograma (0,000975 → 0,001049/0,001038), direção (−14%) e MMD; zerar os zeros fora dos 512 piora mais. R² da regressão mediano 0,066. Gate falhou; E10.5 não gerado; melhor segue seed43 β=0,01 (55,21). Ver E049 em `docs/EXPERIMENTS.md`.

**E050 (2026-10-20, análise, NEGATIVO):** correlação gene fora dos 512 × 512 é estável entre E8.5 e E9.5 (mediana 0,57, igual a duas amostras de E9.5) e é estrutura entre grupos. A predição A0 preserva quase tanto quanto células reais sem mudança (0,399 vs copy_last 0,416, mesmo n); a lista de 'quebradas' é sobretudo ruído de amostra. Ajuste manual por correlação não justificado.

**E051 (2026-10-20, análise):** o erro de variograma local é de marginais por gene. Trocar as marginais da predição pelas do alvo, mantendo o posto das células, leva o VS de 0,000975 a 0,000061; o piso de duas amostras reais é 0,000349. O ganho de β=0,01 é compensação de sub-dispersão por ativações minúsculas, não zeros corretos. Próxima alavanca: prever marginais por gene para E10.5 (mapeamento de quantis).

**E058–E060 (2026-10-21):** últimas 3 submissões: medium γ2 (E058), seed53 γ2 (E059), perfil E057 em nível 2 (E060).

**E059 (2026-10-21):** seed53 γ=2 β=0,01 → 56,53 (+2,52 sobre γ=1): ganho de γ=2 generaliza. LB e059_seed53_g2_beta0.01: 56.5337.

**E063 (2026-10-27):** LB T1:val reproduzido localmente com o E10.5 liberado (`data/E105.h5ad`): subamostra 10% por estágio + `split_half` do alvo (1.249 células), seed 0; reproduz as 6 âncoras oficiais e as 3 submissões em disco (E060 58,2302; E061 52,5650; E062 50,8304) nos 4 componentes. Scripts: `src/scripts/score_e105_local.py` (`--full` = arquivos completos) e `src/scripts/score_local.py` (master, `c5ff390`). Substitui o proxy E46; cuidado com sobreajuste ao alvo fixo; E10.5 só para avaliação local. Ver E063 em `docs/EXPERIMENTS.md`. **Validação ampliada (2026-11-01):** 16 de 18 submissões (SHA idêntico) batem com o LB, erro máximo 0,00005 no total e nos componentes, mesma ordem; testado só com 1.500 células.

**E062 (2026-10-26):** PCA linear seed43 γ=1 β=0,01 sem perfil → **50,83** vs Nyström nas mesmas condições 55,21: **−4,38, NEGATIVO**. Efeito isolado do encoder ≈ −4,4 dos −5,67 do E061; Nyström mantido. LB e062_linearpca_seed43_g1_beta0.01: 50.8304.

**E061 (2026-10-26):** E060 refeito com PCA linear sem Nyström (24 checkpoints, perfil E057×2, seed43 β=0,01) → **52,57: NEGATIVO** (−5,67 vs 58,23, perda em todos os componentes). Nyström mantido; melhor segue E060. LB e061_linearpca_seed43_inv054_lb2_beta0.01: 52.565.

**E060 (2026-10-21):** perfil E057 × 2 (γ_k = 2·r_k), seed43 β=0,01 → **58,23 (NOVO MELHOR)**, ganho em todos os componentes. Arquivo `outputs/population_transformer/E060/seed43_inv054_lb2_beta0.01/e10_5_small_zero_0.01_1500.h5ad`. LB e060_seed43_inv054_lb2_beta0.01: 58.2302.

**E058 (2026-10-21):** medium (seed43, val 0,0104) γ=2 → 47,03: NEGATIVO. LB e058_medium_seed43_g2_beta0.01: 47.0293.

**γ global seed43 β=0,01 (2026-10-21):** 1,5 = 57,07; **2 = 57,30 (novo melhor)**; γ=2,5 = 56,15 (pico em 2); d32_h4_l1 seed51 γ=2 = 53,22. Melhor: seed43 γ=2 (57,30).

**E057 (2026-10-21, post hoc):** perfil E054 invertido (1/r_k), seed43 β=0,01 → **LB 56,97 (novo melhor, +0,16 sobre 56,81)**; post hoc, confirmar com regra pré-registrada. **E056 (2026-10-21):** γ por concordância entre checkpoints NÃO submetido: gate reprovado (Spearman 0,53 com E055, 0,83 com E054). Ver E056/E057. LB e057_seed43_inv054_lb1.25_beta0.01: 56.9657.

**E055 (2026-10-21, NEUTRO):** γ por grupo pela continuidade da trajetória (cos previsto E9.5→E10.5 × observado E8.5→E9.5), seed43 β=0,01. LB 56,79 vs 56,81 (empate; direção/MMD sobem, DE/variograma caem). Ver E055. Pendente: tática 1 (concordância entre checkpoints) em `docs/NEXT_STEPS.md`.

**E054 (2026-10-21, análise):** γ por grupo. γ_k* local estável entre 24 checkpoints (Spearman 0,71), mas nível absoluto local ≈0,4 contradiz o LB e o ganho held-out sobre γ global é +1,8 p.p. Candidata γ_k = 1,25·r_k (seed43, β=0,01) gerada em `outputs/population_transformer/E054/seed43_groupgamma_lb1.25_beta0.01/`; critério LB > 56,81 NÃO atendido (56,02, pior nos 4 componentes); NEGATIVO, melhor segue γ1,25 seed43 β=0,01 (56,81). Ver E054. LB e054_seed43_groupgamma_lb1.25_beta0.01: 56.0249.

**E053 (2026-10-20, local, NEGATIVO no gate):** mapeamento por quantis das marginais por gene (composição por grupo + mudança média dividida entre fração expressa e nível, α≈0,8 calibrado em E8.5→E9.5). Variograma piora em todos os braços (A0 0,000975; M0 0,001045; M1 0,001215); M1 eleva DE (0,371→0,452) e direção (0,382→0,450), mas piora MMD e energia. Sem E10.5 gerado. Numeração: E052 é de outro agente. **Responsável decidiu submeter M1 (sondagem).** Fila de submissões pendentes (M1, E052, γ=1,25 no seed43, β=0) com comandos em `docs/NEXT_STEPS.md`. LB e053_m1_shift_seed43: 55.6221.

## Objetivo do marco atual

Avaliar a mudança E8.5→E9.5 por pares de grupos K-means compartilhados, sem pareamento celular, usando somente dados oficiais.

## Próxima ação autorizada

Entregar resultados locais E038 e preservar E036 (total51,00 informado). Large domina medium nas quatro métricas locais; small tem maior DE; nenhum passa gate conjunto frente a summary_small por MMD. Saída realmente celular, mas variação intragrupo dos deltas representa menos de0,031% da energia total, indicando sobretudo translações de grupos. Próxima hipótese proposta: melhorar a informação residual/escala das queries antes de alegar modelagem de estrutura interna; ainda não executada. O responsável autorizou gerar uma candidata E10.5 large de 1.500 células, beta0,10/seed42, mantendo checkpoint e representação congelados; arquivo gerado e validado em `outputs/population_transformer/E038/final_large_beta0.1_seed42_n1500/e10_5_delta_cells_large_beta0.1_1500.h5ad`. O gate científico parcial permanece registrado.

## Não autorizado

- baixar datasets externos;
- integrar ou trocar checkpoints do scGPT sem atualização prévia de `DATA_POLICY.md`;
- usar E10.5 real para treino, seleção ou correção sem autorização e registro explícitos;
- reorganizar ou excluir abordagens existentes.

## Autorização operacional de 2026-09-24

O responsável autorizou explicitamente implementar e treinar o Transformer temporal apesar dos gates científicos negativos de M1/M3. Esses gates permanecem limitações documentadas, não bloqueios operacionais acadêmicos. E012/E013 permanecem diagnósticos vazados e não sustentam alegação de generalização. Não serão baixadas novas fontes nem introduzido outro foundation model.

## Decisão de proveniência de M001 em 2026-09-24

O responsável autorizou M001 para a candidata de submissão, aceitando explicitamente o risco residual decorrente da ausência de manifesto completo das aproximadamente 1,8 milhão de células cardíacas normais do CellxGene Census descritas publicamente. A proveniência não é considerada perfeita nem integralmente auditada; contudo, artefatos derivados deixam de ser automaticamente não submetíveis por esse único motivo.

## Fatos conhecidos

- treino oficial: E8.5 e E9.5;
- alvo de validação: E10.5;
- alvo final: E12.5;
- modalidade: scRNA, sem coordenadas espaciais;
- transcriptoma esperado: 32.285 genes;
- arquivos informados: `data/E85.h5ad` e `data/E95.h5ad`;
- ambiente Python gerenciado com `uv`;
- há abordagens históricas de PCA, clustering, scGPT/Mouse Geneformer e MOSCOT/OT, mas a nova abordagem usará apenas scGPT como fonte de embeddings (superado por D-ENC-001: desde E028 o encoder efetivo é Nyström-RBF + PCA 32D; scGPT fica como histórico/ablação);
- existe uma instância local do Ollama com Qwen 3.2 disponível como auxiliar opcional para tarefas simples de código; porta e tag exatas ainda devem ser confirmadas sem expor segredos;
- o scorer local usa alvo e referência conhecidos apenas como pseudoavaliação.

## Pontos que M0 deve confirmar

- [x] Os caminhos e nomes reais dos arquivos.
- [x] Shapes de E8.5 e E9.5.
- [ ] Escala e normalização efetivas — indício de log1p, sem metadado confirmatório.
- [x] Esparsidade e dtype.
- [x] Ordem e identidade dos genes.
- [x] Campos de `obs`, `var`, `obsm`, `layers` e `uns`.
- [x] Scripts que realmente existem versus descrição histórica.
- [x] Comandos que executam no ambiente atual.
- [x] Resultados dos baselines existentes.
- [x] Testes presentes e ausentes.
- [x] Estado do Git e mudanças não relacionadas que devem ser preservadas.

## Decisões abertas

| ID | Questão | Opções | Momento da decisão |
|---|---|---|---|
| Q001 | Arquitetura do decoder scGPT → expressão | começar pelo mais simples; adicionar perdas populacionais depois | após M0 |
| Q002 | Checkpoint/dimensão do scGPT | identificar e auditar a versão existente | M0/M1 |
| Q003 | Número de grupos | 50, 100 ou 200 | M2 |
| Q004 | Ajustar o scGPT ou mantê-lo congelado? | congelado inicialmente | M6 |
| Q005 | Dados temporais externos | definir após política e inventário | M4 |
| Q006 | Como acessar o Ollama local? | confirmar `OLLAMA_BASE_URL` e `OLLAMA_MODEL`; uso sempre opcional | M0 |

## Trabalho concluído

- M0 — Auditoria, reprodutibilidade e baselines: concluído em 2026-09-23. Ver `docs/M0_AUDIT.md`, `docs/M0_AUDIT.json` e E001.
- M1 — Gate de proveniência: identidade do checkpoint local confirmada em 2026-09-23; em 2026-09-24 o responsável aceitou formalmente o risco residual e autorizou M001 para candidata de submissão. Ver `docs/M1_PROVENANCE.md` e `docs/DATA_POLICY.md`.
- M1 — Round-trip: E007–E013 extraíram embeddings 512 e decodificaram 32.285 genes com encoder congelado. O decoder cru de E011 mantém variância de apenas 0,0760. E012/E013 são diagnósticos explicitamente vazados: E013 recupera o alvo por resíduo-oráculo, com métricas ~perfeitas, mas não mede generalização. Por autorização explícita do responsável, isto libera apenas M2 exploratório. Ver `docs/M1_ROUNDTRIP.md`.
- M2 — E014 auditou D003–D011, cacheou 44.084 CLS 512, comparou MiniBatchKMeans K=50/100/200 em seeds 42/43/44 e serializou tokens/resíduos. K=50 teve o maior ARI médio (0,4248), mas a estabilidade é apenas moderada. Ver `docs/M2_POPULATION_TOKENS.md`.
- M3 — E015 reextraiu embeddings compatíveis com E011 e reconstruiu E9.5 conhecido com K=50. Centros + resíduos produziram 506/512 expressões únicas, mas preservaram só 7,7% da variância e não superaram centroides em pseudobulk/MMD. Gate não atendido; ver `docs/M3_KNOWN_POPULATION.md`.
- M4/M5 — E016 transferiu resíduos de expressão E8.5→E9.5 e recuperou razão de variância 0,9517 com RFF-MMD 0,0106. E017 estabeleceu baselines temporais; E018 treinou Transformer/MLP no holdout D011, mas copy-last venceu no erro agregado (0,00372 vs. 0,00941 MLP e 0,01976 Transformer). Ver `docs/M5_TEMPORAL_TRANSFORMER.md`.
- M5/M7 exploratório — E019 reajustou o Transformer nas janelas D003–D011 e gerou três arquivos E10.5 de 512 × 32.285 sem consultar E10.5 real. Todos passam o contrato estrutural; a variante principal é decoder + resíduo E9.5. Artefatos: `/tmp/ve-m7/E019/`.
- M5/M7 — E020 executou a busca pesada e gerou três populações de 2.500 células. Todas as configurações perderam para `copy_last` no holdout; a melhor teve ganho relativo `-0,2861`. O retreino final antigo registrava o índice da época como validação, falha corrigida no início de E021.
- M5/M7 — E021 implementou a Estratégia A completa. No pseudo-holdout E8.25→E8.5 com 1.024 células, seed 42 e 32.285 genes, `α_expr=0,25`/`α_prop=0,25` melhorou simultaneamente DE `0→0,0917`, direção `0→0,1261`, MMD `0,06525→0,06169`, variograma `0,001260→0,001256` e erro de pseudobulk `0,1063→0,1049`. As seeds 43/44 recuperaram direção, mas não repetiram melhora conjunta, logo a estabilidade é parcial. A candidata E10.5 tem 2.500 células únicas e 87,72% de zeros.
- Leaderboard E021 informado pelo responsável: `de_score=38,8`, `de_direction=51,4`, `mmd_u=48,4`, `variogram=48,5`. Score ponderado pelas proporções da Task 1: `46,77`, contra `41,21` da submissão E020 anterior e `50,00` do copy-last. A melhora foi +0,9/+5,2/+9,6/+5,8 pontos por componente; distribuição e variograma ficaram próximos do baseline e direção o superou.
- M5/M7 — E022 adicionou loss assinada up/down nos cortes top-50/100/250/500/1.000 e testou pesos 0,05/0,1/0,2 no protocolo fixo de 512 células. O melhor peso 0,2 obteve DE `0,0190`, direção `0,1642`, MMD `0,07804` e variograma `0,001407`, todos piores que E021 exceto frente ao copy-last em direção. E022 foi rejeitado e não gerou nova candidata E10.5.
- M5/M7 — E026 reduziu o peso estrutural para 0,1. DE subiu para `0,0762`, mas direção/MMD/variograma regrediram; configuração rejeitada na triagem de 512 células.
- M5/M7 — E027 testou substituir scGPT por Nyström-RBF + PCA 32D (rejeitado em E027; adotado de fato a partir de E028 e formalizado em D-ENC-001 de 2026-10-15) e comparou resumos K-means com células individuais. Células cruas + resíduo elevaram DE a `0,0952`, mas direção caiu a `0,0576`, MMD subiu a `0,12592` e variograma a `0,007172`; nenhuma variante superou E021. Ver `docs/E027_NONLINEAR_PCA_RAW_CELLS.md`.
- M5/M7 — E028 removeu todos os `_ex` e mediu E8.5→E9.5 em células reservadas. O deslocamento médio venceu Transformers pequeno/médio/grande; DE caiu `0,62→0,44→0,42→0,32` e MMD subiu `0,0301→0,0411→0,0504→0,1106`. O teste mede capacidade na transição conhecida, não E10.5. Ver `docs/E028_OFFICIAL_ONLY_CAPACITY.md`.
- M5/M7 — E029 corrigiu a unidade de treino para pares de grupos K=32 compartilhados. O delta direto por grupo obteve DE/direção `0,6129/0,5140`; o Transformer pequeno `0,4516/0,4778` e melhor MMD `0,01676`. Médio/grande pioraram. Ver `docs/E029_GROUPED_OFFICIAL_TRANSITION.md`.
- M5/M7 — E029 gerou duas candidatas E10.5 de 2.500 células, `group_delta` e `small`, a partir de âncoras E9.5 e sem acesso ao alvo. Ambas passam contrato e `log1p(CP10k)`; a variante `small` tem máximo alto (`9,0876`) e é a extrapolação mais agressiva.
- Leaderboard E029 informado pelo responsável: delta `44,8/56,5/54,0/34,4`; small `46,3/58,0/54,6/30,8` para DE/direção/MMD/variograma. Ponderados `48,405/48,615`; variograma é o único componente muito abaixo do baseline.
- M5/M7 — E030 substituiu o decoder final por células E9.5 ancoradas e delta gênico esparso, sempre para delta/small/medium. Seis candidatas de 2.500 células passam contrato; zeros retornaram a 87,7–87,9%, contra 59,9–61,5% no decoder PCA.
- Leaderboard E030 small informado pelo responsável: escala 0,125 obteve `38,9/52,2/49,5/48,1` e escala 0,25 `39,7/52,7/49,9/48,0` em DE/direção/MMD/variograma. O variograma foi recuperado, mas DE/direção/MMD regrediram frente ao E029.
- M5/M7 — E031 permitiu ativação de no máximo 256 zeros/célula, somente por ganho de prevalência dentro do mesmo grupo e suporte conjunto de doador E9.5. Em 512 células, direção e variograma melhoraram nos três modelos frente à ancoragem rígida; DE melhorou em delta/small e empatou no medium. Os gates passaram e o trio final de 2.500 células tem 86,99–87,11% de zeros, 2.500 perfis únicos e contrato válido.
- Leaderboard E031 informado pelo responsável: `40,5/53,2/49,6/46,8` em DE/direção/MMD/variograma. DE foi parcialmente recuperado, mas MMD continuou abaixo do E029.
- M5/M7 — E032 voltou à geometria E029 e reduziu apenas a mudança positiva do decoder em zeros suportados. Beta 0,20 manteve 72,2–74,2% de zeros, melhorou fortemente variograma e preservou/melhorou MMD, mas `group_delta` reteve somente 87,8% da direção contra gate de 90%. Resultado parcial; nenhuma candidata de 2.500 foi gerada.
- Leaderboard da candidata excepcional E032 small beta 0,20: `45,5/54,9/56,1/43,1`; melhor MMD observado e forte recuperação de variograma frente ao E029.
- M5/M7 — E033 treinou o trio em nove combinações PCA×K usando transições `_ex`. PCA64/K64 `group_delta` foi o melhor compromisso `_ex` (`0,3710/0,4109/0,02012/0,000915` local), mas perdeu DE/direção para official-only. Nenhum Transformer `_ex` superou E032; resultado negativo por mudança de domínio.

## Bloqueios

- E023: 32+16 e 32+32 DE pioraram DE/direção/MMD/variograma frente ao E021; 64 gerais é inviável na matriz atual de apenas 37 deltas. Sem nova candidata, sem confirmação 1.024 ou estabilidade 43/44, pois o gate inicial falhou. Ver `docs/E023_HYBRID_PROGRAMS.md`.

- M001 / scGPT heart local: permitido por decisão explícita do responsável; a ausência de manifesto completo permanece risco residual documentado, não bloqueio automático.
- Normalização oficial: os dois `.h5ad` não trazem metadado que confirme o método/fator; a faixa é somente compatível com log1p.
- Suíte histórica: `tests/test_mouse_geneformer.py` e `tests/test_subset_heart.py` não coletam porque os módulos que importam não existem na árvore atual. O contrato M0 novo passa, mas o problema deve ser decidido antes de tomar a suíte completa como gate.
- Gate científico M1: a melhor configuração sem vazamento preserva apenas 12,8% da variância média por gene da validação (E009); E011 com perda de covariância atingiu somente 7,60%. E012/E013 são vazados e não resolvem esse gate. Por autorização explícita de 2026-09-24, isso permanece limitação científica, mas não bloqueia o Transformer exploratório.
- Gate científico M3: centros + resíduos preservam a variância latente, porém E011 reduz a razão de variância final a 0,0772 e não melhora pseudobulk/MMD contra centroides. Por autorização explícita de 2026-09-24, isso permanece limitação científica, mas não bloqueia o pipeline acadêmico ponta a ponta.

## Comunicação do projeto — 2026-09-29

V001: animação explicativa de E029–E034 criada por solicitação do responsável. Fonte editável em `videos/virtual_embryo_E029_E034/`; filme e validação em `outputs/animation_E029_E034/`. Duração 5 min 02 s, 1280 × 720, 30 fps, narração em português, 101 legendas e trilha original. Check de runtime/layout/contraste passou; movimento e seek reverso conferidos nas 12 sequências. Ver registro de comunicação em `docs/EXPERIMENTS.md` e README da composição.

Esta produção não avança o marco M5/M7 nem altera as conclusões de E029–E034. Os scores E033/E034 da apresentação são rotulados como informados nessa fonte; E032 mantém sua ressalva de candidata excepcional fora do gate comum.

## Comunicação do projeto — 2026-10-01

V002: anúncio de 48 segundos, Full HD, 30 fps, sem narração, sobre a aplicação da candidata E032 à previsão de populações celulares para pesquisa. Fonte em `videos/virtual_embryo_E032_ad/`; entrega e validação em `outputs/animation_E032_ad/`. Oito sequências animadas, efeitos sonoros originais e texto breve. Check passou sem erros/avisos, 48 verificações de contraste e oito testes de movimento/seek reverso. V001 e o marco científico permanecem preservados. Score 50,6 e baseline 50,0 contextualizados; candidata excepcional e cenários conceituais identificados. Ver registro V002 em `docs/EXPERIMENTS.md`.


## Comunicação do projeto — 2026-10-05

V003: vídeo científico explicativo de dez cenas sobre a evolução até E32, com configuração executada confirmada (small/PCA32/K32/beta0,20), resultados reais, curvas de treino e contagem comparável de zeros. Fonte e roteiro em `videos/virtual-embryo-e32-explainer/`; MP4, ZIP e validações em `outputs/animation_E32_explainer/`. Duração 3min56s, 1920×1080, 30 fps, 79 legendas, sem áudio. Check passou sem erros/avisos, dez cenas passaram movimento e seek reverso e a decodificação integral dos 7.080 quadros passou.

Mantém distinção entre avaliação local E9.5 e scores informados das candidatas E10.5. E32 permanece candidata excepcional fora do gate conjunto. Grid E34 mostra apenas dois pontos com artefatos disponíveis; sete pendências registradas, sem inventar resultados. A revisão automática bloqueou envio do roteiro ao Edge TTS; foi escolhida a alternativa local de legendas/roteiro. Ver V003 em `docs/EXPERIMENTS.md`. Marco científico M5/M7, checkpoints e V001/V002 preservados.

## Comunicação do projeto — 2026-10-06

V004: apresentação convencional de 15 slides em português, 16:9, com E32 principal (small/PCA32/K32/beta0,20 confirmado pela configuração executada). HTML editável offline, PDF com uma página por slide, roteiro, CSVs e fontes em `presentations/virtual_embryo_E32/`; pacote em `presentations/virtual_embryo_E32.zip`. Todos os slides renderizados e inspecionados; navegação, layout e paginação verificados. Sem treinos, novas inferências, scorer ou alteração de dados/checkpoints. As limitações de E32 e sete artefatos faltantes E34 permanecem explícitas. Marco científico M5/M7 preservado. Ver V004 em EXPERIMENTS.

## Continuação autorizada E038 — candidata small

Solicitada população E10.5 small com1.500 células, mantendo beta0,10/seed42 e protocolo large; arquivo salvo e validado em `outputs/population_transformer/E038/final_small_beta0.1_seed42_n1500/e10_5_delta_cells_small_beta0.1_1500.h5ad`. Replay small exato,1.500 perfis únicos,32.285 genes e contrato técnico atendido. Sem retreino; não altera conclusão científica parcial nem candidata E036 de referência.

## Análise E039 — 2026-10-15

E039 (sem treino) comparou métricas locais veckit E8.5→E9.5 com os scores do leaderboard (n≈10, baixo poder): só `de_direction` local prediz a direção do LB (rho 0,95); DE local ~0 (rho 0,02); nenhuma métrica local prediz o total (|rho|≤0,40, p>0,25). Não selecionar candidatas por métrica local isolada. Ver `outputs/analysis/E039/` e `docs/EXPERIMENTS.md`.

## Decisões e ações de 2026-10-15

- **D-ENC-001:** o responsável formalizou Nyström-RBF + PCA 32D como encoder do pipeline de submissão (efetivo desde E028); scGPT/M001 fica como histórico/ablação e fora de submissão sem nova decisão. Ver `docs/ARCHITECTURE.md` §2.0 e errata em `docs/EXPERIMENTS.md`.
- **D012 / GSE150817 (Feulner et al. 2024):** registrado em `docs/DATA_POLICY.md` e baixado com autorização do responsável para `data/external/GSE150817/` (SHA-256 em `SHA256SUMS`). Estágios E14.5–P7, todos permitidos pelas regras oficiais (dados após E13.5, com declaração obrigatória na submissão). Pendências: genótipo das réplicas E14.5 (origem GSE109247, que contém KO de Adamts19) e contagem 67.330 vs 49.769. Ainda não usado em nenhum experimento.
- **opencode/DeepSeek:** autorizado como auxiliar externo com `opencode.json` restritivo; regras em `AGENTS.md`. Negações de `.env`, `outputs/`, shell e escrita verificadas em teste.
- **E040 adiado** pelo responsável; desenho e fila em `docs/NEXT_STEPS.md`.
- **Próxima ação sugerida:** auditoria de D012 (E041 em `docs/NEXT_STEPS.md`), aguardando liberação.

## Auditoria E041 — D012 / GSE150817 (2026-10-15)

E041 (sem treino) auditou D012: 67.330 células × 23.249 genes (UMI crus, símbolos MGI), 19.320 genes em comum com os 32.285 oficiais (59,8%; HVG-2000: 76,6%; top-500 mudando: 494). 49.769 do GEO **não reproduzido** (arquivo já filtrado). Offset de plataforma Drop-seq vs oficial muito maior que a mudança E8.5→E9.5 (1−r E9.5↔E14.5 = 0,18 vs 0,006); correlação Δ(E9.5−E8.5) vs Δ(E14.5−E9.5) r=0,20 (top-500: 0,31), ≈0 após remover o offset comum. Cache derivado em `data/external/GSE150817/derived/`. Ver `outputs/analysis/E041/` e `docs/EXPERIMENTS.md`. Nenhum modelo usa D012 ainda.

## E042 — Interpolação com deslocamento D012 E14.5 (2026-10-15)

Teste local E8.5→E9.5 sem usar E9.5 em nenhum braço: A3 (mapeamento por quantil) vence a regra pré-registrada (direção local 0,274 vs 0 de A0; MMD 0,0363 vs 0,0389), com A2 empatado (0,267); variograma piora; ambos muito abaixo do modelo E035 (direção 0,445). Geradas e validadas duas candidatas E10.5 de 1.500 células (E036 β0,10 + shift A3; copy_last E9.5 + shift A3) em `outputs/population_transformer/E042/`; exigem declarar GSE150817 (E14.5) e GSE109247. Zeros caem de 0,731 para 0,605 e CP10k deixa de ser exato. Leaderboard E10.5: E036β0,10+A3 = 47,13 e copy_last+A3 = 43,9 (variograma 29,5 em ambos). **Resultado negativo**: linha D012 por deslocamento encerrada; próximo experimento é o E040. Detalhes em `docs/EXPERIMENTS.md` E042.

## E043 — Ensemble multi-seed (2026-10-15)

24 seeds de modelo (42–65) em γ=1; sanidade bit a bit (seed 42→E036, 43→E040). Menor val loss: seed 53 (0,004718). Gerados F1 (seed 53), F2 (ensemble 24), F3 (ensemble top5), 1.500 células, válidos; métricas locais das seeds 46–65 não pontuadas por decisão do responsável. LB (2026-10-19): seed53 53,4; ensemble top5 52,4; ensemble 24 50,0; seed44 49,1; seed45 51,0. Val loss ordena o LB (Spearman 0,90 em 5 seeds); ensemble não ajuda. Regra adotada: menor val loss. Melhor continua seed43 (54,38). Ver E043 em `docs/EXPERIMENTS.md` e `outputs/population_transformer/E043/`.

