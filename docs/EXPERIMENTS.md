# Registro de experimentos

## Como usar

1. Reserve o próximo ID antes da execução.
2. Declare hipótese e critério de decisão antes de observar resultados.
3. Registre inclusive resultados negativos.
4. Nunca sobrescreva resultados anteriores; acrescente uma nova entrada.

## Índice

| ID | Data | Marco | Hipótese | Configuração | Resultado principal | Decisão | Estado |
|---|---|---|---|---|---|---|---|
| E001 | 2026-09-23 | M0 | Os baselines estruturais e o scorer local são reproduzíveis sem densificar os dados completos | seed 42; auditoria em blocos; PCA limitada a 128 células/estágio | contrato passou; `copy_last` integral e pseudoavaliação `veckit` executados | encerrar M0; checkpoint scGPT bloqueado por proveniência | CONCLUÍDO |
| E002 | 2026-09-23 | M1 | O checkpoint local pode ser liberado após auditoria de proveniência | SHA-256 local; busca de fonte; sem download/treino | hash identificou fonte, mas corpus/estágios permanecem indeterminados | bloquear treino/uso oficial | BLOQUEADO |
| E003 | pendente | M2 | K=100 equilibra detalhe e estabilidade | `K={50,100,200}` | pendente | pendente | PLANEJADO |
| E004 | pendente | M3 | Centros + resíduos empíricos preservam diversidade | pendente | pendente | pendente | PLANEJADO |
| E005 | 2026-09-23 | M1 | Um checkpoint oficial humano pode ser uma alternativa auditável a M001 | leitura de metadados oficiais; sem download | candidato registrado, mas sem objeto/version/hash ou manifesto temporal | manter PENDENTE; não baixar/usar | CONCLUÍDO |
| E006 | 2026-09-24 | M1 | O round-trip exploratório com M001 é permitido para a disciplina | autorização explícita; sem submissão | M001 liberado apenas para experimento | iniciar extração/decoder M1 | AUTORIZADO |
| E007 | 2026-09-24 | M1 | Decoder linear scGPT supera o perfil médio | 128 células; 256 genes; 8 épocas | MSE melhora 5,0%, mas variância colapsa a 6,75% | rejeitar como decoder final | CONCLUÍDO_NEGATIVO |
| E008 | 2026-09-24 | M1 | MLP + perda de variância recupera diversidade | mesmo split; MLP 512; peso 5 | variância 26,6%, mas MSE/covariância pioram | rejeitar | CONCLUÍDO_NEGATIVO |
| E009 | 2026-09-24 | M1 | Perda de variância moderada equilibra MSE/diversidade | mesmo split; linear; peso 1 | MSE melhora 3,6%, variância ainda 12,8% | rejeitar; manter M1 | CONCLUÍDO_NEGATIVO |
| E010 | 2026-09-24 | M1 | Mais genes de entrada recuperam diversidade do decoder linear | mesmo split; 512 genes; sem perda extra | MSE melhora 5,0%, variância cai a 6,09% | rejeitar; cobertura não é o gargalo principal | CONCLUÍDO_NEGATIVO |
| E011 | 2026-09-24 | M1 | Perda de covariância em genes variáveis reduz colapso sem perder o ganho de MSE | mesmo split; linear; covariância normalizada, peso 0,1 em 128 genes | MSE melhora 4,4%, variância sobe só a 7,60% | rejeitar; manter M1 e M2 bloqueado | CONCLUÍDO_NEGATIVO |
| E012 | 2026-09-24 | M1 | Projeção da saída em referência E9.5 recupera diversidade | E011 + vizinho de expressão E9.5, incluindo validação | variância 39,5%, mas MSE 0,09527 e só 6 referências | diagnóstico vazado; não usar como decoder | CONCLUÍDO_DIAGNÓSTICO_VAZADO |
| E013 | 2026-09-24 | M1 | Resíduo conhecido da validação confirma o teto estrutural do caminho completo | E011 + resíduo exato da validação | MSE ≈ 0; variância/covariância ≈ 1 | autorizar M2 exploratório por decisão do responsável; não é evidência de decoder | CONCLUÍDO_DIAGNÓSTICO_VAZADO |
| E014 | 2026-09-24 | M2 | Um vocabulário K-means conjunto em CLS scGPT produz tokens populacionais reproduzíveis e K=50/100/200 permite quantificar o compromisso entre estabilidade e grupos pequenos/vazios | D001–D011; CLS 512; 256 genes; seeds 42/43/44; `K={50,100,200}` | K=50 teve maior ARI médio (0,425), menor L1 de proporções e 340 grupos estágio×cluster vazios | adotar K=50 como baseline exploratório; estabilidade moderada exige cautela | CONCLUÍDO |
| E015 | 2026-09-24 | M3 | Centros + resíduos empíricos compatíveis com E011 preservam mais diversidade que repetir centroides ao reconstruir E9.5 conhecido | K=50; seed 42; tokenização exata E011; `n={128,512,2048}` e decodificação principal de 512 células | 506 células únicas e variância 0,0772 vs. 45/0,0704 nos centroides, mas pseudobulk/MMD não melhoraram | confirmar gerador latente; bloquear avanço porque E011 colapsa após decodificação | CONCLUÍDO_NEGATIVO |
| E016 | 2026-09-24 | M3/M4 | Resíduos de expressão conhecidos de E8.5 transferidos por grupo para uma reconstrução E9.5 recuperam diversidade sem usar resíduos E9.5 | K=50; seed 42; decoder E011; 512 células por estágio | variância 0,9517 e RFF-MMD 0,0106 vs. 0,0771/0,0819 no decoder cru; 1 fallback | manter correção por resíduo conhecido como variante principal exploratória | CONCLUÍDO |
| E017 | 2026-09-24 | M4/M5 | Copy-last e extrapolação linear estabelecem referências temporais reproduzíveis no holdout E8.5 | K=50; seed 42; D009/D010→D011 | copy-last agregado 0,00372; linear 0,16389, mas linear melhora proporções | comparar E018 sob a mesma avaliação | CONCLUÍDO |
| E018 | 2026-09-24 | M5 | Um Transformer pequeno aprende dinâmica de tokens e melhora o erro agregado no holdout E8.5 contra os baselines | dim 128; 2 camadas; 4 cabeças; 250 épocas; seed 42 | Transformer 0,01976; MLP 0,00941; ambos perdem para copy-last 0,00372 | registrar resultado negativo; pipeline é operacional e pode extrapolar exploratoriamente | CONCLUÍDO_NEGATIVO |
| E019 | 2026-09-24 | M5/M7 | O Transformer válido pode ser reajustado nos estágios conhecidos e produzir E10.5 experimental com três variantes estruturalmente válidas | E6.5–E8.5 para dinâmica; E8.5/E9.5 oficiais como entrada; 512 células; seed 42 | três `.h5ad` válidos; residual E9.5 tem variância 0,882 vs. 0,041 crua em relação a E9.5 | concluir pipeline; manter não submetível e recomendar residual somente como variante exploratória | CONCLUÍDO_EXPLORATÓRIO |
| E020 | 2026-09-24 | M5/M7 | Losses diferenciáveis alinhadas a DE/ranking e RFF-MMD, com seleção relativa ao copy-last, podem tornar a busca do Transformer mais informativa sem usar E10.5 | smoke sintético: 24 células, 32 genes, 2 épocas, seed 42; servidor: 2.048 genes e busca ≤12 runs | smoke completo passou; loss 0,41341, gradientes finitos e três contratos 24×32 válidos | componentes validados; integração pesada real ainda depende do servidor e dos caches | CONCLUÍDO_SMOKE |
| E021 | 2026-09-24 | M5/M7 | Ancorar a mudança prevista em células reais do último estágio pode preservar esparsidade/covariação sem abandonar o Transformer temporal | 32 programas; `α_expr=α_prop=0,25`; seed 42; 1.024 células; 32.285 genes | LB: 38,8/51,4/48,4/48,5; ponderado 46,77 vs 41,21 no E020 | validar Estratégia A; próximo ciclo deve focar DE sem regredir distribuição/variograma | CONCLUÍDO_POSITIVO |
| E022 | 2026-09-24 | M5/M7 | Loss up/down em múltiplos cortes melhora recuperação dos genes DE sem regredir distribuição/covariação | top-50/100/250/500/1.000; pesos 0,05/0,1/0,2; seed 42; 512 células | melhor DE 0,0190 vs 0,0476 no E021; MMD/variograma também regrediram | rejeitar loss atual; manter candidata E021 | CONCLUÍDO_NEGATIVO |

| E023 | 2026-09-24 | M5/M7 | Programas híbridos temporais ampliam recuperação DE | 32+16 e 32+32; seeds 42; 512 células | DE 0,0286/0,0095 vs 0,0476 E021; distribuição pior | rejeitar; parar por gates; E021 preservado | CONCLUÍDO_NEGATIVO |
| E024 | 2026-09-24 | M5/M7 | Tendência gênica recente simples melhora DE sem regredir as demais métricas | pesos 0,0625/0,125/0,25; 512→1.024 células | ganho DE, mas direção falhou em 1.024 | rejeitar | CONCLUÍDO_NEGATIVO |
| E025 | 2026-09-24 | M5/M7 | Restringir a tendência aos genes mais fortes preserva direção | top-250/1.000; seeds 42/43/44 | DE melhorou nas três seeds; gates conjuntos só na 42 | não substituir candidata por instabilidade | CONCLUÍDO_PARCIAL |
| E026 | 2026-09-25 | M5/M7 | Reduzir a loss estrutural prioriza a saída usada na geração | peso estrutural 0,1; seed 42; 512 células | DE 0,0762, mas direção/MMD/variograma regrediram | rejeitar e não confirmar em 1.024 | CONCLUÍDO_NEGATIVO |
| E027 | 2026-09-25 | M5/M7 | Kernel PCA e células cruas preservam informação melhor que scGPT e resumos de grupo | Nyström-RBF+PCA 32D; 512 genes; agrupado vs. 128 células cruas; três decoders; seed 42 | células cruas+resíduo: DE 0,0952, direção 0,0576, MMD 0,12592, variograma 0,007172 | rejeitar; E021 permanece candidata | CONCLUÍDO_NEGATIVO |
| E028 | 2026-09-25 | M5/M7 | Remover `_ex` e aumentar o Transformer melhora a transição oficial conhecida | apenas D001/D002; split celular 1.024/256/512; 71k/538k/3,18M parâmetros | desempenho piorou monotonicamente com a complexidade; mean shift venceu | não aumentar modelo; sem evidência temporal para remover `_ex` | CONCLUÍDO_DIAGNÓSTICO |
| E029 | 2026-09-25 | M5/M7 | Pares de grupos K-means E8.5→E9.5 capturam a mudança melhor que células aleatórias | K=32 conjunto; somente D001/D002; 77k/551k/3,20M parâmetros | delta direto por grupo venceu; Transformer pequeno foi o melhor neural; escala piorou | validar desenho de grupos, manter modelo pequeno; não alegar E10.5 | CONCLUÍDO_DIAGNÓSTICO |
| E030 | 2026-09-25 | M5/M7 | Âncoras de expressão esparsas recuperam variograma das candidatas E029 | delta/small/medium; escalas 0,125/0,25; 2.500 células | zeros restaurados de 60–61% para 87,7–87,9%; seis candidatas válidas | submeter sempre os três modelos sob a mesma escala | AGUARDA_LEADERBOARD |
| E031 | 2026-09-25 | M5/M7 | Ativação seletiva por prevalência recupera sinal temporal sem redensificar a população | delta/small/medium; 512 células; seed 42; teto 256 ativações/célula | melhorou direção, MMD e variograma nos três; DE melhorou em dois e empatou em um | gates passaram; trio de 2.500 gerado | CONCLUÍDO_LOCAL |
| E032 | 2026-09-25 | M5/M7 | Reduzir apenas a mudança do decoder em zeros recupera esparsidade sem abandonar a geometria E029 | delta/small/medium; beta 0,10/0,20; 512 células; seed 42 | variograma melhorou 64–77% e MMD foi preservado/melhorado; beta 0,20 falhou direção do delta por 2,1 pp do gate | resultado parcial; não gerar 2.500 | CONCLUÍDO_PARCIAL |
| E033 | 2026-09-25 | M5/M7 | Transições `_ex` melhoram a dinâmica agrupada e a grade PCA×K revela o compromisso de capacidade | controle PCA=32/K=32; PCA={16,32,64}×K={16,32,64}; trio obrigatório | melhor `_ex`: PCA64/K64 group_delta 0,3710/0,4109/0,02012/0,000915; Transformers não superaram official-only | registrar mudança de domínio; não gerar candidata | CONCLUÍDO_NEGATIVO |
| E034 | 2026-09-25 | M5/M7 | A grade PCA×K official-only encontra capacidade melhor sem mudança de domínio | PCA={16,32,64}×K={16,32,64}; trio; beta 0,20; seed 42 | small PCA32/K32: 0,5323/0,4296/0,01852/0,000934; melhor compromisso | preservar checkpoint; candidata final ainda não gerada (ver errata 2026-10-15) | CONCLUÍDO_POSITIVO |
| E039 | 2026-10-15 | M5/M7 | O pseudo-teste local E8.5→E9.5 prevê o ranking do leaderboard E10.5 | 10 candidatas pontuadas com métricas locais pareadas; n≈10 | só direção local prediz direção LB (rho 0,95); DE local ~0 (rho 0,02); nenhuma métrica local prediz o total LB | não selecionar candidatas por métrica local única; tratar LB como fonte independente, baixo poder | CONCLUÍDO |
| E041 | 2026-10-15 | auditoria D012 | O GSE150817 (E14.5–P7) é harmonizável aos 32.285 genes e mostra se os genes continuam mudando após E9.5 | D012 completo (67.330 células) vs E8.5/E9.5 oficiais; 19.320 genes compartilhados; seed 0 | 59,8% dos genes oficiais; Δ1 vs (E14.5−E9.5) r=0,20 (top-500: 0,31), mas offset de plataforma domina (1−r E9.5↔E14.5 = 0,18 vs 0,006 E8.5↔E9.5) | usar D012 só como âncora qualitativa/diagnóstico; não tratar E9.5→E14.5 como trajetória sem correção de plataforma; 49.769 não reproduzido | CONCLUÍDO |
| E042 | 2026-10-15 | M5/M7 | Um deslocamento gene a gene de D012 (E14.5), corrigido por nível de expressão/quantil, melhora a direção local ao prever E9.5 a partir de E8.5 | 6 braços (A0–A4) sem usar E9.5; 512 células; scorer seed 0 | A3 vence regra pré-registrada (direção 0,274 vs 0 de A0; MMD −0,003); A2 0,267; ganhos de DE/direção locais não predizem o LB (E039) | LB E10.5: E036β0,10+A3 **47,13** (45,5/55,3/53,4/29,5); copy_last+A3 **43,9** (42,2/53,7/46,7/29,5); variograma desaba | NEGATIVO — linha D012 por deslocamento encerrada |
| E040 | 2026-10-15 | M5/M7 | A magnitude γ da extrapolação E9.5→E10.5 está mal calibrada e o checkpoint explica parte do score | γ∈{0,5; 0,75; 1; 1,25; 1,5} no checkpoint E036 + seeds de modelo 43/44/45 em γ=1; 1.500 células; seed de dados 42 | γ=1 reproduz E036 bit a bit; localmente γ=1,25 maximiza direção (0,449) e γ≤0,5/≥1,5 pioram; entre seeds a direção local varia 0,389–0,448 | LB parcial: **seed43 54,38 (novo melhor)**; γ1,25 51,30; γ1 (re-submissão) 51,04; γ0,5 49,74 ; seed44 49,1; seed45 51,0 | CONCLUÍDO — checkpoint domina γ; γ0,75/γ1,5 não submetidos |
| E043 | 2026-10-15 | M5/M7 | A val loss ordena checkpoints no LB (H1) e a média de estados de muitos checkpoints é robusta (H2) | 24 seeds de modelo (42–65), γ=1; 1.500 células; seed de dados 42 | Sanidade bit a bit (42→E036, 43→E040); menor val loss: seed 53 (0,004718); F1 seed53, F2 ensemble 24, F3 ensemble top5 gerados e válidos; val loss ~ distância de centros ao consenso ρ=0,94; locais só n=4 | LB (2026-10-19): F1 seed53 **53,4**; F3 top5 52,4; F2 ens24 50,0; seed44 49,1; seed45 51,0. val loss × LB (5 seeds) Spearman 0,90 | CONCLUÍDO — H1 apoiada; H2 refutada para média de 24 |
| E044 | 2026-10-19 | M5/M7 | Treino com reamostragem + zero-init + validação em 10 subamostras reduz a dispersão entre seeds e a val loss (base E036) | 24 seeds (42–65), γ=1; 1.500 células; seed de dados 42; pré-registrado | Pré-registrado (250 ép./pac. 25): sd val 2,7e-4 > 1,6e-4 antigo (FALHA); dispersão de centros 0,130 vs 0,525 (ok); mediana 0,00187 (ok). Suplemento post hoc 500/100: 3 critérios ok, mas 24/24 no teto | LB (2026-10-19): seed55_500 47,1; seed52_500 48,0; seed48 (250) 45,0 — todos abaixo de E036 (51,04) e de copy_last | CONCLUÍDO_NEGATIVO — ajuste melhor de E8.5→E9.5 piora E10.5 |
| E045 | 2026-10-19 | M5/M7 | Termo de direção no espaço de 32.285 genes (1 − cos entre Δcentro decodificado e Δpseudobulk real por grupo) somado à `state_loss` melhora o E10.5 (base E036/E043) | `--gene-direction-weight λ`; seeds de modelo 42/43/44/45/53; resto idêntico ao E036 | λ=0,01 e checkpoint por `state_loss` val (decisão do responsável); sanidade λ=0 bit a bit; 5 arquivos E10.5 válidos; 1−cos gênico val 0,81–0,84 → 0,75–0,76; state val ora melhor ora pior | LB (2026-10-19): seed43 52,1 (49,1/54,3/59,9/41,4) vs 54,38 antigo — pior nos 4 componentes, inclusive direção | CONCLUÍDO_NEGATIVO — encerrado com 1 submissão; demais seeds não submetidas |
| E046 | 2026-10-19 | M5/M7 | O score local, na escala do LB (copy_last = 50) e com réplicas de alvo e de geração, é confiável e ranqueia checkpoints como o LB | 13 checkpoints (8 com LB + 5 E045) × 8 alvos E9.5 disjuntos × 3 seeds de geração; scorer seed 0 | Ruído pequeno: ICC do total 0,88 (única medida), confiabilidade 0,97 com R=8,G=3; Spearman local×LB do total 0,02 (alvo único) e 0,02 (média); sem E044, −1,0 (n=5) | local é preciso mas mede outra coisa (ajuste E8.5→E9.5); não usar para selecionar checkpoint | CONCLUÍDO_NEGATIVO |
| E048 | 2026-10-19 | M5/M7 (análise) | A série externa D004–D011 (`_ex`, E6.75–E8.5) serve de backtest de extrapolação (treinar A→B, prever C) para julgar métodos localmente | 5 janelas E7.0→E8.5_ex; pseudobulk; seed 0; sem treino | Plataforma E8.5_ex vs E8.5 oficial 1−r 0,205 (vs 0,0056 E8.5↔E9.5 oficial); continuidade Δ1×Δ2 entre −0,60 e +0,08; tendência nunca bate copy_last; composição muda entre estágios | INVIÁVEL — backtest não montado | CONCLUÍDO_NEGATIVO |
| E049 | 2026-10-20 | M5/M7 | Separar a geração por entrada (512 genes do encoder / zeros fora dos 512 / expressos fora dos 512) e, nos expressos fora dos 512, trocar a mudança do decoder 32D por uma regressão sobre os k genes mais correlacionados dos 512 melhora o variograma sem perder DE/direção | checkpoint seed43 E040, γ=1, β=0,01, seed 42, 1.500 células; k=10, ridge 1, encolhimento por R² de validação | local (E8.5→E9.5): variograma A0 0,000975; A1 0,001049; A2 0,001038; A3 0,001156; direção 0,382→0,325/0,328/0,322; MMD 0,0213→0,0230/0,0227/0,0227; DE igual; R² mediano 0,066, estabilidade E8.5×E9.5 r=0,42 | A2 falha o gate (variograma pior, direção 86% de A0); a mudança do decoder nos genes expressos fora dos 512 ajuda; E10.5 não gerado | CONCLUÍDO_NEGATIVO |
| E050 | 2026-10-20 | M5/M7 (análise) | A correlação entre genes fora dos 512 e os 512 do encoder se repete entre E8.5 e E9.5 (global e dentro dos grupos K-means) e a predição A0 quebra parte dessas relações estáveis, que seriam candidatas a ajuste | E8.5/E9.5 treino 1.024+1.024 células, seed 42/43; K=32; genes com ≥20 células expressas; A0 local (seed43 β0,01) vs alvo E9.5 E035 | stage_r mediano 0,573 (E8.5×E9.5 treino) ≈ copy_r 0,576 (E9.5 treino × alvo); predição 512×512: A0 0,399, copy_last 0,416, decoder cru 0,417, A1 0,385; intra-grupo 0,028 (ruído) | as 2.647 'estável-quebrado' são sobretudo efeito de amostra pequena (copy_last tem 2.436); o gerador perde só ~0,02 de correlação vs células reais; ajuste manual por correlação não justificado | CONCLUÍDO_NEGATIVO (análise) |
| E051 | 2026-10-20 | M5/M7 (análise) | O erro de variograma local vem sobretudo dos níveis/marginais e da fração de zeros (pares zero/expresso), não da estrutura conjunta | variogram_score oficial replicado (seed 0, 20.000 pares, p=0,5); A0, copy_last, β=0,1, β=0, A1; alvo E9.5 E035 | VS A0 0,000975; piso real (E9.5 treino 512 × alvo) 0,000349; oráculo de marginais 0,000061 (todas as predições ≤0,000068); A0 tem muito menos zeros exatos que o alvo (q3 0,54 vs 0,91) por ativações minúsculas; β=0 e copy_last têm zeros corretos e VS pior | o erro de variograma é de marginais por gene (nível + zeros), não de estrutura; ganho de β=0,01 é compensação de sub-dispersão por piso de ruído | CONCLUÍDO (análise) |
| E052 | 2026-10-20 | M5/M7 | Transformers menores que o small (64/4/2, 77,5k parâmetros) generalizam melhor E9.5→E10.5 no pipeline do 55,21 | d32_h4_l2 (22,4k), d64_h4_l1 (44,0k), d32_h4_l1 (13,9k), d16_h2_l1 (4,9k); 10 seeds de modelo (42–51) cada; β=0,01, γ=1, PCA32/K32, 1.500 células; small de referência = mesmas seeds já treinadas | val loss mediana small 0,0069; d32_h4_l2 0,0053; d32_h4_l1 0,0052; d64_h4_l1 0,0069; d16_h2_l1 0,0078; mínimos 0,0049/0,0045/0,0047/0,0048/0,0071; modelos d32 quase todos param na época ≥247 (não convergidos no teto de 250) | 4 arquivos E10.5 (menor val loss por arquitetura) gerados e válidos, aguardando LB; local só diagnóstico | AGUARDANDO_LB |
| E053 | 2026-10-20 | M5/M7 | Mapear por quantis (posto preservado) as marginais por gene da saída A0 para uma marginal prevista — mistura das distribuições reais por grupo com as proporções do Transformer (M0) e deslocada pela mudança média decodificada dividida entre fração expressa e nível por regra calibrada em E8.5→E9.5 (M1) — reduz o variograma sem perder DE/direção | checkpoint seed43 E040, γ=1, β=0,01, seed 42; local E8.5→E9.5, 512 células | local: variograma A0 0,000975; M0 0,001045; M1 0,001215; M1f 0,001288; DE 0,371/0,161/0,452/0,452; direção 0,382/0,399/0,450/0,455; MMD 0,0213/0,0225/0,0274/0,0274 | nenhum braço passa o gate (variograma pior em todos); M1 tem o maior DE/direção locais já vistos, com MMD/energia/variograma piores | CONCLUÍDO_NEGATIVO (gate) |
| E063 | 2026-10-27 | Validação (score) | Com o E10.5 liberado pela organização é possível reproduzir localmente o LB T1:val | seed 0; `src/scripts/score_e105_local.py`; subamostra 10% por estágio + `split_half` do alvo (receita do servidor) | Reproduz as 6 âncoras oficiais e as 3 submissões em disco (E060 58,2302; E061 52,5650; E062 50,8304) | Substitui o proxy E8.5→E9.5 (E046); cuidado com sobreajuste ao alvo de 1.249 células | CONCLUÍDO |

## Template detalhado

### E001 — Auditoria, contrato e baselines M0

**Data:** 2026-09-23

**Marco:** M0

**Responsável/agente:** Codex

**Hipótese:** Os dados oficiais podem ser lidos sem alteração, têm o mesmo painel ordenado de genes e os baselines de formato/`copy_last` são executáveis de forma reprodutível no ambiente atual.

**Critério de decisão definido antes da execução:** salvar auditoria versionável, confirmar automaticamente 32.285 genes na mesma ordem, gerar e validar `copy_last`, e obter ao menos uma saída numérica do `veckit` sem exceder a memória por densificação.

**Código:** `5be5ecb` como revisão inicial; mudanças M0 não commitadas durante a execução. Estado inicial do Git limpo.

**Dados:** D001 e D002. E8.5 SHA-256 `8eab2d0ccaa89f92861b09816b76b6a731b8ed6b5995e4af196d9ed8ff76e504`; E9.5 SHA-256 `0296e0043842f944a663f3c11ac1542d1bbee733c1cd657bd56f75af65958361`. Nenhum dado externo, download, API ou Ollama foi usado.

**Configuração:**

```yaml
seed: 42
audit:
  x_scan_block_values: 5000000
  dense_matrix: false
copy_last:
  source: data/E95.h5ad
  target_cells: null
dummy:
  reference: data/E95.h5ad
  n_cells: 2500
pca_delta_centroid:
  cells_per_stage: 128
  n_components: 30
  skip_llm: true
veckit:
  task: T1
  pseudo_target: stratified E9.5 sample, 128 cells
  pseudo_reference: stratified E8.5 sample, 128 cells
```

**Comandos:**

```bash
uv run python src/scripts/audit_m0.py --seed 42
uv run python src/scripts/get_dummy.py --reference data/E95.h5ad --output /tmp/ve-m0/dummy.h5ad --n-cells 2500 --seed 42
uv run python src/scripts/copy_last.py --input data/E95.h5ad --output /tmp/ve-m0/copy_last.h5ad --seed 42
uv run python src/scripts/predict_e10_5_PCA.py --e85 data/E85.h5ad --e95 data/E95.h5ad --out /tmp/ve-m0/pca_e105_sample128.h5ad --max-cells-per-stage 128 --n-comps 30 --target-cells 1000 --skip-llm --seed 42
uv run python src/scripts/subsample.py --input-h5ad data/E85.h5ad --output-h5ad /tmp/ve-m0/e85_target128.h5ad --n-cells 128 --seed 42 --min-per-group 1
uv run python src/scripts/subsample.py --input-h5ad data/E95.h5ad --output-h5ad /tmp/ve-m0/e95_target128.h5ad --n-cells 128 --seed 42 --min-per-group 1
uv run veckit --task T1 --input /tmp/ve-m0/copy_last_target128.h5ad --target /tmp/ve-m0/e95_target128.h5ad --reference /tmp/ve-m0/e85_target128.h5ad --seed 42
uv run veckit --task T1 --input /tmp/ve-m0/pca_e105_sample128.h5ad --target /tmp/ve-m0/e95_target128.h5ad --reference /tmp/ve-m0/e85_target128.h5ad --seed 42
uv run pytest tests/test_m0_contract.py -q
```

**Métricas:**

| Métrica | `copy_last` (identidade do pseudoalvo) | PCA + delta (amostra 128) | Observação |
|---|---:|---:|---|
| `de_score` | 0.5882 | 0.5294 | pseudoalvo E9.5, não score de E10.5 |
| `de_direction` | 1.0000 | 0.4960 | identidade é controle de funcionamento, não previsão futura |
| `energy_distance` | -0.97966 | 1.08412 | estimador amostral pode ser negativo |
| `mmd_u` | -0.00956 | 0.05147 | estimador não enviesado pode ser negativo |
| `variogram` | 0.000000 | 0.004970 | |
| `pb_rel_err` | 0.0000 | 0.1177 | |
| `variance_ratio` | 1.0000 | 0.7240 | |
| `composition_JSD` | 0.0000 | 0.0324 | probe treinada no pseudoalvo rotulado |
| `pseudobulk_pearson` | 1.0000 | 0.9920 | |

**Artefatos:**

- relatório: `docs/M0_AUDIT.md` e `docs/M0_AUDIT.json`;
- temporários não versionados: `/tmp/ve-m0/*.h5ad`, `/tmp/ve-m0/*.json`;
- nenhum checkpoint, predição pesada ou dado bruto adicionado ao Git.

**Resultado:** E8.5 é CSC `float32` 16.787 × 32.285 (12,067% de valores efetivamente não zero); E9.5 é CSC `float32` 17.057 × 32.285 (12,221%). Ambos são finitos e não negativos, e os genes têm digest ordenado idêntico `807549e15be019899fa83cbab864bec87ad278f60c272e39819c7302cc2285b8`. Não há metadado suficiente para confirmar a normalização. O checkpoint scGPT local tem embedding 512, mas foi bloqueado por proveniência.

**Limitações:** `veckit` densifica todas as entradas; somente E8.5 + E9.5 completos já exigiriam 8,14 GiB em `float64`, antes de cópias e da predição. Por isso a pseudoavaliação usa 128 células. A PCA também usa 128 células por estágio e sua saída de 128 células fica abaixo do mínimo de submissão; ela é diagnóstico de execução, não candidata a submissão. A suíte completa ainda falha na coleta porque módulos históricos referenciados por `tests/test_mouse_geneformer.py` e `tests/test_subset_heart.py` não estão na árvore.

**Decisão:** manter os utilitários M0; não usar o checkpoint atual em submissão; não interpretar as métricas de E9.5 como desempenho em E10.5.

**Próximo experimento:** após autorização de M1, registrar e auditar um checkpoint scGPT de proveniência verificável antes de extrair embeddings; então medir o round-trip com um decoder mínimo, sem iniciar agrupamento ou Transformer.

### E002 — Proveniência do checkpoint scGPT heart

**Data:** 2026-09-23

**Marco:** M1

**Responsável/agente:** Codex

**Hipótese:** O hash do checkpoint local permite identificar sua fonte e determinar se seus dados de treinamento excluem a janela proibida.

**Critério de decisão definido antes da execução:** liberar somente se a identidade, licença e corpus/intervalo de estágios permitirem excluir E10.5–E13.5; caso contrário registrar `BLOQUEADO_POR_PROVENIENCIA` e não extrair embeddings nem treinar decoder.

**Código:** árvore M0 não commitada; apenas inspeção de metadados, Git e fonte pública. Nenhum peso ou dado foi baixado.

**Dados:** M001. Checkpoint local SHA-256 `23b4c43f403a4069e3acaa2a11c9a7be971b14e3c363739a6c4d24651c3feee7`.

**Configuração:**

```yaml
seed: 42
network:
  read_only_metadata_search: true
  downloads: false
training: false
embedding_extraction: false
```

**Comandos:**

```bash
sha256sum models/scGPT_heart/best_model.pt
git log --all -- models/scGPT_heart src/approaches/llm/T1/fine_tuning
# Busca somente de metadados públicos pelo SHA/configuração; sem download.
```

**Métricas:**

| Verificação | Resultado | Decisão |
|---|---|---|
| Hash local = objeto LFS publicado | sim | fonte exata identificada |
| Arquitetura | 12 camadas, 8 cabeças, embedding 512 | dimensão conhecida |
| Licença declarada pelo card | MIT | declarada, não basta para liberar |
| Corpus e estágios que geraram o checkpoint | não auditáveis | bloqueio mantido |
| Extração, treino ou download | 0 | dentro da política |

**Artefatos:**

- `docs/M1_PROVENANCE.md`;
- atualização de M001 em `docs/DATA_POLICY.md`;
- nenhum artefato pesado novo.

**Resultado:** O hash coincide com o objeto LFS de `perturblab/scgpt-heart`, que declara MIT e reupload de pesos originalmente obtidos de `bowang-lab/scGPT`. O `args.json` local/remoto cita `cellxgene/.../heart/all_counts`, mas não lista datasets, organismos, estágios, filtros ou exclusão de E10.5–E13.5. Essa ausência impede uso oficial segundo a política.

**Limitações:** identidade de arquivo não prova corpus de pré-treino/fine-tuning. Nenhuma fonte local ou pública encontrada vincula o checkpoint a um manifesto temporal auditável.

**Decisão:** `BLOQUEADO_POR_PROVENIENCIA`; não iniciar decoder, embeddings, agrupamento ou Transformer.

**Próximo experimento:** aguardar um manifesto verificável do corpus ou indicação explícita de outro checkpoint previamente registrado e auditável.

### E005 — Triagem de candidato oficial scGPT

**Data:** 2026-09-23

**Marco:** M1

**Responsável/agente:** Codex

**Hipótese:** O checkpoint oficial `whole-human` pode evitar o problema de proveniência do artefato heart local.

**Critério de decisão definido antes da execução:** registrar o candidato antes de qualquer download; permitir obtenção apenas se houver URL/versionamento/hash do objeto, licença aplicável e evidência suficiente para aplicar a exclusão temporal da competição.

**Código:** inspeção de documentação pública oficial; sem alteração de pipeline, download, treino ou inferência.

**Dados:** M002, registrado nesta execução.

**Configuração:**

```yaml
source: bowang-lab/scGPT official Model Zoo
candidate: whole-human
network: metadata_only
downloaded_weights: false
seed: 42
```

**Métricas:**

| Verificação | Resultado |
|---|---|
| Fonte oficial encontrada | sim |
| Descrição de corpus | 33 milhões de células humanas normais |
| Checkpoint/version/hash específico | não selecionado/não registrado |
| Estágios e manifesto de datasets | ausentes na descrição consultada |
| Download/uso no pipeline | não |

**Resultado:** O Model Zoo oficial recomenda `whole-human` e o descreve como pré-treinado em 33 milhões de células humanas normais. A documentação da construção de corpus cita CellXGene Census e filtros por tecido/doença, mas não fornece um manifesto rastreável do objeto `whole-human` nem resolve como as regras temporais da competição se aplicam a esse corpus.

**Limitações:** compatibilidade biológica humano→camundongo não foi avaliada; ausência de um hash do objeto impede reproduzir a fonte; a fonte não é liberada apenas por ser oficial.

**Decisão:** M002 foi registrado como `PENDENTE`; não baixar ou usar pesos até completar a auditoria e decisão responsável.

**Próximo experimento:** obter somente metadados que fixem objeto/version/hash e o manifesto do corpus, ou receber uma fonte alternativa já aprovada.

### E006 — Autorização de uso exploratório do M001

**Data:** 2026-09-24

**Marco:** M1

**Responsável/agente:** Codex, autorização do responsável do projeto.

**Hipótese:** O checkpoint M001 pode ser usado para o experimento acadêmico desde que o pipeline o marque como não submetível.

**Critério de decisão definido antes da execução:** manter o bloqueio para submissão oficial e permitir somente extração, decoder e avaliação locais do M1.

**Dados:** M001, com hash e fonte registrados; nenhum download adicional.

**Resultado:** autorização explícita recebida em 2026-09-24. Situação atualizada para `USO_APENAS_EXPLORATORIO_NAO_SUBMISSAO`.

**Decisão:** prosseguir com M1, preservando a proibição de uso oficial em configuração, documentação e artefatos.

### E007 — Round-trip linear congelado

**Data:** 2026-09-24

**Marco:** M1

**Hipótese:** Um decoder linear não negativo sobre embeddings scGPT congelados melhora reconstrução sobre repetir o perfil médio sem eliminar diversidade.

**Critério:** MSE de validação menor que o perfil médio, saída de 32.285 genes finita/não negativa e variância/covariância populacionais reportadas sem colapso.

**Configuração:** seed 42; 64 células por estágio; 102/26 treino/validação; 256 genes de entrada, `<cls>`, mapeamento exato/caixa alta; encoder 512 congelado; decoder linear + Softplus; 8 épocas; lote de embedding 8; lote de decoder 16; AdamW `1e-3`; 4 threads CPU.

**Métricas:** MSE `0,061462` vs. média `0,064709`; pseudobulk Pearson `0,97737`; razão de variância `0,06750`; Spearman de variância `0,71896`; Pearson de covariância `0,88253`.

**Resultado/decisão:** saída válida estruturalmente e MSE 5,0% melhor, mas diversidade colapsada. Rejeitar como decoder final; não iniciar M2.

### E008 — Decoder não linear com perda de variância

**Data:** 2026-09-24

**Marco:** M1

**Hipótese:** uma camada oculta de 512 e peso de variância 5 aumentam diversidade sem regressão material.

**Configuração:** idêntica a E007, exceto MLP 512 e `variance_weight=5`.

**Métricas:** MSE `0,076016`; razão de variância `0,26602`; pseudobulk Pearson `0,95281`; Pearson de covariância `0,63033`.

**Resultado/decisão:** diversidade melhora, mas perde para o perfil médio e reduz covariância. Rejeitar.

### E009 — Decoder linear com perda de variância moderada

**Data:** 2026-09-24

**Marco:** M1

**Hipótese:** `variance_weight=1` preserva o ganho de MSE de E007 e recupera diversidade.

**Configuração:** idêntica a E007, exceto `variance_weight=1`.

**Métricas:** MSE `0,062365` vs. média `0,064709`; razão de variância `0,12832`; pseudobulk Pearson `0,97681`; Spearman de variância `0,71985`; Pearson de covariância `0,82723`.

**Resultado/decisão:** melhora MSE 3,6% e dobra a variância de E007, mas a variância continua muito abaixo do alvo. Rejeitar como decoder final e permanecer em M1.

### E010 — Maior cobertura de genes de entrada

**Data:** 2026-09-24

**Marco:** M1

**Hipótese:** aumentar os genes de entrada de 256 para 512 recupera diversidade sem necessidade de alterar o decoder linear.

**Configuração:** idêntica a E007, exceto `input_genes=512`.

**Métricas:** MSE `0,061478` vs. média `0,064709`; razão de variância `0,06093`; pseudobulk Pearson `0,97739`; Spearman de variância `0,71945`; Pearson de covariância `0,87559`.

**Resultado/decisão:** MSE praticamente igual a E007, mas variância ainda menor. Rejeitar; a próxima intervenção M1 deve atuar no objetivo/decoder populacional, não somente em cobertura de entrada.

### E011 — Perda de covariância populacional normalizada

**Data:** 2026-09-24

**Marco:** M1

**Responsável/agente:** Codex

**Hipótese:** Acrescentar ao decoder linear de E007 uma perda de covariância, calculada em 128 genes de maior variância do treino, aumenta conjuntamente a variância (diagonal) e a covariação (fora da diagonal), preservando MSE inferior ao baseline de perfil médio.

**Critério de decisão definido antes da execução:** manter o mesmo split e orçamento de E007; aceitar somente se a saída cumprir o contrato, mantiver MSE abaixo de `0,064709` e apresentar ganho de diversidade/covariação suficiente para afastar o colapso observado. Caso a razão de variância permanecesse próxima de zero, rejeitar e não iniciar M2.

**Código:** árvore de trabalho sem commit (com alterações M0/M1 pré-existentes preservadas). `src/scripts/run_scgpt_roundtrip.py` recebeu apenas `normalized_covariance_loss` e os argumentos opt-in de covariância; `tests/test_scgpt_roundtrip.py` ganhou teste unitário da perda. Não houve alteração de encoder, dados, split ou decoder linear.

**Dados:** D001 e D002; M001 com situação `USO_APENAS_EXPLORATORIO_NAO_SUBMISSAO`. Amostra determinística de 64 células por estágio; 102 treino e 26 validação estratificados por estágio. Não houve download, dados externos, ortologia ou uso de API.

**Configuração:**

```yaml
seed: 42
encoder: scGPT heart M001, congelado, CLS 512
decoder: linear 512 -> 32285 + Softplus
input_genes: 256
epochs: 8
embedding_batch_size: 8
decoder_batch_size: 16
learning_rate: 0.001
variance_weight: 0
covariance_weight: 0.1
covariance_genes: 128
validation_fraction: 0.2
torch_threads: 4
gene_token_mapping: exact_or_uppercase_only
```

**Comandos:**

```bash
uv run python src/scripts/run_scgpt_roundtrip.py \
  --e85 data/E85.h5ad --e95 data/E95.h5ad \
  --output-dir /tmp/ve-m1/E011_covariance_w0.1 \
  --cells-per-stage 64 --input-genes 256 --epochs 8 \
  --embedding-batch-size 8 --decoder-batch-size 16 \
  --learning-rate 0.001 --validation-fraction 0.2 \
  --torch-threads 4 --seed 42 \
  --covariance-weight 0.1 --covariance-genes 128
```

**Métricas:**

| Métrica | Perfil médio | E007 | E009 | E010 | E011 |
|---|---:|---:|---:|---:|---:|
| MSE decoder | 0,064709 | 0,061462 | 0,062365 | 0,061478 | 0,061889 |
| Pearson pseudobulk | — | 0,97737 | 0,97681 | 0,97739 | 0,97580 |
| Razão de variância | 0,00000 | 0,06750 | 0,12832 | 0,06093 | 0,07601 |
| Spearman variância gênica | — | 0,71896 | 0,71985 | 0,71945 | 0,71896 |
| Pearson covariância amostrada | — | 0,88253 | 0,82723 | 0,87559 | 0,89252 |

**Artefatos:**

- temporários não versionados: `/tmp/ve-m1/E011_covariance_w0.1/{decoder.pt,validation_roundtrip.npz,config.json,metrics.json}`;
- `config.json`: hashes de genes de entrada e dos 128 genes de covariância, hash do checkpoint e status não submetível;
- execução: aproximadamente 21 s; a única densificação persistente de treino é `102 × 32.285` `float32` (~12,6 MiB), não a matriz integral dos estágios.

**Resultado:** a saída de validação é `26 × 32.285`, `float32`, finita e não negativa. O MSE é 4,36% inferior ao perfil médio, mas a razão de variância chegou apenas a 0,07601: melhora absoluta de 0,00851 sobre E007 e inferior a E009. A covariação amostrada sobe marginalmente para 0,89252, mas isso não reverte o colapso da diversidade.

**Limitações:** a perda usa covariâncias de batches de até 16 células e apenas 128 genes, logo é um estimador ruidoso e não obriga a reconstrução da estrutura populacional completa. A execução continua exploratória e não submetível porque M001 permanece sem proveniência temporal auditável.

**Decisão:** rejeitar E011 como decoder final. Permanecer em M1; M2, gerador e Transformer temporal continuam bloqueados.

**Próximo experimento:** sem executá-lo automaticamente, comparar uma perda de momentos populacionais calculada sobre todo o conjunto de treino (ou acumulada de forma determinística), incluindo variância e covariância, contra E007 no mesmo split e orçamento; definir antes o peso e o limiar de diversidade.

### E012 — Projeção vazada em referência E9.5

**Data:** 2026-09-24

**Marco:** M1

**Hipótese:** Projetar cada saída já decodificada na célula mais próxima da amostra E9.5 restaura parte da diversidade e das relações gene–gene necessárias para seguir exploratoriamente o pipeline.

**Autorização e critério:** o responsável autorizou explicitamente o uso de vazamento neste diagnóstico de disciplina. A referência contém inclusive células de validação; o resultado deve ser rotulado como diagnóstico, nunca generalização, submissão ou qualidade intrínseca do decoder.

**Configuração:** mesma de E011 (seed 42, encoder congelado, decoder linear, perda de covariância peso 0,1), mais `--snap-to-e95`. Após decodificar, a distância L2 completa seleciona uma das 64 células E9.5 amostradas.

**Comando:**

```bash
uv run python src/scripts/run_scgpt_roundtrip.py \
  --e85 data/E85.h5ad --e95 data/E95.h5ad \
  --output-dir /tmp/ve-m1/E012_leaky_e95_snap \
  --cells-per-stage 64 --input-genes 256 --epochs 8 \
  --embedding-batch-size 8 --decoder-batch-size 16 \
  --learning-rate 0.001 --validation-fraction 0.2 \
  --torch-threads 4 --seed 42 --covariance-weight 0.1 \
  --covariance-genes 128 --snap-to-e95
```

**Métricas:** saída pós-projeção: MSE `0,095270`, pseudobulk `0,91757`, razão de variância `0,39456`, Spearman de variância `0,84223`, covariância `0,70964`; selecionou somente 6 das 64 referências. Decoder cru, registrado separadamente: MSE `0,061889`, razão de variância `0,07601`, covariância `0,89252`.

**Resultado/decisão:** aumentou variância, mas piorou MSE contra o perfil médio (`0,064709`) e covariância; não é uma aproximação útil por si só. Preservado apenas como diagnóstico vazado e como motivação para o teto E013.

### E013 — Correção por resíduo-oráculo da validação

**Data:** 2026-09-24

**Marco:** M1

**Hipótese:** Somar `x_validação - decoder(z_validação)` após a decodificação restaura exatamente a matriz conhecida e confirma que o restante do caminho de artefatos e métricas preserva a diversidade quando o resíduo está disponível.

**Autorização e limitação:** experimento explicitamente autorizado pelo responsável como vazamento exploratório de disciplina. A correção depende da expressão-alvo e é matematicamente uma identidade; não mede capacidade preditiva, não pode ser submetida e não é um decoder utilizável em alvo oculto.

**Configuração/comando:** idênticos a E011, trocando o pós-processamento por `--add-validation-residual`; seed 42, encoder congelado e status M001 `USO_APENAS_EXPLORATORIO_NAO_SUBMISSAO` preservados.

```bash
uv run python src/scripts/run_scgpt_roundtrip.py \
  --e85 data/E85.h5ad --e95 data/E95.h5ad \
  --output-dir /tmp/ve-m1/E013_oracle_residual \
  --cells-per-stage 64 --input-genes 256 --epochs 8 \
  --embedding-batch-size 8 --decoder-batch-size 16 \
  --learning-rate 0.001 --validation-fraction 0.2 \
  --torch-threads 4 --seed 42 --covariance-weight 0.1 \
  --covariance-genes 128 --add-validation-residual
```

**Métricas:** MSE `1,78734e-17` vs. perfil médio `0,064709`; pseudobulk `~1`; razão de variância `~1`; Spearman de variância `~1`; Pearson de covariância `1`. A diferença máxima em valor absoluto para o alvo foi `2,38419e-7`, compatível com `float32`. O decoder cru mantém os números E011, registrados no mesmo `metrics.json`.

**Artefatos e contrato:** `/tmp/ve-m1/E012_leaky_e95_snap/` e `/tmp/ve-m1/E013_oracle_residual/` contêm arrays, configuração, métricas e checkpoint temporários, sem versionamento. E013 tem shape `26 × 32.285`, `float32`, finito e não negativo; a ordem de genes continua a da matriz oficial validada no carregamento.

**Decisão:** o critério científico de decoder sem colapso continua não atendido pelos números crus. Contudo, por autorização explícita do responsável, E013 fecha M1 somente como diagnóstico de caminho completo com vazamento e libera M2 para continuação **exploratória**. Não usar E012/E013 para submissão nem alegar generalização.

### E014 — Embeddings e tokens populacionais M2

**Data:** 2026-09-24

**Marco:** M2

**Responsável/agente:** Codex; uso dos dados `_ex` autorizado pelo responsável.

**Hipótese:** O agrupamento conjunto dos CLS scGPT permite um vocabulário compartilhado de estados, e a grade K=50/100/200 quantifica o compromisso entre compactação, estabilidade entre seeds e estados pequenos ou ausentes.

**Critério de decisão definido antes da execução:** todas as 44.084 células devem receber atribuição; proporções por estágio devem somar 1; grupos vazios/minúsculos, dispersão e estabilidade entre seeds devem ser reportados; escolher o menor K que ofereça a melhor estabilidade sem ignorar vazios. Top genes são somente diagnóstico. O resultado permanece exploratório e não submetível.

**Código:** árvore de trabalho sem commit, preservando alterações M0/M1 preexistentes. Foi adicionado `src/scripts/run_m2_population_tokens.py` e seu teste de contrato. Nenhum Transformer foi implementado ou treinado.

**Dados:** D001–D011 e M001. Os `_ex` somam 10.240 células de E6.5–E8.5; com D001/D002, o conjunto tem 44.084 células em dez estágios. Todos os arquivos têm 32.285 genes na ordem `807549...b8`. A série `_ex` é `log1p(CP10k)` confirmada numericamente e não apresenta IDs sobrepostos; ver `DATA_POLICY.md` e `M2_POPULATION_TOKENS.md`.

**Configuração:** seed principal 42; estabilidade 43/44; CLS 512; 256 genes de maior variância conjunta mapeáveis no vocabulário; encoder M001 congelado; batch de embedding 32 em GPU; `MiniBatchKMeans`, `n_init=3`, batch 2.048, máximo 100 iterações; K=50/100/200. Os 256 pseudobulks gênicos por grupo são escores simples/interpretáveis, não programas aprendidos.

**Comandos:**

```bash
uv run pytest tests/test_m2_population_tokens.py tests/test_scgpt_roundtrip.py tests/test_m0_contract.py -q
uv run python src/scripts/run_m2_population_tokens.py \
  --inputs data/E65_ex.h5ad data/E675_ex.h5ad data/E70_ex.h5ad data/E725_ex.h5ad \
  data/E75_ex.h5ad data/E775_ex.h5ad data/E80_ex.h5ad data/E825_ex.h5ad \
  data/E85_ex.h5ad data/E85.h5ad data/E95.h5ad \
  --output-dir /tmp/ve-m2/E014 --k 50 100 200 --seeds 42 43 44 \
  --input-genes 256 --embedding-batch-size 32 --scan-block-size 256 \
  --threads 4 --device auto
```

**Métricas:**

| K | Inércia/célula | ARI médio vs seed 42 | L1 proporção global (faixa) | Vazios estágio×grupo | Pequenos 1–9 | Dispersão latente média |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 4,9980 | 0,4248 | 0,2176–0,2480 | 340/500 | 17 | 0,07940 |
| 100 | 4,4613 | 0,3622 | 0,2800–0,2985 | 701/1.000 | 42 | 0,07549 |
| 200 | 4,0159 | 0,3463 | 0,2708–0,2876 | 1.468/2.000 | 77 | 0,07638 |

O erro máximo da soma de proporções foi `1,19e-7`; todos os 50/100/200 grupos globais foram usados. A comparação pertinente dentro da grade mostra que aumentar K melhora compactação, mas reduz estabilidade e aumenta fragmentação. K=50 é o baseline escolhido, não uma configuração considerada estável em termos absolutos.

**Artefatos:** `/tmp/ve-m2/E014/`: `embeddings.npz` (CLS, estágios, fontes e 256 genes; ~113 MB), `tokens_k{50,100,200}.npz` (rótulos, centros, proporções, médias, dispersões, escores, top genes, máscaras e resíduos), `config.json`, `metrics.json`. Todos são temporários e ignorados pelo Git.

**Falhas registradas:** a primeira leitura fatiava CSC em modo backed e foi interrompida por I/O excessivo; corrigida para carregar uma fonte por vez. O Lloyd K-means integral com `n_init=10` também foi interrompido sem métricas por custo desproporcional; substituído pelo MiniBatchKMeans declarado acima, reutilizando o cache idêntico.

**Resultado:** contrato estrutural atendido e K=50 selecionado como baseline exploratório. Estágios iniciais muito pequenos (E6.5 tem quatro células) tornam muitos vazios esperados; a estabilidade moderada impede interpretar IDs de cluster como estados biológicos rígidos.

**Decisão:** encerrar M2 exploratório com K=50. Não iniciar M3 nem qualquer Transformer sem nova autorização. M001 continua `USO_APENAS_EXPLORATORIO_NAO_SUBMISSAO`.

### E015 — Gerador conhecido por centros e resíduos

**Data:** 2026-09-24

**Marco:** M3

**Hipótese:** Ao reconstruir E9.5 conhecido, amostrar resíduos reais dentro do mesmo `(estágio, grupo)` preserva mais diversidade que repetir o centro de cada grupo, sem piorar materialmente pseudobulk, MMD e covariância.

**Critério de decisão definido antes da execução:** usar K=50 e seed 42; exigir saída `float32`, finita, não negativa e com 32.285 genes; comparar contra centroides sob as mesmas proporções; reportar composição, MMD aproximada, covariância, diversidade e sensibilidade à contagem. Aceitar o gerador somente se resíduos aumentarem diversidade e não regredirem as métricas populacionais principais.

**Código:** árvore sem commit; adicionados `run_m3_known_population.py` e testes. O cache E014 não foi decodificado porque seu conjunto de genes (`d842…`) difere do decoder E011 (`0b94…`). Foi reextraído um cache K=50 compatível com E011, sem treinar encoder/decoder e sem Transformer.

**Dados:** D001–D011, M001 e decoder E011. E9.5 real D002 é apenas alvo conhecido de reconstrução, não previsão temporal. Amostra de avaliação: 512 células determinísticas de D002.

**Configuração:** seed 42; K=50; CLS 512; 256 genes exatos de E011; `MiniBatchKMeans(n_init=3,batch_size=2048,max_iter=100)`; 512 células decodificadas; sensibilidade latente em 128/512/2.048; decoder linear + Softplus E011 congelado. MMD de avaliação usa 256 Random Fourier Features sobre 256 genes variáveis: `MMD² ≈ ||mean(phi(x))-mean(phi(y))||²`, custo linear em células e features, sem kernel O(n²). Não foi usada como loss.

**Comandos:**

```bash
uv run python src/scripts/run_m2_population_tokens.py ... \
  --output-dir /tmp/ve-m3/E015/compatible_m2 --k 50 --seeds 42 43 \
  --selected-genes-from /tmp/ve-m1/E011_covariance_w0.1/decoder.pt
uv run python src/scripts/run_m3_known_population.py \
  --cache /tmp/ve-m3/E015/compatible_m2/embeddings.npz \
  --tokens /tmp/ve-m3/E015/compatible_m2/tokens_k50.npz \
  --decoder /tmp/ve-m1/E011_covariance_w0.1/decoder.pt \
  --target data/E95.h5ad --output-dir /tmp/ve-m3/E015/generation \
  --stage E9.5 --n-cells 512 --sensitivity-cells 128 512 2048 --seed 42
uv run pytest tests/test_m3_known_population.py tests/test_m2_population_tokens.py \
  tests/test_scgpt_roundtrip.py tests/test_m0_contract.py -q
```

**Métricas:**

| Métrica | Centroides | Centros + resíduos | Decisão |
|---|---:|---:|---|
| células de expressão únicas / 512 | 45 | 506 | resíduos preservam diversidade discreta |
| razão de variância | 0,07037 | 0,07715 | melhora pequena; colapso persiste |
| pseudobulk Pearson | 0,98712 | 0,98704 | sem melhora |
| erro relativo de pseudobulk | 0,14982 | 0,15045 | regressão pequena |
| covariância Pearson, 64 genes | 0,96159 | 0,96161 | empate |
| RFF-MMD², 256 genes | 0,08703 | 0,08915 | regressão pequena |

Sensibilidade: L1 de composição foi 0,4310/0,2064/0,1178 para 128/512/2.048 células; razão de variância latente foi 0,9820/0,9790/1,0149. Não houve fallback em nenhuma contagem.

**Artefatos:** `/tmp/ve-m3/E015/compatible_m2/` e `/tmp/ve-m3/E015/generation/`, incluindo cache, tokens/resíduos, configuração, métricas e dois `.h5ad` de 512 × 32.285. Ambos passaram o contrato (`float32`, finitos, não negativos e ordem oficial).

**Resultado:** o gerador por resíduos funciona no latente e evita repetição maciça, mas o decoder E011 elimina quase todo o ganho: a variância final continua em 7,7% do alvo e as métricas populacionais não superam centroides.

**Decisão:** resultado negativo e gate M3 não atendido. Não avançar para dinâmica temporal. A próxima intervenção deve tratar o decoder/compatibilidade de geração, com ablação controlada, antes de qualquer Transformer.

### E016 — Transferência de resíduos de expressão E8.5→E9.5

**Data:** 2026-09-24

**Marco:** M3/M4, extensão exploratória autorizada.

**Responsável/agente:** Codex; autorização explícita do responsável para avançar apesar dos gates M1/M3.

**Hipótese:** Somar resíduos de expressão conhecidos de E8.5, preferencialmente do mesmo grupo K=50, à expressão decodificada de latentes E9.5 reconstruídos recupera diversidade e aproxima a distribuição real de E9.5 melhor que o decoder cru, sem usar qualquer resíduo real de E9.5.

**Critério de decisão definido antes da execução:** usar seed 42 e a tokenização compatível com E011; comparar decoder cru, centroides, decoder + resíduo E8.5 e vizinho E8.5 sob a mesma amostra E9.5; registrar fallbacks de grupos vazios, células únicas, pseudobulk, razão de variância, covariância e RFF-MMD. Considerar a transferência promissora somente se melhorar diversidade e ao menos uma métrica distribucional sem regressão material generalizada. Resultado negativo será registrado, mas não bloqueará E017/E018 pela autorização operacional vigente.

**Código:** árvore de trabalho sem commit, preservando todas as alterações anteriores.

**Dados:** D001 como única fonte de resíduos/vizinhos; D002 somente como pseudoalvo conhecido de avaliação; M001 e decoder E011 exploratórios. Nenhum E10.5 real e nenhuma fonte nova.

**Configuração:** K=50, seed 42, 512 células por estágio, decoder E011 congelado, lote 32, RFF-MMD com 256 features sobre os 256 genes mais variáveis do alvo.

**Comando:**

```bash
UV_CACHE_DIR=/tmp/ve-uv-cache uv run python src/scripts/run_e016_expression_residual.py \
  --cache /tmp/ve-m3/E015/compatible_m2/embeddings.npz \
  --tokens /tmp/ve-m3/E015/compatible_m2/tokens_k50.npz \
  --decoder /tmp/ve-m1/E011_covariance_w0.1/decoder.pt \
  --e85 data/E85.h5ad --e95 data/E95.h5ad \
  --output-dir /tmp/ve-m4/E016 --n-cells 512 --seed 42 --threads 4
```

**Métricas:**

| Variante | Pseudobulk Pearson | Erro pseudobulk | Razão de variância | Covariância Pearson | RFF-MMD² | Únicas/512 |
|---|---:|---:|---:|---:|---:|---:|
| decoder cru | 0,98716 | 0,14859 | 0,07705 | 0,95762 | 0,08190 | 512 |
| decoder + resíduo E8.5 | 0,99357 | 0,10519 | 0,95173 | 0,96302 | 0,01056 | 512 |
| centroides | 0,98719 | 0,14825 | 0,06911 | 0,95746 | 0,08459 | 88 |
| vizinho E8.5 | 0,99298 | 0,11011 | 0,94766 | 0,96000 | 0,01151 | 255 |

**Artefatos:** `/tmp/ve-m4/E016/` contém quatro `.h5ad` 512 × 32.285, `config.json`, `metrics.json` e `contracts.json`. Todos os arquivos passaram o contrato de genes, ordem, `float32`, finitude e não negatividade.

**Resultado:** a transferência usou somente resíduos `x_E8.5 - decoder(z_E8.5)`. Um grupo de E9.5 estava ausente na amostra E8.5 e causou fallback em 1/512 célula para o grupo não vazio de centro global mais próximo. A correção superou decoder cru, centroides e vizinho E8.5 nas métricas principais e preservou 512 expressões únicas.

**Limitações:** pseudo-holdout conhecido, amostra pequena e vocabulário K=50 ajustado conjuntamente incluindo E9.5; portanto o resultado valida o mecanismo, não generalização temporal. O resíduo corrige principalmente limitações do decoder e pode transportar estado de E8.5.

**Decisão:** adotar `decoder + resíduo de expressão do último estágio conhecido` como variante principal exploratória; manter decoder cru e vizinho como comparadores. Prosseguir para E017 por autorização explícita.

### E017 — Baselines temporais em tokens

**Data:** 2026-09-24

**Marco:** M4/M5.

**Hipótese:** extrapolação linear entre E8.0/E8.25 aproxima os tokens E8.5 melhor que copiar E8.25 em pelo menos uma família de saídas, mas pode gerar centros/dispensões instáveis; ambos definem referências obrigatórias para E018.

**Critério de decisão definido antes da execução:** avaliar copy-last e extrapolação linear contra os mesmos tokens K=50 de E8.5; proporções devem ser finitas, não negativas e somar 1, dispersões devem ser não negativas; reportar MSE de proporções, centros e dispersões com máscara do alvo, além do erro agregado. Não selecionar configuração por informação de E8.5 além da avaliação. O vocabulário conjunto inclui o holdout e será registrado como vazamento estrutural.

**Configuração:** K=50; seed 42; D009/E8.0 e D010/E8.25 como entradas; D011/E8.5 como alvo; fator temporal linear 1,0. Vocabulário K=50 conjunto de E014/E015.

**Comando:**

```bash
UV_CACHE_DIR=/tmp/ve-uv-cache uv run python src/scripts/run_e017_temporal_baselines.py \
  --cache /tmp/ve-m3/E015/compatible_m2/embeddings.npz \
  --tokens /tmp/ve-m3/E015/compatible_m2/tokens_k50.npz \
  --output-dir /tmp/ve-m5/E017 --seed 42
```

**Métricas:**

| Método | MSE proporção | L1 proporção | MSE centros | MSE dispersões | MSE agregado |
|---|---:|---:|---:|---:|---:|
| copy-last | 0,001592 | 0,57423 | 0,001770 | 0,000359 | 0,003721 |
| extrapolação linear | 0,0000687 | 0,10728 | 0,162743 | 0,001075 | 0,163887 |

**Falha operacional registrada:** a primeira execução resumiu D011 e D001 juntos porque ambos têm rótulo `E8.5`; produziu métricas inválidas (agregado 0,848/0,928) e foi sobrescrita antes de congelar E017. O script foi corrigido para resumir por `sources`, e a execução válida usa exclusivamente D009–D011. Nenhum embedding foi reextraído.

**Resultado:** a extrapolação linear prevê composição muito melhor, mas extrapola centros de grupos raros/vazios de forma instável e perde amplamente no erro agregado. Copy-last é o baseline agregado a superar.

**Limitações:** somente seis grupos estão presentes no pequeno D011; os centros são avaliados apenas sob máscara do alvo. O K-means foi ajustado conjuntamente incluindo o holdout e os estágios oficiais, um vazamento estrutural explícito que impede alegação de generalização estrita.

**Decisão:** manter ambos como baselines; reservar E018.

### E018 — Transformer temporal mínimo

**Data:** 2026-09-24

**Marco:** M5.

**Hipótese:** Um Transformer numérico pequeno, treinado nas janelas conhecidas anteriores a E8.5, reduz o erro agregado de tokens no holdout D011/E8.5 em relação ao copy-last sem produzir proporções ou dispersões inválidas.

**Critério de decisão definido antes da execução:** `model_dim=128`, duas camadas, quatro cabeças, dropout pequeno, seed 42 e treino curto configurável; entradas de dois estágios e tempo alvo; loss simples de proporção, centro e dispersão mascaradas. Não usar D011 na normalização, treino, early stopping ou seleção. Comparar uma MLP temporal simples sob o mesmo split se o custo for baixo. Aceitar validade operacional se todas as saídas passarem os contratos e a execução for reproduzível; superioridade científica exige erro agregado menor que copy-last. Resultado negativo não interrompe a extrapolação E10.5 autorizada.

**Configuração:** seed 42; CLS 512/K=50; entradas de duas etapas; `model_dim=128`; duas camadas; quatro cabeças; dropout 0,05; AdamW `1e-3`; 250 épocas; seis janelas de treino com alvos E7.0–E8.25; D011/E8.5 exclusivamente holdout; MLP 128 sob o mesmo split. Normalização escalar calculada somente nos estados de treino.

**Comando:**

```bash
UV_CACHE_DIR=/tmp/ve-uv-cache uv run python src/scripts/run_e018_population_transformer.py \
  --cache /tmp/ve-m3/E015/compatible_m2/embeddings.npz \
  --tokens /tmp/ve-m3/E015/compatible_m2/tokens_k50.npz \
  --output-dir /tmp/ve-m5/E018 --epochs 250 --model-dim 128 \
  --layers 2 --heads 4 --dropout 0.05 --learning-rate 0.001 --seed 42 --threads 4
```

**Métricas:**

| Método | MSE proporção | L1 proporção | MSE centros | MSE dispersões | MSE agregado |
|---|---:|---:|---:|---:|---:|
| copy-last E017 | 0,001592 | 0,57423 | 0,001770 | 0,000359 | **0,003721** |
| linear E017 | 0,0000687 | **0,10728** | 0,162743 | 0,001075 | 0,163887 |
| MLP | 0,004693 | 0,94933 | 0,004472 | **0,000248** | 0,009413 |
| Transformer | 0,005810 | 1,06803 | 0,013487 | 0,000461 | 0,019757 |

Loss final de treino: Transformer `0,006519`; MLP `0,012667`. O Transformer atribuiu massa >1e-6 a 49 grupos, contra seis observados; a MLP atribuiu a oito.

**Artefatos:** `/tmp/ve-m5/E018/{transformer.pt,mlp.pt,predictions.npz,config.json,metrics.json,training_history.json}`.

**Resultado:** critérios operacionais atendidos (treino/inferência reprodutíveis; shapes válidos; proporções finitas/não negativas somando 1; dispersões positivas). A hipótese de superioridade foi rejeitada: copy-last vence no erro agregado, e a MLP sem atenção vence o Transformer.

**Limitações:** seis exemplos de treino, estágios iniciais extremamente pequenos, forte mudança de composição e vocabulário K=50 ajustado conjuntamente incluindo holdout/estágios oficiais. O resultado não estima generalização para E10.5.

**Decisão:** manter copy-last como recomendação de dinâmica segundo holdout; usar o Transformer somente para concluir a extrapolação exploratória autorizada e preservar as três variantes de expressão.

### E019 — Predição E10.5 exploratória ponta a ponta

**Data:** 2026-09-24

**Marco:** M5/M7 exploratório.

**Hipótese:** Após reajuste nas janelas conhecidas D003–D011, o Transformer operacional pode extrapolar tokens a E10.5 a partir dos estados oficiais E8.5/E9.5; resíduos de expressão de E9.5 devem preservar mais diversidade que o decoder cru, sem consultar E10.5 real.

**Critério de decisão definido antes da execução:** gerar 512 células com seed 42; proporções por softmax e dispersões por softplus; gerar latentes por centro/dispensão e resíduos latentes E9.5; comparar decoder cru, decoder + resíduo de expressão E9.5 e vizinho E9.5 usando apenas diagnósticos intrínsecos e distância a E9.5, nunca como score de E10.5. Exigir 32.285 genes na ordem oficial, `float32`, finitude e não negatividade. Registrar fallbacks. M001 mantém toda saída como não submetível.

**Configuração:** seed 42; sete janelas com alvos E7.0–E8.5; 250 épocas; Transformer 128/2 camadas/4 cabeças/dropout 0,05; AdamW `1e-3`; entradas finais D001/E8.5 e D002/E9.5; alvo temporal 10.5; 512 células; escala de resíduo latente limitada a `[0,3]`. Nenhum dado E10.5 foi lido.

**Comando:**

```bash
UV_CACHE_DIR=/tmp/ve-uv-cache uv run python src/scripts/run_e019_predict_e10_5.py \
  --cache /tmp/ve-m3/E015/compatible_m2/embeddings.npz \
  --tokens /tmp/ve-m3/E015/compatible_m2/tokens_k50.npz \
  --decoder /tmp/ve-m1/E011_covariance_w0.1/decoder.pt --e95 data/E95.h5ad \
  --output-dir /tmp/ve-m7/E019 --n-cells 512 --epochs 250 \
  --model-dim 128 --layers 2 --heads 4 --dropout 0.05 \
  --learning-rate 0.001 --seed 42 --threads 4
```

**Métricas diagnósticas contra amostra E9.5 (não são métricas do alvo E10.5):**

| Variante | Pseudobulk Pearson | Erro pseudobulk | Razão de variância | Covariância Pearson | RFF-MMD² | Únicas/512 |
|---|---:|---:|---:|---:|---:|---:|
| decoder cru | 0,94952 | 0,30487 | 0,04075 | 0,92011 | 0,28924 | 473 |
| decoder + resíduo E9.5 | **0,96292** | **0,27273** | **0,88172** | 0,59410 | 0,11572 | 473 |
| vizinho E9.5 | 0,94719 | 0,32206 | 0,68891 | 0,69983 | **0,10630** | 83 |

As proporções previstas somaram exatamente 1; 34 grupos receberam ao menos uma célula e não houve fallback. A correção residual preservou mais diversidade, mas reduziu a correlação de covariância em relação ao decoder cru.

**Artefatos:** `/tmp/ve-m7/E019/` contém `predicted_tokens.npz`, `transformer_final.pt`, configuração, histórico, métricas, contratos e:

- `e10_5_decoder_raw_512.h5ad`;
- `e10_5_expression_residual_e95_512.h5ad` (variante principal);
- `e10_5_nearest_e95_512.h5ad` (baseline agressivo).

Validação independente confirmou em cada arquivo shape `512 × 32.285`, genes na ordem oficial, `.X float32`, valores finitos e não negativos. Máximos: 5,861/6,795/6,224, compatíveis com a faixa log-normalizada observada. Os arquivos são densos e temporários.

**Validação de código:** a suíte focada terminou com `20 passed`; `git diff --check` e compilação dos cinco módulos novos passaram. A suíte integral continua interrompida na coleta pelos dois problemas históricos já registrados: ausência de `src.approaches.mouse_geneformer` e `src.scripts.subset_heart`. Nenhuma falha nova apareceu na suíte focada.

**Resultado:** pipeline ponta a ponta concluído sem correspondência célula-a-célula e sem acesso ao alvo oculto. A variante residual é a recomendação exploratória por recuperar diversidade e evitar a memorização mais forte do vizinho, mas não há evidência de qualidade em E10.5.

**Limitações:** M001 não tem proveniência temporal auditável e torna os resultados não submetíveis; Transformer perde para copy-last no holdout; apenas sete janelas de treino, mudança de domínio entre atlas externo e dados oficiais, K=50 ajustado incluindo holdout, decoder colapsado e 512 células possivelmente abaixo do limite oficial. Métricas E019 medem distância a E9.5, não verdade E10.5.

**Decisão:** concluir o objetivo acadêmico exploratório. Não selecionar uma submissão por essas métricas. Antes de submissão, resolver proveniência, reconfirmar regras/contagem, executar validador oficial e preferir dinâmica respaldada pelo holdout (copy-last/MLP) ou obter supervisão temporal permitida adicional.

### E020 — Transformer v2 com DE/ranking e RFF-MMD

**Data:** 2026-09-24. **Marco:** M5/M7. **Seed:** 42.

**Hipótese e critério:** losses diferenciáveis alinhadas às métricas e seleção por ganho relativo ao copy-last são operacionalmente treináveis. O smoke deveria completar geração, produzir gradientes finitos e três `.h5ad` válidos; não mede qualidade científica.

**Configuração smoke:** 24 células sintéticas, 32 genes selecionados (override barato do valor nominal 512), latente 8, K=5, 16 RFF, `tau=0,1`, top-k 8, bloco 8, duas épocas. Pesos DE/MMD 0,1. A configuração de servidor usa K=50, 2.048 genes, bloco 128, 512 RFF e as quatro arquiteturas/losses registradas em `server.yaml`.

**Comando:** `UV_CACHE_DIR=/tmp/ve-uv-cache uv run python -m src.scripts.run_population_transformer_v2 --config configs/population_transformer/smoke.yaml --smoke-test`.

**Resultado:** loss final `0,4134095` (`L_DE=2,7648654`, `L_MMD=1,3692300`); gradientes finitos. As variantes decoder cru, residual e vizinho passaram contratos `24×32`, `float32`, finitos e não negativos. Artefatos em `/tmp/ve-e020/smoke/`. Testes focados: `16 passed`, uma advertência conhecida do Transformer PyTorch.

Validação barata adicional nos dados reais: com seed 42, D001 foi separado em 14.287 treino + 2.500 reserva (zero sobreposição, 18 rótulos representados) e D002 em 14.557 + 2.500 (zero sobreposição, 21 rótulos). `celltype` foi lido somente para estratificação; nenhuma expressão foi densificada e o rótulo não é entrada do modelo. Um smoke real scGPT→decoder com 8 células/estágio, 32 genes e uma época completou em ~10 s (`MSE=0,22265`, razão de variância `0,05330`); é apenas teste de caminho, não configuração científica.

Um segundo smoke de integração criou artefatos equivalentes a quatro estágios externos + D001/D002, executou as fases `search`, `retrain` e `generate`, preservou checkpoints e produziu as três variantes com exatamente 2.500 células. Para manter custo baixo usou K=3, latente 4, 8 genes, quatro células por loss e uma época; os contratos das três saídas `2500×8` passaram. O score muito negativo da fixture (`-392001,95`) não possui interpretação científica: copy-last tinha erro de proporção exatamente zero e o denominador seguiu o epsilon declarado.

Na primeira execução com os caches reais, `numpy.multinomial` rejeitou proporções K=50 cuja soma em `float32` diferia de 1 após conversão estrita para `float64` (`sum(pvals[:-1]) > 1`). A tentativa é inválida e não gerou run selecionável. A amostragem foi corrigida para normalizar em `float64`, colocar a maior massa na última posição e defini-la como resto exato. O teste de regressão passou. Em seguida, uma busca real reduzida sobre os 44.084 embeddings (uma arquitetura 32/1/4, uma época, 32 genes, oito células por loss) completou oito runs sem erro; o melhor smoke foi estrutural com score relativo `-109,6075`. Esse score reduzido não é resultado científico e não substitui a configuração do servidor.

**Limitações/decisão:** a integração completa está validada apenas em fixture reduzida e não compara qualidade científica. O pipeline de servidor está implementado em quatro fases, mas a busca pesada, o retreino e os três arquivos oficiais `2500×32285` ainda não foram executados. Essa execução pendente deve fornecer as métricas científicas e pode produzir resultado negativo contra copy-last.

### E021 — Transformer residual com geração ancorada

**Data:** 2026-09-24. **Marco:** M5/M7. **Seed:** 42.

**Hipótese:** usar células reais do último estágio como âncoras e aplicar mudanças de baixa dimensão previstas pelo Transformer preservará esparsidade, diversidade e covariação melhor que decodificar embeddings scGPT para os 32.285 genes.

**Critério de decisão definido antes da execução científica:** avaliar primeiro E8.5→E9.5 conhecido; comparar a população final, e não o decoder intermediário, contra `copy_last` com a mesma contagem e seeds; exigir ao menos 95% de células únicas, monitorar zeros/variância/covariação e calcular DE, direção, MMD e variograma nos 32.285 genes. `copy_last` é somente controle e não candidato de saída do método.

**Código/configuração inicial:** `anchored.py` adiciona programas assinados por `TruncatedSVD`, aplicação de deslocamento por grupo sobre expressão real, preservação de zeros sem suporte explícito e amostragem que esgota cada pool antes de repetir. O scGPT permanece somente como encoder neste ciclo controlado. Mouse Geneformer foi autorizado pelo responsável como ablação posterior, mas não foi usado nem auditado neste experimento.

O retreino E020 também foi corrigido: a busca continua escolhendo a época por validação temporal real; o retreino com todos os dados executa exatamente esse orçamento e salva a última época com `validation_score=null`, em vez de usar o índice da época como score crescente.

**Comandos:**

```bash
UV_CACHE_DIR=/tmp/ve-uv-cache uv run pytest \
  tests/test_population_pipeline_v2.py \
  tests/test_population_transformer_v2.py \
  tests/test_population_temporal.py -q
uv run python -m compileall -q \
  src/approaches/population_transformer \
  src/scripts/run_population_transformer_v2.py
git diff --check
```

**Implementação final:** a cabeça de programas foi integrada ao Transformer; scores dos dois estágios entram nos tokens e o modelo prevê deltas normalizados por programa. A geração aplica deltas sobre células reais do último estágio, preserva zeros sem suporte, seleciona âncoras sem reposição e usa shrinkage residual independente para expressão e composição. O decoder scGPT saiu do caminho principal; M001 permanece apenas como encoder.

**Pseudo-holdout confirmado:** E8.25 externo como referência e E8.5 externo como alvo; 1.024 células únicas; todos os 32.285 genes; programas e avaliação seed 42; 32 programas; `α_expr=0,25`; `α_prop=0,25`.

| Métrica `veckit` | `copy_last` | E021 | Variação |
|---|---:|---:|---:|
| `de_score` | 0,0000 | 0,0917 | +0,0917 |
| `de_direction` | 0,0000 | 0,1261 | +0,1261 |
| `mmd_u` | 0,06525 | 0,06169 | -0,00356 |
| `variogram` | 0,001260 | 0,001256 | -0,000004 |
| `pb_rel_err` | 0,1063 | 0,1049 | -0,0014 |
| `composition_JSD` | 0,0071 | 0,0062 | -0,0009 |
| `pseudobulk_pearson` | 0,9939 | 0,9941 | +0,0002 |

Uma população de 512 células com avaliação fixada foi repetida variando somente a inicialização do Transformer. Seeds 43/44 mantiveram ganho de direção, mas não repetiram a melhora simultânea de MMD/variograma; a estabilidade é, portanto, parcial. Um ensemble por mistura preservou DE/direção/MMD, mas piorou variograma e não foi escolhido.

**Geração E10.5:** o modelo final foi retreinado por três épocas — orçamento escolhido pelo melhor checkpoint do pseudo-holdout — usando todas as transições externas permitidas e E8.5→E9.5 oficial. Nenhum dado E10.5 foi lido. O artefato `outputs/population_transformer/E021/final_seed42/e10_5_anchored_2500.h5ad` tem 2.500 × 32.285, `float32`, valores finitos/não negativos, 2.500 células únicas, nenhuma âncora E9.5 repetida e fração de zeros 0,87722.

**Comandos adicionais:**

```bash
UV_CACHE_DIR=/tmp/ve-uv-cache uv run python -m src.scripts.run_e021_anchored \
  --output-dir outputs/population_transformer/E021/confirm_seed42_n1024 \
  --n-cells 1024 --n-programs 32 --epochs 250 --patience 25 \
  --seed 42 --program-seed 42 --evaluation-seed 42 --device auto \
  --scales 0.25 1 --proportion-scale 0.25

UV_CACHE_DIR=/tmp/ve-uv-cache uv run python -m src.scripts.run_e021_generate \
  --output-dir outputs/population_transformer/E021/final_seed42 \
  --n-cells 2500 --epochs 3 --seed 42 --device auto
```

O `veckit --task T1` foi executado separadamente para `copy_last`, `anchored_0.25` e `anchored_1`, sempre com o mesmo alvo, referência, contagem, genes e seed.

**Validação de código:** `16 passed`; compilação e `git diff --check` passaram.

**Limitações:** superioridade conjunta foi confirmada somente na seed 42. A quantidade de transições continua pequena, o pseudo-holdout é de domínio externo e a diferença de variograma é muito pequena. A candidata E10.5 é estruturalmente válida, mas não possui avaliação possível contra o alvo oculto.

**Decisão:** concluir E021 como resultado parcialmente positivo e preservar a candidata seed 42. Não trocar para Mouse Geneformer ainda; a próxima intervenção deve reduzir variância entre inicializações mantendo o protocolo de avaliação fixo.

**Resultado no leaderboard informado pelo responsável:**

| Métrica | E020 anterior | E021 | Delta | `copy_last` |
|---|---:|---:|---:|---:|
| `de_score` | 37,9 | 38,8 | +0,9 | 50,0 |
| `de_direction` | 46,2 | 51,4 | +5,2 | 50,0 |
| `mmd_u` | 38,8 | 48,4 | +9,6 | 50,0 |
| `variogram` | 42,7 | 48,5 | +5,8 | 50,0 |
| ponderado oficial | 41,21 | 46,77 | +5,57 | 50,00 |

O resultado confirma que ancoragem em células reais resolveu a maior parte da perda distribucional e de covariação. `de_direction` superou o baseline, enquanto `de_score` permanece 11,2 pontos abaixo e passa a ser o gargalo dominante. A decisão E021 é atualizada para **resultado positivo no leaderboard**, ainda sem superioridade agregada sobre `copy_last`.

### E022 — Loss DE assinada em múltiplos cortes

**Data:** 2026-09-24. **Marco:** M5/M7. **Seed:** 42.

**Hipótese:** uma loss diferenciável separada para genes positivos e negativos, avaliada simultaneamente nos cortes top-50, 100, 250, 500 e 1.000, melhora `de_score` sem regredir MMD e variograma.

**Implementação:** para cada corte, a loss cria objetivos binários balanceados one-vs-all para os maiores deltas positivos e negativos. O delta predito é calculado no pseudobulk final diferenciável, incluindo proporções previstas, expressão-base por grupo e deltas reconstruídos pelos programas. Os cortes são definidos pelo alvo conhecido e destacados do gradiente.

**Configuração:** mesmo pseudo-holdout fixo E021 de 512 células e 32.285 genes; 32 programas; `α_expr=α_prop=0,25`; seeds de programa/avaliação 42; pesos da nova loss `{0,05, 0,1, 0,2}`; temperatura 0,1. O scorer foi executado contra exatamente o mesmo alvo e referência do E021.

| Configuração | `de_score` | `de_direction` | `mmd_u` | `variogram` |
|---|---:|---:|---:|---:|
| E021 sem loss multicut | 0,0476 | 0,1867 | 0,07179 | 0,001332 |
| peso 0,05 | -0,0095 | 0,1481 | 0,07719 | 0,001403 |
| peso 0,10 | -0,0095 | 0,1449 | 0,07822 | 0,001439 |
| peso 0,20 | 0,0190 | 0,1642 | 0,07804 | 0,001407 |

**Validação de código:** o novo teste confirma loss menor para ranking up/down correto que para ranking invertido e gradientes finitos. Suíte focada: `17 passed`; compilação e `git diff --check` passaram.

**Resultado:** nenhum peso supera E021 em recuperação DE; MMD e variograma também regridem. A hipótese foi rejeitada. O provável motivo é incompatibilidade entre uma classificação binária rígida nos 32.285 genes e o subespaço de somente 32 programas, além de competição com as losses estruturais.

**Decisão:** preservar a implementação como ablação opt-in (`--de-weight`, default zero), não retreinar nem submeter nova candidata e manter E021 seed 42 como melhor método.

### E023 — Base híbrida temporal/DE

**Hipótese pré-registrada:** acrescentar direções temporais enriquecidas para sinais positivos/negativos estáveis amplia a capacidade DE sem destruir a distribuição ancorada.

**Protocolo:** E021 fixo, D010 referência e D011 alvo, 32.285 genes, 512 células primeiro; program_seed=evaluation_seed=42; Transformer seed=42 (43/44 somente após gates); escalas expressão/composição 0,25; loss multicut desligada. Comparar 32 gerais, 32+16 DE, 32+32 DE e 64 gerais. Mesma arquitetura 128/2/4, dropout 0,05, AdamW lr=0,001, weight_decay=0,0001, até 250 épocas, patience=25. Seleção de época idêntica a E021.

**Construção:** SVD geral preservada; SVD residual sobre deltas por grupo, pseudobulk e partes positivas/negativas ponderadas por estabilidade de sinal entre transições de treino. Ortogonalização contra a base geral; D011 não participa da construção. Cache scGPT/K50 herdado inclui holdout: limitação estrutural preservada e explicitada.

**Gates definidos antes da execução:** DE estritamente maior que E021; direção pelo menos 95% do E021; MMD/variograma no máximo 102% do E021; células únicas >=95%; zeros a até 2 pontos percentuais do alvo. Confirmação em 1.024 apenas para aprovadas; mesmas referências e alvos, seeds fixos. Não gerar E10.5 antes da confirmação/estabilidade. Parar se nenhuma configuração passar ou após três intervenções negativas consecutivas.

**Código/dados:** árvore não commitada herdada, alterações pequenas opt-in; D003–D010 treino, D011 avaliação/seleção de época, M001 permitido por decisão registrada. Nenhuma leitura E10.5. E021/E022 preservados. GPU detectada: RTX4050 6 GiB; RAM 27 GiB.

**Artefatos:** `outputs/population_transformer/E023/<configuração>/`. Resultados e comandos serão acrescentados após execução.

**Resultados E023 — mesma avaliação 512 células:**

| Configuração | DE ↑ | direção ↑ | MMD ↓ | variograma ↓ | pb_rel_err ↓ | JSD ↓ | PB Pearson ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| copy_last | 0,0000 | 0,0000 | 0,07805 | 0,001375 | 0,1082 | 0,0075 | 0,9937 |
| E021 32 gerais | 0,0476 | 0,1867 | 0,07179 | 0,001332 | 0,1061 | 0,0052 | 0,9940 |
| E023 32+16 | 0,0286 | 0,1593 | 0,07484 | 0,001397 | 0,1079 | 0,0047 | 0,9938 |
| E023 32+32 | 0,0095 | 0,0985 | 0,08337 | 0,001480 | 0,1123 | 0,0099 | 0,9933 |
| 64 gerais | inválido | — | — | — | — | — | — |

32+16 piorou MMD 4,25% e variograma 4,88%; 32+32 piorou 16,13% e 11,11%. Ambas falharam também DE e direção. Todas as populações válidas têm 512/512 células únicas; zeros: 90,586% (32+16), 90,716% (32+32), alvo 90,858%. Contrato 512×32.285, genes/ordem, float32, finitude e não negatividade passaram; alvo e referência idênticos aos E021 confirmados por comparação dos arrays. Erro máximo de ortogonalidade ~1,07e-6. Épocas escolhidas (índice zero): 2 e 11.

**Falha registrada:** 64 gerais pediu mais componentes do que as 37 linhas observadas permitem; falhou explicitamente antes do treino. Registro `general64_seed42_n512/failure.json`. Não houve OOM, leitura de E10.5 ou transferência para servidor.

**Validação e artefatos:** 18 testes focados passaram; compileall e diff check passaram. Auditoria, hashes/tamanhos e configurações em `outputs/population_transformer/E023/audit.json`; hashes de código em `code_hashes.json`. Comandos completos, método e contribuição Ollama descartada em `docs/E023_HYBRID_PROGRAMS.md`. O baseline 32 foi retreinado para verificar ausência de alteração involuntária.

**Decisão:** rejeitar ambas as bases híbridas testadas. Encerrar pela condição explícita de nenhuma configuração passar gates. Não executar 1.024 células, seeds 43/44, ensemble, loss multicut nem gerar E10.5. Não interpretar ausência de melhora como prova de que qualquer programa híbrido falhará: base, previsibilidade e loss normalizada por dimensão continuam acopladas. Não houve ganho DE que justificasse o ramo de shrinkage. E021 segue melhor candidata; copy_last permanece controle.

**Próximo passo recomendado:** separar capacidade de representação e previsibilidade temporal em validações internas somente de treino antes de propor E024; eventual Mouse Geneformer requer auditoria de corpus/licença/hash. Nenhum encoder foi trocado neste ciclo.

### E024 — Correção simples por tendência gênica recente

**Autorização:** responsável pediu nova busca após parada E023, priorizando simplicidade e Ollama para tarefas mecânicas.

**Hipótese pré-registrada:** a tendência de pseudobulk entre os dois últimos estágios conhecidos contém informação gene-específica perdida pelos 32 programas. Somar uma pequena fração dessa tendência à população E021 pode melhorar DE sem novo encoder, loss ou arquitetura. Preservar zeros e não parear células.

**Configuração inicial:** correção `max(x_E021 + w*(pb_E8.25-pb_E8.0)*I(x_E021>0),0)`, w={0,0625;0,125;0,25}. Equivale a expression_scale=0,25 vezes peso de tendência {0,25;0,5;1}. Médias completas apenas D009/D010; referência/alvo fixos E021, 512 células, seeds de programa/modelo/avaliação=42. Não usar D011 na construção. E021 continua núcleo temporal e composição. Sem treino adicional. Critérios E023 mantidos: DE maior, direção >=95%, MMD/variograma <=102%, únicas>=95%, zeros a até 2pp do alvo. Só confirmar 1.024 se passar; repetir seeds 43/44 se confirmação passar. No máximo três hipóteses pequenas negativas neste novo ciclo.

**Código:** árvore herdada sem commit sobre 5be5ecb; fontes permitidas inalteradas; nenhuma leitura E10.5. Ollama solicitado somente para docstring de função NumPy.

**Triagem 512:** w=0,0625: DE 0,0857; direção 0,1784; MMD 0,07119; variograma 0,001340 (passa). w=0,125: 0,0952/0,1741/0,07068/0,001350 (falha direção). w=0,25: 0,1143/0,1653/0,06995/0,001379 (falha direção/variograma). Todos 512 únicos, zeros 90,739%. Somente w=0,0625 autorizado para confirmação 1.024. Ollama sugeriu docstring mecanicamente correta, revisada e resumida; teste confirma zeros, clipping, dtype e ausência de mutação. 19 testes focados passaram.

**Confirmação 1.024 E024:** DE=0,1468 (E021 0,0917), direção=0,1069 (0,1261), MMD=0,06112 (0,06169), variograma=0,001264 (0,001256). Apesar do ganho DE de 60%, direção regrediu 15,2%, falhando o gate. Rejeitado como candidata; sem geração E10.5, sem seeds adicionais. População 1.024 única e contrato válido. Próxima hipótese restringe correção aos genes mais fortes para reduzir perturbação do ranking global.

### E025 — Tendência somente em genes de maior mudança

**Hipótese pré-registrada:** E024 melhora DE, mas perturba o ranking de muitos genes de pequena mudança. Aplicar exatamente a mesma correção somente aos top-250 ou top-1.000 genes por mudança absoluta observada em D009→D010 preservará direção global. Nenhum gene selecionado pelo alvo.

**Configuração:** top={250,1000}, peso={0,125;0,25}, mesmos dados/seeds e gates E024. Quatro correções baratas de E021; sem treino adicional, encoder ou arquitetura novos. Escolher melhor DE entre aprovadas em 512 e confirmar somente essa em 1.024. Escopo permitido pela continuação do responsável. Implementação é uma máscara binária adicional sobre o delta de E024.

**Triagem E025 512:** top250/w0,125: 0,1048/0,1816/0,07083/0,001341; top250/w0,25: 0,1048/0,1815/0,07000/0,001355; top1000/w0,125: 0,1048/0,1792/0,07074/0,001347; top1000/w0,25: 0,1238/0,1750/0,06998/0,001371 (ordem DE/direção/MMD/variograma). Última falha direção/variograma. As três primeiras passam; empate DE resolvido pela menor intervenção: top250/w0,125, também melhor direção/variograma. Desempate explicitado após triagem, antes da confirmação; não foi critério originalmente pré-registrado. Confirmar top250/w0,125 em 1.024.

**Confirmação E025 1.024 seed42:** DE=0,1743; direção=0,1199; MMD=0,06074; variograma=0,001265; pb_rel_err=0,1055; JSD=0,0059; PB Pearson=0,9940. Passa gates, porém direção está muito próxima do limite de 0,119795 (95% de 0,1261). Ganho DE de 90,1%; direção -4,92%, MMD -1,54%, variograma +0,72%. 1.024 células únicas, zeros 90,662%. Iniciada estabilidade nas seeds de Transformer 43/44; programas/avaliação permanecem 42 e alvo/referência exatamente os E021 de 1.024.

**Estabilidade E025 1.024:** seeds42/43/44: DE 0,1743/0,1743/0,1560; direção 0,1199/0,1025/0,0955; MMD 0,06074/0,06265/0,06193; variograma 0,001265/0,001266/0,001268. Ganho DE consistente, gates conjuntos apenas seed42. Estatísticas completas em E025/stability.json. Não alegar estabilidade global. Novos treinos E021 de comparação usam epochs escolhidas 2 (índice zero), sem alteração de programas ou avaliação.

### E026 — Reduzir a competição das saídas auxiliares

**Hipótese pré-registrada:** E021 gera expressão com programas e âncoras; centros/dispensões latentes previstos não entram nessa geração. Reduzir o peso da loss estrutural de 1 para 0,1 pode liberar o Transformer para os programas sem adicionar complexidade. Mantém-se a mesma rede e todos os dados/seeds/escala E021. Uma única configuração nova, structural_weight=0,1; testar saída pura e correção E025 top250/w0,125. Critérios iguais E025; confirmar apenas se passar triagem 512. Não aumentar dimensão nem usar loss multicut. Comparação registra a alteração no critério de early stopping, que também usa o peso 0,1.

**Resultado:** na triagem fixa de 512 células, `structural_weight=0,1` obteve DE `0,0762`, direção `0,1598`, MMD `0,07309` e variograma `0,001380`, contra `0,0476/0,1867/0,07179/0,001332` do E021. Apesar do ganho de DE, falhou simultaneamente os gates de direção, MMD e variograma. Rejeitado sem correção E025, confirmação em 1.024 ou nova candidata.

### E027 — Kernel PCA aproximada e entrada celular crua

**Data:** 2026-09-25. **Marco:** M5/M7. **Seed:** 42.

**Hipótese e critério:** trocar scGPT por uma PCA não linear e remover os resumos de grupo pode conservar informação celular útil. Comparar no pseudo-holdout fixo E8.25→E8.5 do E021, com os mesmos 512 alvos e referência. Uma alternativa só melhora o estado atual se elevar DE sem regressão material de direção, MMD, variograma, diversidade ou unicidade.

**Método:** PCA de kernel RBF aproximada por 256 landmarks de Nyström, seguida de PCA para 32 dimensões, sobre 512 genes variáveis escolhidos apenas em D003–D010. O pre-image cru é uma regressão ridge por estatísticas suficientes. Foram comparados (a) K=32 resumos de proporção/média/dispersão e (b) 128 células individuais por estágio. A loss da variante celular combina média, dispersão e sliced Wasserstein e não usa pares célula-a-célula. Cada saída foi reconstruída por regressão crua, regressão + resíduo empírico da célula E8.25 mais próxima no latente, ou expressão do vizinho mais próximo.

| Entrada / decoder | DE ↑ | direção ↑ | MMD ↓ | variograma ↓ | variância | únicas |
|---|---:|---:|---:|---:|---:|---:|
| E021 atual | 0,0476 | 0,1867 | 0,07179 | 0,001332 | — | 512 |
| agrupada / cru | 0,0095 | 0,1384 | 0,13986 | 0,014779 | 0,072 | 512 |
| agrupada / resíduo | -0,0190 | 0,0382 | 0,09213 | 0,003624 | 0,923 | 512 |
| agrupada / vizinho | -0,0095 | -0,0170 | 0,07855 | 0,001386 | 0,945 | 508 |
| células cruas / cru | 0,0667 | 0,1003 | 0,18999 | 0,015067 | 0,064 | 512 |
| células cruas / resíduo | **0,0952** | 0,0576 | 0,12592 | 0,007172 | 0,921 | 512 |
| células cruas / vizinho | 0,0476 | 0,0069 | 0,08488 | 0,002762 | 0,977 | 174 |

**Comandos:** `uv run python -m src.scripts.run_e027_nonlinear_pca --output-dir outputs/population_transformer/E027/fixed_eval_seed42_n512 --seed 42 --n-cells 512 --device auto`; depois `uv run veckit --task T1` para cada uma das seis saídas contra os mesmos `reference.h5ad` e `target.h5ad`. Testes focados: `10 passed`; `compileall` e `git diff --check` passaram.

**Resultado e decisão:** a PCA não linear não resolveu o gargalo do decoder cru, que preservou apenas 6,4–7,2% da variância. O resíduo recuperou diversidade, mas não direção nem métricas distribucionais. Células cruas aumentaram o melhor DE para 0,0952, porém reduziram direção em 69% e pioraram MMD em 75% e variograma em mais de 5× frente ao E021. O vizinho cru colapsou para 174 células únicas. Rejeitar todas as variantes, não confirmar em 1.024 e manter E021 como candidata.

**Limitações:** uma configuração de kernel/dimensão, uma seed, somente 512 células e corpus temporal pequeno. O resultado rejeita esta implementação controlada; não prova que toda representação não linear ou todo Transformer de células falhará.

### E028 — Apenas dados oficiais e escala do Transformer

**Data:** 2026-09-25. **Marco:** M5/M7. **Seed:** 42.

**Hipótese:** retirar todas as fontes com sufixo `_ex` reduz mudança de domínio; aumentar a capacidade do Transformer pode compensar a perda de transições temporais.

**Limite experimental prévio:** sem `_ex`, existem apenas E8.5 e E9.5. Não há um terceiro estágio permitido para avaliar extrapolação. E028 mede somente capacidade de aprender E8.5→E9.5 em células reservadas do mesmo par de estágios. Não mede qualidade em E10.5 e não pode selecionar uma submissão.

**Dados e configuração:** somente D001/D002; nenhum caminho `_ex`. Por estágio: 1.024 células de treino, 256 de validação e 512 de teste, sem sobreposição. Nyström-RBF+PCA com 512 genes, 256 landmarks e 32 dimensões; decoder com resíduo empírico; loss populacional sem pares. Modelos: pequeno 64/2 camadas/4 cabeças (71.136 parâmetros), médio 128/4/4 (538.272), grande 256/6/8 (3.179.296). Baseline: deslocamento da média latente E8.5→E9.5 aprendido no treino.

| Modelo | DE ↑ | direção ↑ | MMD ↓ | variograma ↓ | pb_rel_err ↓ |
|---|---:|---:|---:|---:|---:|
| deslocamento médio | **0,6200** | **0,4759** | **0,03006** | **0,002763** | **0,0633** |
| Transformer pequeno | 0,4400 | 0,3182 | 0,04106 | 0,004546 | 0,0892 |
| Transformer médio | 0,4200 | 0,2806 | 0,05036 | 0,006458 | 0,1230 |
| Transformer grande | 0,3200 | 0,2246 | 0,11061 | 0,016895 | 0,2791 |

As perdas de validação também pioraram com a escala: `0,000643`, `0,002040` e `0,010315`. Todos os modelos geraram 512 células únicas e saídas válidas de 512 × 32.285.

**Comandos:** `uv run python -m src.scripts.run_e028_official_only --output-dir outputs/population_transformer/E028/seed42_n512 --seed 42 --device auto`; `uv run veckit --task T1` para as quatro saídas; testes focados, `compileall` e `git diff --check`.

**Decisão:** aumentar a complexidade não ajuda neste regime; piora todas as métricas de forma monotônica. O baseline simples é preferível para a transição conhecida. E028 não fornece evidência para remover `_ex` do treino da candidata E10.5, porque isso elimina toda validação temporal possível. Manter E021 e não gerar nova candidata.

### E029 — Transição oficial pareada por grupos compartilhados

**Data:** 2026-09-25. **Marco:** M5/M7. **Seed:** 42.

**Correção de escopo:** E028 comparou populações de células aleatórias. E029 implementa o desenho solicitado: um `MiniBatchKMeans(K=32)` é ajustado uma única vez sobre os latentes das células de treino E8.5+E9.5. Para cada ID `k`, o input contém proporção, centro e dispersão do grupo em E8.5; o alvo contém as mesmas estatísticas do grupo `k` em E9.5. Não existem pares de células. O par de grupos significa ocupação da mesma região latente compartilhada, não linhagem comprovada.

**Split e geração:** somente D001/D002. Por estágio, 1.024 células treinam embedding/K-means/Transformer e 256 selecionam checkpoint. O teste usa pool independente de 2.048 células E8.5 para gerar 512 células e 512 células E9.5 como alvo. A saída amostra âncoras conforme proporções previstas e aplica centro e dispersão futuros do respectivo grupo, seguida do decoder com resíduo empírico.

| Modelo | DE ↑ | direção ↑ | MMD ↓ | variograma ↓ | pb_rel_err ↓ |
|---|---:|---:|---:|---:|---:|
| copiar grupos E8.5 | 0,0645 | 0,2874 | 0,03487 | **0,001206** | 0,1052 |
| delta observado por grupo | **0,6129** | **0,5140** | 0,02336 | 0,002486 | **0,0703** |
| Transformer pequeno, 77.505 parâmetros | 0,4516 | 0,4778 | **0,01676** | 0,004058 | 0,0796 |
| Transformer médio, 550.977 parâmetros | 0,3387 | 0,4197 | 0,02230 | 0,004916 | 0,1147 |
| Transformer grande, 3.204.673 parâmetros | 0,1613 | 0,2323 | 0,02996 | 0,005172 | 0,1361 |

**Resultado:** o pareamento por grupos capturou mudança útil: tanto o delta direto quanto o Transformer pequeno superaram copiar E8.5 em DE, direção, MMD e pseudobulk. O Transformer pequeno obteve o melhor MMD, mas o delta direto venceu DE, direção e pseudobulk. Aumentar a rede piorou monotonicamente as métricas e a validação (`0,00613→0,01516→0,01739`). Todos os métodos produziram 512 células únicas e passaram o contrato.

**Decisão:** o desenho correto é o de grupos compartilhados, e não células aleatórias. Para apenas uma transição, usar o Transformer pequeno ou, preferencialmente como baseline, o delta direto por grupo. Não aumentar complexidade. O resultado continua sendo diagnóstico da transição conhecida e não demonstra extrapolação para E10.5.

**Geração E10.5 solicitada:** foram produzidas duas candidatas de 2.500 células sem leitura do alvo E10.5. Ambas usam um pool de 5.000 âncoras E9.5. `group_delta` reaplica ao estado E9.5 o delta por grupo observado E8.5→E9.5; `small` aplica ao estado E9.5 o checkpoint pequeno escolhido na época 246. Após decoder + resíduo, cada célula foi restaurada para `log1p(CP10k)`.

- `outputs/population_transformer/E029/final_seed42/e10_5_group_delta_2500.h5ad`: 2.500 únicas, 24 grupos, zeros `0,60732`, faixa `0–6,41452`, SHA-256 `ec9bb5299712a2dab32cd1b69064cf1204b2afdf11a4c9ab383249718733d3b6`.
- `outputs/population_transformer/E029/final_seed42/e10_5_small_2500.h5ad`: 2.500 únicas, 32 grupos, zeros `0,59886`, faixa `0–9,08759`, SHA-256 `0420d2c0137153dbc2a75da942a85ee12def6cbadd0e9a58af2f3bd4e12b496a`.

Os dois arquivos têm 2.500 × 32.285, ordem oficial, `float32`, valores finitos/não negativos e soma `expm1` por célula igual a 10.000 dentro de erro máximo `0,0049`. O máximo da variante `small` é alto em relação aos dados observados e deve ser tratado como risco de extrapolação. Esses arquivos são candidatos experimentais; não há avaliação local contra E10.5 oculto.

**Leaderboard informado pelo responsável:** `group_delta` obteve DE/direção/MMD/variograma `44,8/56,5/54,0/34,4` (ponderado `48,405`); `small` obteve `46,3/58,0/54,6/30,8` (ponderado `48,615`). Ambos melhoraram DE/direção/MMD frente ao E021, mas o caminho PCA+resíduo regrediu fortemente variograma.

### E030 — Decodificação esparsa ancorada em expressão

**Hipótese:** a densidade artificial do decoder PCA (`~40%` de entradas não zero, contra `~12%` em E9.5) é a causa principal da regressão do variograma. Manter PCA/K-means para prever grupos e proporções, mas aplicar o delta gênico E8.5→E9.5 somente em genes ativos de células E9.5 reais, deve preservar esparsidade e covariação.

**Configuração:** sempre três modelos — `group_delta`, Transformer `small` e Transformer `medium` — com as mesmas 5.000 âncoras E9.5, 2.500 saídas, seed 42 e escalas de expressão `0,125` e `0,25`. A saída é restaurada para `log1p(CP10k)`. Nenhum dado E10.5 foi lido.

**Validação estrutural:** as seis candidatas têm 2.500 células únicas, 32.285 genes, ordem oficial, `float32`, finitude e não negatividade. A fração de zeros ficou entre `0,87708` e `0,87854`, alinhada a E9.5/E021; máximos `6,8998` na escala 0,125 e `6,9883` na 0,25. Isso corrige o defeito estrutural mais provável do variograma, mas somente o leaderboard pode confirmar o ganho em E10.5.

**Decisão:** comparar sempre o trio delta/small/medium. Priorizar inicialmente escala 0,125 por ser a intervenção mais conservadora; manter 0,25 como segunda grade controlada. Artefatos em `outputs/population_transformer/E030/final_seed42/`.

**Leaderboard informado pelo responsável:** `small_anchored_0.125` obteve DE/direção/MMD/variograma `38,9/52,2/49,5/48,1` (ponderado `47,245`); `small_anchored_0.25` obteve `39,7/52,7/49,9/48,0` (ponderado `47,67`). Preservar todos os zeros recuperou o variograma de `30,8` no E029 small para aproximadamente `48`, mas perdeu a maior parte dos ganhos de DE, direção e MMD.

### E031 — Ativação seletiva de zeros por prevalência

**Hipótese pré-registrada:** E029 ativa zeros de forma quase global, enquanto E030 proíbe toda ativação. Permitir somente genes cuja prevalência aumentou de forma consistente dentro do mesmo grupo E8.5→E9.5, usando o padrão conjunto de uma célula doadora E9.5 do grupo, deve recuperar parte de DE/direção/MMD sem perder a esparsidade responsável pelo variograma de E030.

**Diagnóstico anterior à hipótese:** E9.5 tem fração de zeros `0,87779` e mediana de 3.878 genes expressos/célula. E029 `group_delta/small` reduziu zeros a `0,60732/0,59886`, elevou a mediana a `12.711/12.957,5` e aumentou prevalência em mais de 5 pontos percentuais para `22.369/22.481` genes. E030 escala 0,125 restaurou zeros a `0,87854/0,87708`, medianas `3.820/3.887,5` e deixou no máximo um gene com aumento de prevalência maior que 5 pontos. Portanto, os dois caminhos ocupam extremos opostos de ativação.

**Política fixada antes da execução:** somente D001/D002 e grupos K=32 de E029; seed 42; comparar obrigatoriamente `group_delta`, `small` e `medium` nas mesmas 512 células-alvo. Um gene é ativável no grupo apenas se `prevalência_E9.5 >= 0,10`, ganho de prevalência E8.5→E9.5 `>= 0,05` e delta médio positivo. Genes já expressos recebem escala `0,25`. Zeros elegíveis copiam conjuntamente o suporte de uma célula E9.5 do mesmo grupo, sem pareamento com o alvo, recebem `0,125 ×` a expressão doadora e são limitados aos 256 genes de maior confiança por célula. Fallback de grupo deve ser contado. A saída é renormalizada para `log1p(CP10k)`.

**Comparadores locais:** (1) decoder PCA + resíduo E029; (2) ancoragem rígida que preserva todos os zeros, sob as mesmas âncoras, proporções e escala expressa 0,25; (3) ativação seletiva. E9.5 reservado é alvo conhecido apenas da transição E8.5→E9.5; isto não mede E10.5.

**Gates pré-registrados para gerar 2.500 células:** contratos válidos e pelo menos 95% de células únicas nos três modelos; fração de zeros a no máximo 2 pontos percentuais do alvo; frente à ancoragem rígida, DE e direção não podem piorar e ao menos uma deve melhorar em pelo menos dois dos três modelos; MMD não pode piorar mais de 2% e variograma mais de 5% em nenhum modelo. Se qualquer gate comum falhar, registrar o resultado e não gerar E10.5/2.500.

**Configuração:** seed 42; `min_target_prevalence=0,10`; `min_prevalence_gain=0,05`; `expressed_scale=0,25`; `activation_scale=0,125`; `max_activations_per_cell=256`; sem E10.5 real, fonte externa ou pareamento celular.

**Resultado local em 512 células:**

| Modelo | Variante | DE ↑ | direção ↑ | MMD ↓ | variograma ↓ | zeros |
|---|---|---:|---:|---:|---:|---:|
| group_delta | rígida | 0,3548 | 0,4079 | 0,02467 | 0,000975 | 0,88030 |
| group_delta | seletiva | **0,4194** | **0,4307** | **0,02452** | **0,000837** | 0,87243 |
| small | rígida | 0,3226 | 0,4022 | 0,02363 | 0,000978 | 0,88101 |
| small | seletiva | **0,3710** | **0,4278** | **0,02349** | **0,000829** | 0,87321 |
| medium | rígida | **0,4032** | 0,4308 | 0,02271 | 0,000935 | 0,87844 |
| medium | seletiva | **0,4032** | **0,4526** | **0,02271** | **0,000831** | 0,87067 |

A variante seletiva melhorou direção e variograma nos três modelos, melhorou DE em dois e empatou no terceiro; MMD melhorou em dois e empatou, no arredondamento do scorer, no medium. Todas as nove saídas locais têm 512/512 células únicas e contrato válido. Frente à ancoragem rígida, o variograma caiu 14,2%, 15,2% e 11,1%, portanto nenhum gate comum falhou. A política ativou em média 250,7–253,9 zeros por célula e não usou fallback no delta; small/medium tiveram 4/6 fallbacks de doador no holdout.

**Geração E10.5 autorizada pelos gates:** o mesmo split de treino e a mesma política foram congelados; uma falha intermediária em que a contagem final alterava o split foi detectada antes do fechamento, corrigida separando `test_cells=512` de `n_cells=2500`, e os três artefatos foram regenerados. Nenhum dado E10.5 foi lido.

| Modelo | zeros | únicas | máximo | SHA-256 |
|---|---:|---:|---:|---|
| group_delta | 0,87107 | 2.500 | 6,9841 | `d8d4bec9953d6b6cd448fcc649d070dee8cf6927ef2b916f77c7420015646815` |
| small | 0,86992 | 2.500 | 6,9844 | `319957a971b53267dfae948584973e4c4add2b0de7d78c17a4878f165ed90875` |
| medium | 0,86990 | 2.500 | 6,9839 | `dd547a6e57ef368a9464b9ee7932cee68113e7acdfce1df39695c6ba309d13da` |

Os três arquivos têm 2.500 × 32.285, ordem oficial, `float32`, valores finitos/não negativos e erro máximo de soma CP10k `0,001953`. Artefatos, configurações e relatórios: `outputs/population_transformer/E031/seed42_k32_n512/` e `outputs/population_transformer/E031/final_seed42/`.

**Decisão:** E031 passa integralmente os gates locais pré-registrados e é uma candidata controlada para comparação externa, sempre como trio. O resultado local mede a transição conhecida e não demonstra desempenho em E10.5; não inferir propriedades do alvo oculto a partir de eventual leaderboard.

**Leaderboard E031 informado pelo responsável:** DE/direção/MMD/variograma `40,5/53,2/49,6/46,8`. A intervenção recuperou parte do DE frente ao E030, mas MMD permaneceu abaixo do E029 e o compromisso não justificou substituir a geometria densa como ponto de partida do próximo ciclo.

### E032 — Shrinkage da mudança do decoder somente em zeros

**Hipótese pré-registrada:** o E029 usa `raw_pred + (anchor_real - raw_anchor)`, equivalente a `anchor_real + (raw_pred - raw_anchor)`. Reduzir apenas o resíduo empírico em zeros seria incorreto e tenderia a aumentar a densidade, porque nesse suporte o resíduo é `-raw_anchor`. Em vez disso, manter a mudança completa nos genes expressos e multiplicar somente a mudança positiva do decoder nos zeros por beta deve preservar o sinal DE/distribucional do E029 com menos densificação.

**Fórmula:** `change = raw_pred - raw_anchor`; para `anchor_real > 0`, `output = max(anchor_real + change, 0)`; para `anchor_real == 0` com suporte no grupo E9.5, `output = beta * max(change, 0)`; sem qualquer expressão no grupo E9.5 de treino, manter zero. Renormalizar para `log1p(CP10k)`.

**Configuração fixada antes da execução:** somente D001/D002; K=32 e checkpoints E029; `beta={0,10;0,20}`; seed 42; 512 células; comparar obrigatoriamente `group_delta`, `small` e `medium` sob os mesmos splits. Sem E10.5 real, fonte externa ou pares celulares.

**Gates para gerar 2.500:** selecionar um único beta pelos resultados locais agregados. Em cada um dos três modelos, reter pelo menos 85% do DE e 90% da direção do decoder E029; MMD não piorar mais de 10%; variograma melhorar pelo menos 20%; pelo menos 95% de células únicas; contrato válido. Entre betas aprovados, escolher o de maior fração de zeros; empate pelo menor MMD médio. Se nenhum passar em todos os modelos, registrar e não gerar 2.500.

**Resultados em 512 células:**

| Modelo | Variante | DE ↑ | direção ↑ | MMD ↓ | variograma ↓ | zeros |
|---|---|---:|---:|---:|---:|---:|
| group_delta | E029 decoder | 0,6129 | 0,5124 | 0,02407 | 0,002418 | 0,6113 |
| group_delta | beta 0,10 | 0,5645 | 0,4381 | **0,02356** | **0,000775** | 0,7225 |
| group_delta | beta 0,20 | **0,5806** | **0,4499** | 0,02357 | 0,000861 | 0,7225 |
| small | E029 decoder | 0,4194 | 0,4631 | 0,01949 | 0,003545 | 0,5981 |
| small | beta 0,10 | **0,4355** | 0,4361 | **0,01858** | **0,000825** | 0,7332 |
| small | beta 0,20 | **0,4355** | **0,4450** | **0,01858** | 0,000967 | 0,7332 |
| medium | E029 decoder | 0,3226 | 0,4101 | 0,02853 | 0,004028 | 0,6105 |
| medium | beta 0,10 | **0,2903** | 0,4066 | **0,02488** | **0,001083** | 0,7421 |
| medium | beta 0,20 | **0,2903** | **0,4144** | **0,02512** | 0,001255 | 0,7421 |

Todos os arquivos têm 512/512 células únicas e contrato válido. Os dois betas produziram o mesmo suporte de zeros; beta controla amplitude, não quantidade de ativações. O beta 0,20 foi superior ou igual em retenção de DE/direção, mas `group_delta` reteve 87,80% da direção do decoder, abaixo do gate pré-registrado de 90%. Os demais gates passaram: DE do delta 94,73%; small melhorou DE/MMD; medium reteve 90,0% do DE e melhorou direção/MMD; variograma caiu 64,4–76,7%.

**Decisão:** resultado parcial promissor, mas nenhum beta passou todos os gates comuns por causa da direção do `group_delta`. Não gerar 2.500 células. A próxima hipótese pequena, se autorizada, é testar um único beta intermediário mais alto (por exemplo 0,30), pois 0,20 melhorou a retenção de direção sobre 0,10 enquanto ainda reduziu o variograma do delta em 64,4%; isso deve ser pré-registrado como novo experimento, não acrescentado retrospectivamente ao E032.

**Exceção operacional posterior:** o responsável solicitou explicitamente gerar apenas `small`, com 1.500 células, apesar de o gate comum do trio não ter passado. A candidata usa beta `0,20`, escolhido entre os dois valores já avaliados por melhor retenção de direção, e não altera a conclusão científica do E032. Ela deve ser rotulada como candidata autorizada fora do gate; não como configuração aprovada pelo protocolo original.

**Candidata excepcional gerada:** `outputs/population_transformer/E032/final_small_beta0.2_seed42_n1500/e10_5_small_zero_0.2_1500.h5ad`. Shape `1.500 × 32.285`, 1.500 células únicas, zeros `0,731214`, faixa `0–9,091075`, erro máximo CP10k `0,002930`, `float32`, finita, não negativa e genes na ordem oficial. SHA-256 `af981f701e1be115bdc38aa425b8c88e9f02661f61dc919a1d73975a80b8e756`. O máximo permanece alto e praticamente igual ao E029 small (`9,0876`), portanto o risco de valores extremos não foi corrigido por esta intervenção.

**Leaderboard da candidata excepcional informado pelo responsável:** DE/direção/MMD/variograma `45,5/54,9/56,1/43,1`. O MMD superou E029 small (`54,6`) e o variograma recuperou 12,3 pontos, com perdas moderadas de DE/direção frente a `46,3/58,0`.

### E033 — Treino multi-transição `_ex` e grade PCA × K

**Hipótese pré-registrada:** acrescentar as transições adjacentes D003–D011 fornece supervisão temporal ao Transformer agrupado, enquanto variar a dimensão da PCA e o número de grupos separa capacidade latente de granularidade populacional.

**Desenho:** `_ex` é supervisão adicional, não substitui D001/D002. Um Nyström-RBF+PCA e K-means compartilhados usam amostras de todos os estágios permitidos. As janelas `_ex` adjacentes e o split de treino oficial formam exemplos; validação/teste oficiais usam células separadas. Não há pares celulares. Geração/evaluação mantêm o shrinkage E032 beta 0,20.

**Etapas fixadas antes da execução:** (1) controle PCA=32/K=32 com `_ex`, comparado ao E032 official-only; (2) se operacional, grade `PCA={16,32,64} × K={16,32,64}`. Em cada ponto comparar `group_delta`, Transformer `small` e `medium`; large permanece excluído. Seed 42, mesmos 512 alvos oficiais e scorer completo. Seleção por métricas locais agregadas, nunca por leaderboard E10.5.

**Execução:** os nove pontos completaram treino, geração e scorer para o trio, totalizando 27 populações de 512 células. Todas tiveram 512 perfis únicos e passaram o contrato. O encoder/decoder/K-means compartilhados usaram até 512 células por `_ex`, mais splits oficiais separados; beta E032 fixo em 0,20.

**Resumo por melhor valor local de cada modelo:**

| Modelo | Melhor DE | Melhor direção | Melhor MMD | Melhor variograma |
|---|---|---|---|---|
| group_delta | PCA64/K64: 0,3710 | PCA64/K64: 0,4109 | PCA64/K64: 0,02012 | PCA64/K16: 0,000862 |
| small | PCA64/K16: 0,3226 | PCA32/K32: 0,3511 | PCA16/K64: 0,02347 | PCA32/K64: 0,001127 |
| medium | PCA64/K64: 0,3226 | PCA64/K32: 0,3798 | PCA16/K32: 0,02169 | PCA32/K64: 0,001252 |

O ponto mais coerente foi PCA64/K64 `group_delta`, que simultaneamente liderou DE, direção e MMD entre os deltas (`0,3710/0,4109/0,02012/0,000915`). Ainda assim, ele perde amplamente em DE/direção para E032 official-only beta 0,20 (`0,5806/0,4499`), embora melhore MMD (`0,02357→0,02012`). Nenhum Transformer `_ex` superou o small official-only em DE/direção, e as melhores configurações variam por métrica, sem uma região robusta da grade.

**Decisão:** rejeitar `_ex` como melhoria direta desta estrutura. A grade indica que maior PCA/K ajuda o delta, mas não resolve a mudança de domínio dos Transformers. Não gerar E10.5 a partir de E033 e preservar E032 small beta 0,20 como melhor candidata observada. Artefatos completos em `outputs/population_transformer/E033/pca{16,32,64}_k{16,32,64}_seed42_n512/`.

### E034 — Grade PCA × K official-only

Foram executados os nove pontos `PCA={16,32,64} × K={16,32,64}`, sempre com `group_delta`, `small`, `medium`, beta 0,20, seed 42 e os mesmos splits oficiais de 512 células. As 27 populações passaram contrato e unicidade.

O melhor compromisso Transformer foi novamente PCA32/K32 `small`: DE `0,5323`, direção `0,4296`, MMD `0,01852`, variograma `0,000934`. Frente ao E032 small anterior (`0,4355/0,4450/0,01858/0,000967`), o novo treino melhora fortemente DE, praticamente empata MMD/variograma e perde pouco em direção. PCA32/K16 teve melhor direção/MMD (`0,4629/0,01315`), mas DE `0,3548` e variograma `0,001687`; não é o melhor compromisso.

Nos baselines, PCA32/K32 `group_delta` manteve o maior DE (`0,5806`); PCA64/K16 teve maior direção (`0,4862`); PCA32/K64 teve melhor MMD/variograma (`0,02042/0,000751`). Não houve evidência de que PCA64/K64 seja superior para o Transformer official-only.

**Decisão:** preservar PCA32/K32 `small` como configuração Transformer selecionada localmente. A melhora vem do novo treino official-only, não de aumentar PCA/K. Não gerar automaticamente a candidata E10.5 nesta execução; checkpoint e artefatos estão em `outputs/population_transformer/E034/pca32_k32_seed42_n512/`.

### Registro de comunicação V001 — Animação explicativa E029–E034

**Data:** 2026-09-29. **Escopo:** artefato de comunicação solicitado pelo responsável; não é um novo experimento científico e não consome o próximo ID E. Nenhum treino, scorer, checkpoint ou `.h5ad` foi alterado.

**Objetivo:** explicar a Task 1 e a evolução do pipeline E029–E034 em um filme animado, com narrativa em português, sem reutilizar os slides da apresentação. Fonte de conteúdo: `docs/apresentacao_virtual_embryo_E028_E034.html`, este registro, `docs/STATUS.md` e relatório E029. Estado do código: alterações de produção em `videos/virtual_embryo_E029_E034/`, sem commit; alterações preexistentes de arquitetura/apresentação preservadas.

**Configuração:** seed visual/sonora 42; 1280 × 720; 30 fps; duração 302,0667 s; 12 sequências, três tempos de títulos em cada uma; 101 legendas de até oito palavras; timeline GSAP única, pausada e seekable; ilustrações esquemáticas calculadas deterministicamente. HyperFrames 0.8.93, GSAP 3.15.0, Chromium 153.0.8010.12. Narração Edge TTS `pt-BR-FranciscaNeural`, rate +8%, enviando somente o roteiro público; trilha original sintetizada localmente, sem samples. Ferramentas temporárias em `/tmp/ve-animation-tools`, separadas do pipeline científico.

**Comandos:** `uv tool run --from edge-tts python videos/virtual_embryo_E029_E034/synthesize.py`; Python do ambiente declarado para `soundtrack.py` e `build.py`; `hyperframes check videos/virtual_embryo_E029_E034 --samples 15 --json`; `hyperframes snapshot ... --at 8,48,91,132,170,222,260`; `node videos/virtual_embryo_E029_E034/verify.mjs`; `hyperframes render ... --fps 30 --quality delivery --workers 3`; `hyperframes preview ... --background --no-open --port 3002`. Caminhos de browser/FFmpeg/FFprobe e bibliotecas isoladas foram passados pelas variáveis de ambiente próprias dessas ferramentas.

**Validação:** check passou com zero erros de lint, execução, layout e contraste; 30/30 verificações de texto. 37 avisos estruturais recomendam subcomposições. Oito snapshots revisados visualmente. As 12 sequências mudam entre quadros e reproduzem hashes idênticos ao voltar ao mesmo tempo. Exatamente uma timeline registrada e 13 clips de áudio. Baseline de comunicação: apresentação HTML original; a animação acrescenta movimento temporal, voz, legendas e demonstrações dos mecanismos. Essa comparação é estrutural, sem alegar melhora científica.

**Falhas operacionais corrigidas:** linter inicialmente não reconheceu timeline em script externo; timeline e clips foram embutidos no HTML gerado. Template recebeu extensão `.html.in` para não ser detectado como segundo root. Bibliotecas ausentes do Chromium e ausência do FFprobe foram resolvidas com ferramentas isoladas. Nenhuma dessas correções alterou os resultados científicos.

**Artefatos:** fonte e roteiro em `videos/virtual_embryo_E029_E034/`; vídeo, poster, contact sheet e relatórios em `outputs/animation_E029_E034/`. Áudio e vídeo pesados são ignorados pelo Git. Metadados finais do MP4 e evidências de validação constam em `outputs/animation_E029_E034/validation.json`.

**Exportação verificada:** MP4 H.264/AAC, 1280 × 720, 30 fps, 9.062 quadros, 302,067 s e 107.685.809 bytes. Áudio estéreo 48 kHz, volume médio −19,2 dB e pico −2,1 dB. Render local em 212,5 s com screenshot/software GPU. Quadros de E032 e resultados extraídos do próprio MP4 foram revisados; decodificação completa por FFmpeg concluída sem erros. Prévia local respondeu HTTP 200. SHA-256: `63ad829ebffdc4f15416a5f9a5398fd14220c67dc2290b99a6f0694448aedb13`.

**Ressalvas preservadas:** E033/E034 têm scores informados na apresentação, ainda sem candidata identificada neste registro; E031 não identifica a variante do score; E032 foi candidata excepcional de 1.500 células, com gate comum do trio não atendido. Gráfico explicita origem 40, baseline copy-last 50,0 informado e diferenças entre pseudoavaliação local e alvo oculto. Ilustrações não são UMAPs nem projeções de células reais. Comparações não isolam causalidade.

**Decisão:** entregar o filme e manter o marco científico e os checkpoints preservados. Próximo passo de comunicação: revisão do ritmo pelo público pretendido; a hipótese científica de melhorar o gerador permanece proposta, sem execução nesta tarefa.

### Registro de comunicação V002 — Anúncio da aplicação E032

**Data:** 2026-10-01. **Escopo:** novo vídeo publicitário solicitado pelo responsável, sem narração, sobre a aplicação do melhor total informado E029–E034. Não é experimento científico nem consome o próximo ID E; marco M5/M7 e filme V001 preservados.

**Mensagem:** dois estágios observados podem apoiar a geração de uma população sintética futura para explorar hipóteses de pesquisa. A evidência mostrada é E032 small beta 0,20: candidata excepcional de 1.500 perfis únicos × 32.285 genes, total informado 50,6/100, contra baseline copy-last 50,0. O anúncio mantém a ressalva de gate comum não atendido e não alega desempenho geral, eficácia clínica ou redução mensurada de custos.

**Código/configuração:** fonte nova em `videos/virtual_embryo_E032_ad/`, sem commit; seed 42; 48 s; 1920 × 1080; 30 fps; oito subcomposições e um canvas persistente de 360 partículas; tipografia animada, metamorfose e áudio original sintetizado sem fala ou samples externos. HyperFrames 0.8.105, GSAP local 3.15.0, Chromium headless shell 153.0.8010.12; ferramentas/bibliotecas temporárias em `/tmp/ve-ad-tools`. Registro de mídia em `media-ledger.json`. Nenhum `.h5ad` foi aberto e nenhum checkpoint/scorer foi executado.

**Comandos:** `uv run --no-sync python videos/virtual_embryo_E032_ad/build.py`; `uv run --no-sync python .../soundtrack.py`; `hyperframes check ... --samples 17 --json`; `hyperframes snapshot ... --at 2.5,8,14,20,26,32.5,39,45`; `animation-map.mjs ...`; `node .../verify.mjs`; `hyperframes render ... --fps 30 --quality delivery --workers 3`; `ffprobe -show_streams -show_format`; FFmpeg para ajuste final de áudio, inspeção de volume e decodificação completa; `hyperframes preview ... --background --no-open --port 3003`.

**Validação:** check sem erros ou avisos de lint/runtime/layout/motion/contraste; 48 verificações de contraste. Nove snapshots revisados, incluindo as oito subcomposições. Movimento e seek reverso do canvas passaram nos oito tempos de prova; textos conferidos por motion sidecars e gate de layout. Animation map sem dead zones; flags de colisão incluem timelines locais duplicadas/aninhadas e seletores de letras e foram revisados contra os snapshots e o check, sem colisão visível. Decodificação integral do MP4 e quadro da evidência extraído do arquivo final passaram. Prévia local HTTP 200.

**Falhas e correções:** o item `kinetic-beat-slam` não existe no registry (é uma regra da skill); seu recipe documentado foi usado. O componente `logo-brand-close` foi instalado e sua cascata tipográfica adaptada ao encerramento. Dependências do helper animation-map foram preparadas em cache temporário após falha inicial de bootstrap. Ajustado o estado inicial do wordmark e refinada a intensidade do áudio sem reencodar os quadros de vídeo.

**Baseline de comunicação:** V001 durava 302,067 s, com 12 segmentos de narração; V002 dura 48 s, com zero segmentos de voz — redução de duração de 84,1%. A comparação é estrutural, não evidência de eficácia publicitária medida com audiência.

**Artefatos/resultados:** `outputs/animation_E032_ad/virtual_embryo_E032_ad.mp4`, contact sheet, poster, check, animation map, probe e `validation.json`. MP4 H.264/AAC, 1.440 quadros; render inicial em 31,9 s, beginframe/software GPU; áudio original remuxado após refinamento. Tamanho, pico, volume médio e SHA-256 finais em `validation.json`. Fontes e comandos reproduzíveis no README da composição; mídia pesada ignorada pelo Git.

**Decisão/limitações:** critérios do pedido atendidos: novo anúncio sucinto, Full HD, sem narração, aplicação de E032, movimentos e sons, claims rastreáveis. Os cenários são conceituais e o resultado é experimental. Próximo passo recomendado: revisar a peça no canal de publicação escolhido, sem publicar nesta tarefa nem avançar o marco científico.

### EXXX — Título curto

**Data:**

**Marco:**

**Responsável/agente:**

**Hipótese:**

**Critério de decisão definido antes da execução:**

**Código:** commit, branch ou descrição do estado da árvore.

**Dados:** IDs de `DATA_POLICY.md`, splits e filtros.

**Configuração:**

```yaml
seed:
model:
training:
generation:
```

**Comandos:**

```bash
# preencher
```

**Métricas:**

| Métrica | Baseline | Experimento | Observação |
|---|---:|---:|---|
| pseudobulk |  |  |  |
| direção/DE |  |  |  |
| MMD |  |  |  |
| covariação/variograma |  |  |  |

**Artefatos:**

- checkpoint:
- métricas:
- figuras:
- predição:

**Resultado:**

**Limitações:**

**Decisão:** manter, rejeitar, repetir ou modificar.

**Próximo experimento:**


### Registro de comunicação V003 — Explicação científica do pipeline E32

**Data:** 2026-10-05. **Objetivo:** vídeo solicitado pelo responsável, em português, com dez cenas, 3–4 minutos, Full HD/30 fps; E32 como melhor candidata observada na sequência de totais informados. Não é novo experimento científico, não consome ID E e não avança M5/M7. Fonte nova em `videos/virtual-embryo-e32-explainer/`; filmes V001/V002 preservados. Base Git `b916e67ee1e4c156c448aeafd59f6d7a5115e3ee`, alterações de comunicação sem commit, seed 42.

**Auditoria:** leu código de Nyström/PCA, temporal, E028/E029/E031/E033, configs, checkpoints e históricos. E32 confirmado pelo ramo `--zero-change-scales`: small, PCA32/K32, beta 0,20, checkpoint E29 época 246, loss de validação 0,00613003084436059. Configs efetivas, sem inferência por defaults. Foram extraídos somente dados existentes e subconjuntos, sem modificar `.h5ad` ou treinar modelos.

**Verificação numérica:** recomputou a geração local de 512 latentes e o decoder: referência selecionada 88,172272% zeros; decoder sem resíduo 43,985040%; com resíduo 59,805698%. Após renormalização, diferença máxima para a saída salva = 0. E32 small beta 0,10 e 0,20 têm 73,323053% zeros, alvo reservado E9.5 87,829221%; mesmos 32.285 genes e contagem de entradas exatamente zero. Candidata E10.5: 1.500 células únicas, 73,121398% zeros. Beta controla intensidade; a máscara de suporte é apresentada separadamente.

**Resultados/baselines:** no controle de geometria E29 reproduzido dentro de E32, DE/direção/MMD/variograma locais 0,4194/0,4631/0,01949/0,003545; E32 small beta0,20 0,4355/0,4450/0,01858/0,000967. Baseline group_delta também exibido. Curvas reais E29 small/medium/large, métricas locais E9.5 e totais informados do site E10.5 separados. Total E32 informado calculado = 50,55, exibido 50,6; copy-last informado 50,0. Baseline de comunicação V001: 302,067s/720p; V003: 236s/1080p, respeitando a duração pedida.

**Pendências/resultados negativos:** somente dois pontos E34 têm artefatos locais nesta árvore; sete posições do heatmap permanecem vazias, embora a documentação registre nove execuções. E33 tem nove pontos confirmados. Scores do site são informados pela documentação, sem exportação original; variante E031 não identificada. E32 permanece candidata fora do gate conjunto, com contagem diferente das demais. E33/E34 aparecem somente na parte final; o retreino E34 melhorou algumas métricas locais, e nenhuma causa definitiva para a queda dos scores informados foi atribuída. Revisão automática rejeitou Edge TTS por transmissão do roteiro a destino externo sem autorização explícita; quando o responsável deixou a decisão ao agente, escolheu-se manter texto local e entregar legendas/roteiro, como autorizado no pedido. Nenhum texto foi enviado.

**Comandos:** `uv run --no-sync python .../audit.py`; `.../reconstruction.py`; `.../story.py`; `.../export_tables.py`; `.../build.py`; `hyperframes check ... --samples 25 --json`; `node .../verify.mjs`; `hyperframes snapshot ...`; `hyperframes render ... --fps 30 --quality delivery --workers 3`; FFmpeg para decodificação integral, quadros Full HD e 236 amostras de 1s em oito contact sheets; `.../finalize.py`; `hyperframes preview ... --background --no-open --port 3004`, resposta HTTP 200. Ferramentas isoladas em `/tmp/ve-explainer-tools`, parâmetros de browser/FFmpeg/bibliotecas no README.

**Validação/artefatos:** MP4 H.264, 1920×1080, 30 fps, 7.080 quadros, 236s, 79 legendas, sem áudio. Check: zero erros e zero avisos; dez cenas passaram movimento/seek reverso; textos dos canvas amostrados a cada 0,5s sem exceder limites; decodificação dos 7.080 quadros sem erros. Render final: beginframe/software GPU, 124,2s. Arquivo 29338243 bytes; SHA-256 `8f75f3dc70e964fc210b17099bff13a1ec6c304ca8ff16ef01354169045c3fd2`. MP4/ZIP e relatórios em `outputs/animation_E32_explainer/`; roteiro, SRT, CSV, evidência, hashes e mapa de fontes no projeto. Fontes científicas e experimentos anteriores preservados.

**Decisão:** critérios da entrega atendidos por animação com legendas e roteiro sincronizado. Próximo passo: revisão editorial com público pretendido; recuperar os sete artefatos locais E34 antes de completar o heatmap.

### Registro de comunicação V004 — Slides convencionais sobre E32

**Data:** 2026-10-06. **Objetivo:** apresentação oral solicitada, em português brasileiro, E32 como melhor total informado da sequência E29–E34. Comunicação, sem novo ID experimental E e sem avanço do marco M5/M7. Estado: arquivos novos em `presentations/virtual_embryo_E32/`; alterações preexistentes preservadas.

**Auditoria/configuração:** leitura de SPEC, ARCHITECTURE, PLAN, DATA_POLICY, STATUS, EXPERIMENTS; scripts nonlinear_pca, temporal, E028/E029/E031/E033; configurações, métricas e históricos existentes. Configuração final E32 confirmada: small/PCA32/K32/beta 0,20/seed42, 1.500 células, checkpoint E29 época 246, loss de validação 0,00613003084436059. Nenhum treino, ajuste de encoder/decoder, nova inferência ou scorer executado. Sem uso do Ollama.

**Dados e resultados:** contagem exata dos arquivos derivados locais de 512 células e 32.285 genes: referência E8.5 87,678089% zeros, alvo E9.5 87,829221%, controle E29 small com resíduo 59,805698%, E32 small beta0,10 e beta0,20 73,323053%. Baseline group_delta e controle decoder E29 comparados pelos JSONs veckit da mesma execução E32. Site E32 informado: total ponderado 50,55, arredondado 50,6; copy-last informado 50,0. Site e avaliação local permanecem separados.

**Comandos:** `uv run --no-sync python presentations/virtual_embryo_E32/build.py`; `LD_LIBRARY_PATH=/tmp/ve-explainer-tools/libs/root/usr/lib/x86_64-linux-gnu node presentations/virtual_embryo_E32/render.mjs`; Python/Pillow para contact sheets; biblioteca padrão para checagem de páginas, MediaBox, hashes e ZIP. As primeiras execuções encontraram bloqueio de lock uv e de inicialização Chromium no sandbox; repetidas com aprovação. Layout inicial excedeu altura nos slides 6/8/9/12/13; corrigido e renderizado novamente.

**Artefatos/validação:** HTML autossuficiente editável, PDF 15 páginas 960×540 pt (16:9), roteiro por slide, oito CSVs/JSON de configuração, mapa de fontes, gráficos SVG e capturas. 15 slides renderizados e inspecionados em tela e modo de impressão; fontes dos gráficos ampliadas; navegação testada; zero violações de limites no layout final. PDF verificado estruturalmente com uma página por slide. Pacote ZIP em `presentations/virtual_embryo_E32.zip`.

**Limitações:** sete pontos E34 sem artefatos, apesar do registro histórico de nove execuções; scores do site informados, sem exportação original; variante E31 desconhecida. Decoder cru/referência selecionada citados pela auditoria V003 registrada, sem regeneração. E32 é candidata excepcional fora do gate conjunto; 1.500 células contra 2.500 nas candidatas anteriores. Não atribuir causa definitiva à queda de scores E33/E34 nem confundir E9.5 reservado com validação temporal futura.

**Decisão:** critérios de entrega da apresentação atendidos. Próximo passo: ensaiar com o roteiro e recuperar artefatos faltantes antes de completar a grade. Nenhum resultado científico ou checkpoint foi alterado.

### E035 — Repetição controlada de E034 usando a base E032

**Data:** 2026-10-06. **Marco:** M5/M7. **Autorização:** responsável solicitou refazer E034 mantendo a base E032 e variando somente K e dimensão PCA. Novo ID preserva histórico e artefatos E034. **Estado do código:** base `b916e67ee1e4c156c448aeafd59f6d7a5115e3ee` com alterações locais preexistentes preservadas; novo orquestrador e seleção opcional de modelos no script E029, sem mudar seus defaults.

**Hipótese/protocolo pré-registrado:** testar PCA={16,32,64} × K={16,32,64} com a implementação original E029 de treino e o ramo `--zero-change-scales 0.2` original E032 de geração. Transformer small (model_dim64/heads4/layers2), seed42, 4 threads, device auto; treino por estágio 1.024, validação 256, pool E8.5 2.048, alvo E9.5 512; 512 genes de maior variância, 256 landmarks, gamma0,002/ridge0,01; 250 épocas/patience25/dropout0,05/lr0,001/AdamW weight_decay0,0001. Mesmos dados D001/D002 e seleção/normalização de genes. Candidatas E10.5: somente small, 1.500 células, pool5.000 E9.5, seed de pool1042, beta0,20 e log1p(CP10k). Sem fontes novas ou E10.5 real. Alterações de dimensionalidade de projeções/saídas são consequências necessárias de PCA/K, não alteração independente da rede.

**Gate:** ponto PCA32/K32 deve reproduzir exatamente pesos do checkpoint E029, matriz local E032 e candidata final E032 antes de continuar. Registrar diferenças e interromper se falhar. Comparadores locais: E032 small e delta direto por grupo sob as mesmas células/referência. Relatar DE/direção/MMD/variograma separadamente; não escolher vencedor automaticamente nem extrapolar score oculto. Todas as saídas devem passar contrato, finitude/não negatividade, ordem de 32.285 genes, normalização CP10k e unicidade. Falhas devem ser registradas.

**Comando:** `uv run --no-sync python -m src.scripts.run_e035_e032_grid`. Comandos filhos, logs, hashes de dados/código, configurações completas, checkpoint/curvas, controles de reprodução, métricas locais e candidatas: `outputs/population_transformer/E035/`. Execução em andamento; resultados/conclusão serão registrados após o gate e a grade.

**Falha do gate inicial e revisão antes dos oito pontos:** pesos, época246 e loss0,00613003084436059 reproduzidos exatamente. Matriz local histórica diferiu no máximo0,0014731884; candidata histórica final difere no máximo5,0779476, com 8/1.500 linhas acima0,01 (MAE global0,00069242). Repetição independente da geração final atual reproduziu a nova matriz exatamente (diferença0). Não atribuir causa definitiva: mudanças de ambiente/cálculo e sensibilidade da seleção de vizinho/âncoras são hipóteses, não causas comprovadas. Controle local reavaliado: DE0,4355/direção0,4451/MMD0,01858/variograma0,000956; antigo registro0,4355/0,4450/0,01858/0,000967. A execução idêntica em configuração é repetível agora, mas o gate histórico bit a bit não foi atendido. Revisão do gate para continuar, registrada antes dos demais pontos: exigir pesos exatos, repetição final atual exata e diferença local máxima<=0,002; manter discrepância histórica explícita e baseline histórico separado. Não alegar reprodução exata da candidata submetida ou atribuir-lhe o score50,55. Scorer seed0 explicitamente fixada (default local histórico); seed42 permanece treino/geração/proxies. Versões/dispositivo serão registrados em environment.json. Comando de continuação: `uv run --no-sync python -m src.scripts.run_e035_e032_grid --resume`.

**Resultado final E035:** nove pontos concluídos, preservando todo o histórico. Métricas small no mesmo alvo/referência local E8.5→E9.5, scorer seed0:

| PCA | K | DE ↑ | direção ↑ | MMD ↓ | variograma ↓ |
|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 0,2903 | 0,3610 | 0,01940 | 0,001273 |
| 16 | 32 | 0,3065 | 0,3623 | 0,02383 | 0,000976 |
| 16 | 64 | 0,3065 | 0,3910 | 0,02046 | 0,000980 |
| 32 | 16 | 0,3387 | 0,4010 | 0,02034 | 0,001401 |
| 32 | 32 | 0,4355 | 0,4451 | 0,01858 | 0,000956 |
| 32 | 64 | 0,4355 | 0,4218 | 0,01819 | 0,000966 |
| 64 | 16 | 0,2419 | 0,3793 | 0,02054 | 0,001518 |
| 64 | 32 | 0,3871 | 0,4347 | 0,01849 | 0,001411 |
| 64 | 64 | 0,2903 | 0,4068 | 0,02226 | 0,001100 |

**Baselines/conclusão:** PCA32/K32 reproduz exatamente os pesos da base E029/E032 e praticamente seus quatro componentes locais; checkpoint época246/loss0,00613003084436059. É o melhor em direção/variograma e empata o maior DE com PCA32/K64. Nenhuma das oito variantes domina o controle nas quatro métricas; seis perdem nas quatro. PCA32/K64 melhora MMD (~2,10%) mas perde direção (~5,23%) e variograma (~1,05%); PCA64/K32 melhora MMD (~0,48%) mas perde os demais. O delta direto por grupo foi avaliado sob o mesmo alvo e referência em todos os nove pontos (JSONs locais/summary.json). Não selecionar automaticamente variante nem atribuir score oculto; preservar PCA32/K32 como referência. Resultado negativo para hipótese de melhoria conjunta por PCA/K. Uma única seed não demonstra estabilidade.

**Validação:** `uv run --no-sync python -m src.scripts.report_e035_grid`: nove candidatas E10.5 e 18 populações locais válidas; parâmetros fixos iguais em todos os pontos, alvo/referência idênticos, dados originais com hashes inalterados. Cada candidata tem 1.500×32.285, float32, genes na ordem oficial, finitude/não negatividade, 1.500 perfis únicos e erro CP10k<=0,01. Critérios da grade controlada/contrato/comparação atendidos. Gate histórico bit a bit **não** atendido; gate revisado de pesos exatos + repetição atual exata + tolerância local atendido, conforme registro anterior. Nenhum novo score E10.5 disponível, nenhuma submissão feita. Normalização estrutural e contagem copiam a base autorizada E032; não foi afirmada revalidação das regras online da competição.

**Testes/comandos complementares:** `uv run --no-sync python -m compileall -q src/scripts/run_e035_e032_grid.py src/scripts/report_e035_grid.py src/scripts/run_e029_grouped_official.py`; `uv run --no-sync python -m pytest -q tests/test_nonlinear_pca.py tests/test_m0_contract.py`: 7 passed, 1 aviso PyTorch sobre nested tensor. `git diff --check` passou. Avisos sklearn sobre n_jobs sem efeito foram registrados nos logs, sem falha. Todos os comandos filhos em commands.jsonl. Ambiente atual: Python3.11.16/NumPy1.26.4/PyTorch2.14.0+cu130/sklearn1.9.0/SciPy1.17.1, GPU RTX4050 Laptop, device auto; environment.json registra versões e hash atual do driver. Sem Ollama.

**Arquivos/artefatos:** novo `src/scripts/run_e035_e032_grid.py`, novo `src/scripts/report_e035_grid.py`, opção `--models` no treino E029 preservando comportamento padrão, EXPERIMENTS/STATUS atualizados. `outputs/population_transformer/E035/README.md`, comparison.csv, summary.json, validation.json, protocol.json, environment.json, reproduction.json/repeatability.json, configs/curvas/checkpoints, logs e nove candidatas em `pca{D}_k{K}_seed42/final/e10_5_small_zero_0.2_1500.h5ad`. Artefatos pesados permanecem ignorados. **Próximo passo recomendado:** avaliar, se solicitado, candidatas de mesma contagem no leaderboard; manter separada a candidata histórica E032 de score50,55, pois seu arquivo não foi reproduzido bit a bit.

**Atualização leaderboard E035 informada pelo responsável em 2026-10-06:** PCA32/K32: total50,62, DE45,6/direção55,0/MMD56,2/variograma43,1. PCA64/K64: total49,68, DE44,5/direção53,5/MMD55,8/variograma42,4. Origem: mensagem do responsável, sem exportação original do site; associação às candidatas pela configuração informada, sem confirmação de hash de upload. Dados estruturados em `outputs/population_transformer/E035/leaderboard_reported.json`. Aplicando os pesos aos componentes arredondados exibidos, totais50,63/49,72; preservar totais informados50,62/49,68 e não substituir por recomputação com precisão reduzida. Diferenças compatíveis com arredondamento dos componentes, sem confirmação das casas ocultas.

**Interpretação/decisão:** PCA32/K32 venceu PCA64/K64 nos quatro componentes do leaderboard; ganho total informado0,94 ponto. A candidata32/K32 teve desempenho próximo do E032 histórico50,55 (+0,07 ponto informado), apoiando reprodução prática de desempenho nessa candidata, sem afirmar identidade bit a bit, significância ou estabilidade entre seeds. Melhora conjunta da grade PCA/K não demonstrada. Preservar a base small/PCA32/K32/beta0,20. Proposta de próximo experimento: congelar esse checkpoint e variar somente beta, mantendo procedimento E032, seed42, mesmas populações e 1.500 células; avaliar compromisso DE/direção/MMD/variograma localmente antes de novas candidatas. Beta altera amplitude das ativações em zeros suportados, não a quantidade de zeros para betas positivos. Ideia ainda não executada nem registrada como experimento concluído. Nenhum dado real E10.5 acessado pelo agente; apenas scores informados pelo responsável.

### E036 — Candidatas beta0,10 e beta0,30 com base E035 PCA32/K32 congelada

**Data:** 2026-10-06. **Marco:** M5/M7. **Autorização:** responsável solicitou duas amostras de 1.500 células, beta0,10 e beta0,30. **Hipótese:** alterar somente intensidade das ativações em zeros suportados pode modificar o compromisso de expressão/distribuição/covariação. Geração solicitada sem novo treino; não alegar melhora antes de avaliação. Base Git `b916e67ee1e4c156c448aeafd59f6d7a5115e3ee` com alterações locais anteriores preservadas.

**Configuração:** reproduzir config final E035 PCA32/K32: Transformer small, checkpoint `outputs/population_transformer/E035/pca32_k32_seed42/train/small_checkpoint.pt`, seed42/threads4/device auto, somente D001/D002, treino1024/val256/pool2048/test512 usados para reconstruir representação; 512 genes/landmarks256/Nyström gamma0,002/ridge0,01/PCA32/K32; pool final E9.5 5.000 com seed1042, 1.500 células por candidata, mesmo gerador E032 e normalização log1p(CP10k). Betas0,10/0,30; beta0,20 regenerado como controle técnico na mesma chamada para comparar com candidata E035 de total informado50,62. Sem acesso ao alvo real E10.5, nova fonte ou retreino.

**Critérios pré-declarados:** candidatas1500×32285 float32 finitas/não negativas na ordem oficial, 1.500 células únicas, erro CP10k<=0,01; mesma config exceto beta/output_dir; controle beta0,20 idêntico à matriz E035 atual; mesmo suporte de zeros para betas positivos. Salvar hashes/config/comando, métricas estruturais e comparação com controle. Sem scorer de E10.5 nem escolha automática de beta. Saídas e auditoria em `outputs/population_transformer/E036/`.

**Comando de geração:** `uv run --no-sync python -m src.scripts.run_e031_selective_activation --output-dir outputs/population_transformer/E036/final_pca32_k32_seed42_n1500 --small-checkpoint outputs/population_transformer/E035/pca32_k32_seed42/train/small_checkpoint.pt --models small --zero-change-scales 0.1 0.2 0.3 --final-e10 --n-cells 1500 --final-source-pool-cells 5000 --latent-dim 32 --groups 32 --seed 42 --threads 4 --device auto`. Execução em andamento.

**Resultado E036:** duas candidatas solicitadas geradas; ambas 1.500 células únicas×32.285 genes, float32 finitas/não negativas na ordem oficial. Beta0,10: zeros0,7312580249, máximo9,0913066864, erro CP10k0,0048828125; beta0,30: mesmos zeros, máximo9,0908708572, erro CP10k0,0029296875. Suporte de zeros e grupos exatamente iguais ao controle; MAE de expressão frente a beta0,20 é0,0006473204/0,0006466876. Controle beta0,20 reproduziu exatamente a matriz E035 atual. Configs iguais exceto lista de betas/output_dir. Checkpoint congelado época246/loss0,00613003084436059, SHA256 `53cf78540eae0f8b75a8b3a5f04faaf9ca8be2e8e183fb0a3fbc6223c8b8bf46`.

**Artefatos/validação:** `outputs/population_transformer/E036/final_pca32_k32_seed42_n1500/e10_5_small_zero_0.1_1500.h5ad`, SHA256 `481f0daee8055073d74bad0098d94f6a275924cbd1b1a0f82a16500eed25aa8d`; `e10_5_small_zero_0.3_1500.h5ad`, SHA256 `7d22baa24235ad6a324b9e1954a42247c012606a95cf9afc86b30fb1617677e3`. Config e métricas salvas pelo gerador original; auditoria independente reproduzível em `outputs/population_transformer/E036/validate.py`, relatório `validation.json`. Comando: `uv run --no-sync python -c 'import runpy; runpy.run_path("outputs/population_transformer/E036/validate.py")'`. Checagens de contrato, finitude, não negatividade, dtype, genes, unicidade, CP10k, configuração e comparação numérica passaram. `git diff --check` passou; h5ad pesados ignorados pelo Git. Aviso PyTorch de nested tensor sem erro registrado na execução. Não houve mudança no código científico nem uso do Ollama; somente artefatos E036 e registros EXPERIMENTS/STATUS.

**Conclusão/decisão:** critérios de geração atendidos, sem falhas numéricas. Alteração controlada de amplitude produz candidatas estruturalmente válidas; nenhuma evidência de melhora de score ainda. Próximo passo: comparar scores informados das duas candidatas com beta0,20 E035=50,62. Nenhuma submissão automática, nenhum scorer contra alvo E10.5 oculto nem acesso a dados reais desse estágio.

**Leaderboard E036 informado pelo responsável:** beta0,10 total51,00, DE45,5/direção54,7/MMD56,2/variograma45,5; beta0,30 total50,33, DE45,7/direção55,3/MMD56,1/variograma41,2. Origem: mensagem nesta conversa, sem exportação original; dados em `outputs/population_transformer/E036/leaderboard_reported.json`. Totais recomputados dos componentes exibidos:51,010 e50,320; preservar totais informados51,00/50,33, considerando precisão reduzida dos componentes.

**Comparação/decisão atualizada:** contra beta0,20 E035 (50,62;45,6/55,0/56,2/43,1), beta0,10 melhora total informado+0,38 e variograma+2,4, com DE−0,1/direção−0,3/MMD igual. Beta0,30 perde total−0,29 e variograma−1,9, apesar de DE+0,1/direção+0,3; MMD−0,1. Beta0,10 é a melhor candidata pelo total informado até agora, superior ao copy-last informado50,0 em1,0 ponto. A ordenação dos três betas sustenta o compromisso amplitude de ativação versus covariação nessas candidatas; não demonstra significância, generalização ou estabilidade entre seeds. Recomenda-se preservar beta0,10 e, como próxima hipótese ainda não executada, testar redução adicional de beta com checkpoint/seed/contagem fixos. E036 concluído com comparação de desempenho informada; sem acesso ao alvo real E10.5.

### E037 — Entrada de conjuntos celulares por grupo com saída em resumos

**Data:** 2026-10-06. **Marco:** M5/M7. **Autorização:** responsável solicitou implementar a entrada com células dentro dos grupos, retornar valores locais e avaliar small/medium/large. Sugeriu64–128 células por grupo e delegou a escolha; adotado limite128 antes de qualquer treino. **Hipótese:** atenção sobre células individuais captura estrutura interna perdida por centro/dispersão, melhorando a população prevista sem alterar o gerador. Estado base Git `b916e67ee1e4c156c448aeafd59f6d7a5115e3ee`, alterações locais preexistentes preservadas.

**Protocolo pré-registrado:** somente D001/D002; mesma representação Nyström-RBF/PCA32/K32, seleção512 genes/landmarks256/gamma0,002/ridge0,01, splits E029/E035 (treino1024/val256 por estágio; pool teste E8.5 2048/alvo E9.5 512). Até128 células PCA32 por grupo, sem reposição, todas quando grupo menor; slots ausentes mascarados e grupos vazios tratados explicitamente. Amostras fixas por execução/época; seeds42/43/44 para conjuntos E8.5 treino/val/teste. Proporções completas e indicador de ausência mantidos como entrada para não perder abundância; centroides completos mantidos somente no caminho residual da saída, não como vetor de features aprendido. Dispersões não são entrada do novo modelo.

**Arquitetura:** projeção celular → uma camada de Transformer dentro de cada grupo (sem posições celulares) → pooling aprendido por atenção com uma query → Transformer entre grupos com IDs compartilhados → mesmas saídas proporção/centro/dispersão. Small64/4heads/2camadas entre grupos, medium128/4/4, large256/8/6. Cada capacidade adiciona o mesmo tipo de encoder celular; parâmetros totais serão reportados (não são iguais aos dos baselines de resumos). Mesmo treinamento original: seed42, dropout0,05, lr0,001, AdamW weight_decay0,0001, até250 épocas/patience25, mesmas losses/máscaras e seleção por validação, sem augmentação ou pares celulares. Deviceauto/threads4; generator E032 com beta0,10 fixo, mesma amostragem e log1p(CP10k), 512 células locais.

**Comparadores e critérios:** retreinar baseline de resumos small/medium/large no mesmo protocolo; exigir que pesos small reproduzam exatamente E035; comparar com delta por grupo e copy-last E8.5 sob o mesmo alvo/referência. Relatar DE/direção/MMD/variograma individualmente (scorer seed0; proxies seed42), sem seleção só por loss. Comparação primária de ganho conjunto: DE/direção>=baseline summary_small e MMD/variograma<=baseline summary_small, com ao menos uma melhora; comparações por capacidade também reportadas. Não retunar após resultado. Validar invariância a permutação celular/padding, tratamento de grupos vazios e gradientes; saída512×32285 float32 finita/não negativa, 512 perfis únicos, genes oficiais e erro CP10k<=0,01. Registrar falhas e resultados negativos. Uma única seed e transição conhecida não demonstram extrapolação E10.5. Sem geração/submissão E10.5 nesta tarefa.

**Arquivos/comandos:** novos `src/approaches/population_transformer/group_cell_sets.py`, `src/scripts/run_e037_group_cell_sets.py` e `tests/test_group_cell_sets.py`. `uv run --no-sync python -m pytest -q tests/test_group_cell_sets.py tests/test_nonlinear_pca.py tests/test_m0_contract.py`; `uv run --no-sync python -m src.scripts.run_e037_group_cell_sets --seed 42 --cells-per-group 128`. Artefatos em `outputs/population_transformer/E037/seed42_pca32_k32_s128_n512/`: configuração, proveniência/hashes/ambiente, representação, índices amostrados/máscaras, curvas/checkpoints, referência/alvo, populações locais, scorer/proxies e comparação. Sem nova fonte, dados medidos E10.5 ou Ollama.

**Auditoria inicial E037:** 10 testes passaram (1 aviso PyTorch). Com limite128, todos os1.024 inputs de treino e256 de validação foram usados, sem truncamento; teste inclui2.029/2.048 células (dois grupos acima128, maior143). Grupos vazios: treino1/val3/teste0. Baseline summary_small reproduziu exatamente os pesos E035. Treinos concluídos: cell-set small época151/loss0,0172214434/125.697 parâmetros; medium248/0,0144110452/745.665; large83/0,0283413362/3.987.265.

**Falha de avaliação e correção:** primeira chamada ao scorer falhou porque o novo runner salvou referência/alvo sem os rótulos diagnósticos `obs.celltype`; o probe do scorer interpretou todos como NA e exigiu pelo menos duas classes. Corrigida a exportação desses metadados, preservando matrizes e modelos; rótulos continuam exclusivamente para avaliação, não entrada/treino do modelo nem exigência das predições. Adicionada continuação auditada `--resume` que verifica configuração e recarrega checkpoints concluídos sem retreino. Comando de recuperação: `uv run --no-sync python -m src.scripts.run_e037_group_cell_sets --seed 42 --cells-per-group 128 --resume`. Falha e revisão do código ficam registradas; nenhum hiperparâmetro foi alterado após resultados de treino.

**Resultados finais E037 — métricas locais no mesmo alvo/referência e beta0,10:**

| Entrada/modelo | Parâmetros | DE ↑ | direção ↑ | MMD ↓ | variograma ↓ |
|---|---:|---:|---:|---:|---:|
| resumos small (referência) | 77.505 | 0,4355 | 0,4362 | 0,01858 | 0,000819 |
| células small | 125.697 | 0,3710 | 0,3987 | 0,02209 | 0,000967 |
| resumos medium | 550.977 | 0,3065 | 0,4142 | 0,02472 | 0,001034 |
| células medium | 745.665 | 0,2742 | 0,3508 | 0,03162 | 0,001336 |
| resumos large | 3.204.673 | 0,1935 | 0,2636 | 0,02875 | 0,001523 |
| células large | 3.987.265 | 0,1935 | 0,2902 | 0,05475 | 0,002723 |
| delta direto por grupo | — | 0,5645 | 0,4381 | 0,02356 | 0,000777 |
| copy-last E8.5 | — | 0,0000 | 0,0000 | 0,03892 | 0,001341 |

**Conclusão/decisão:** gate primário de melhoria conjunta não atendido por nenhum novo modelo. Small/medium celulares perderam as quatro métricas frente aos resumos da mesma capacidade. Large empatou DE/melhorou direção, mas MMD aumentou90,4% e variograma78,8% frente ao summary_large. Aumentar capacidade piorou DE/MMD/variograma no novo trio; direção também piorou. O novo small é o melhor neural celular, mas frente à referência summary_small perdeu14,8% do DE e8,6% da direção, com MMD+18,9%/variograma+18,1%. O delta direto ainda vence DE/direção/variograma; summary_small tem melhor MMD. Preservar E036 como candidata atual; não gerar E10.5 da abordagem celular nesta tarefa. Resultado negativo desta implementação/protocolo não prova que todas as representações celulares são inferiores. Uma transição/seed, pooling aprendido sem pré-treino e saída ainda resumida limitam a conclusão. Próxima hipótese recomendada, não executada: representação híbrida que mantém os resumos úteis e aprende informação celular complementar.

**Validação/artefatos:** oito populações locais512×32285 passaram genes/ordem, dtypefloat32, finitude/não negatividade, normalização CP10k (erro<=0,01) e512 perfis únicos. Dados originais com hashes inalterados; baseline small pesos exatos E035. Dez testes passaram; syntax/`git diff --check` passaram. Scorer recuperado após corrigir metadados diagnósticos sem retreino; avisos PyTorch/sklearn não impediram avaliação. `config.json` e `resume_config.json`, `provenance.json`, `sampling.json`, representaçãojoblib, máscaras/índices npz, históricos/checkpoints das seis redes, oito populações/reference/target, JSONs veckit/proxies, comparison.csv, validation.json, decision.json e README.md estão na pasta E037. Tempo validation.json408,8s refere-se à execução retomada de avaliação e exclui treinos da primeira execução. Sem Ollama, fonte externa ou acesso a E10.5 medido. Scripts/modelo/testes novos e EXPERIMENTS/STATUS são as alterações da tarefa; mudanças preexistentes preservadas.

**Verificação adicional:** auditoria com biblioteca padrão confirmou oito comparações/contratos completos, unicidade/CP10k reportados, hashes originais e calculou deltas por capacidade em decision.json. Não há ganho conjunto ocultado, nova seleção visual, retuning após os resultados ou submissão automática.

### E038 — Saída de conjuntos celulares por deltas latentes

**Data:** 2026-10-06. **Marco:** M5/M7. **Autorização:** responsável aprovou implementar a proposta de saída celular por deltas após E037; manter trio small/medium/large e avaliação local do trabalho em andamento. **Hipótese:** permitir deformações não lineares dentro do grupo, em vez de saída apenas centro/dispersão, melhora a população prevista. Não existem pares celulares reais entre estágios. Base Git `b916e67ee1e4c156c448aeafd59f6d7a5115e3ee`, alterações anteriores preservadas.

**Protocolo pré-registrado:** representação Nyström/PCA32/K32 congelada do E037; mesmos dados D001/D002, seleção512 genes, landmarks256/gamma0,002/ridge0,01 e splits (treino1024/val256; pool fonte2048/alvo512), seed42/threads4/deviceauto. Contexto até128 células por grupo, sem repetição, com máscaras; mesmas seeds fonte42/43/44 do E037. Alvos: conjuntos E9.5 com até128 células por grupo e seeds142/143/144, não alinhados às células de entrada. Na inferência, queries incluem todas as2.048 células fonte (sem perder as19 fora do contexto cap128); cada query recebe delta condicionado ao próprio vetor PCA e ao contexto do conjunto/grupos. Proporções completas de entrada mantidas e saída de proporções separada.

**Arquitetura/saída:** encoder celular/pooling/atenção entre grupos do E037; substitui heads centro/dispersão por MLP(2×model_dim→model_dim→PCA32) de delta por célula, com última camada iniciada em zero (latentes começam na identidade). Small64/4heads/2camadas, medium128/4/4, large256/8/6. A saída é o conjunto `z_futuro=z_fonte+delta`, não um resumo intermediário; nenhum centroid/std previsto é usado para reconstruir esse conjunto. Proporções amostram512 âncoras sem reposição da população fonte completa. Decoder/nearest-anchor/shrinkage/normalização permanecem E032 beta0,10; troca somente a previsão latente antes do decoder. Grupos ausentes na fonte não são sintetizados sem âncoras; registrar massa-alvo sem suporte.

**Loss/treino:** média e std populacional (unbiased=False) + Wasserstein quadrática por64 projeções unitárias (seed42) e64 quantis interpolados em grade de pontos médios + MSE das proporções (pesos1). Grupos ocupados dos dois lados recebem pesos iguais; grupos sem células de um lado não recebem loss celular, sem ignorar suas proporções. Penalidade0,01×média(delta²) sobre células válidas; sem bound adicional. Perda aceita tamanhos diferentes e é invariante à ordem de células, sem pareamento. Mesmos250 epochs/patience25/dropout0,05/lr0,001/AdamW weight_decay0,0001; seleção por validação desta loss, que não é numericamente comparável à loss antiga de resumos. Conjuntos fixos, sem retuning após resultados.

**Comparadores/aceitação:** usar métricas/populações summary_small/medium/large, cells_small/medium/large (E037), delta por grupo e copy-last sob mesma referência/alvo/beta0,10; verificar matrizes referência/alvo iguais E037. Gate primário: DE/direção>=summary_small e MMD/variograma<=summary_small, com ao menos uma melhora. Testar identidade inicial, equivariância a queries e invariância a ordem/padding do contexto; loss de conjuntos desiguais/invariância/gradientes para singletons e ausências. Saídas locais512×32285 float32 finitas/não negativas, genes oficiais,512 perfis únicos e CP10k<=0,01; originais inalterados. Registrar negativos. Não gerar E10.5 nem promover automaticamente; uma seed/transição conhecida não prova extrapolação.

**Arquivos/comandos:** novos `src/approaches/population_transformer/group_cell_deltas.py`, `src/scripts/run_e038_group_cell_deltas.py`, `tests/test_group_cell_deltas.py`. `uv run --no-sync python -m pytest -q tests/test_group_cell_deltas.py tests/test_group_cell_sets.py tests/test_nonlinear_pca.py tests/test_m0_contract.py`; `uv run --no-sync python -m src.scripts.run_e038_group_cell_deltas --seed 42`. Config/provenance, projeções, conjuntos/máscaras, sampling diagnostics, curvas/checkpoints, latentes individuais completos, h5ad/scorer/proxies/comparison/validation em `outputs/population_transformer/E038/seed42_pca32_k32_s128_n512/`. Sem fontes externas, dados medidos E10.5 ou Ollama.

**Resultados finais E038 — mesmo alvo/referência E037, beta0,10:**

| Modelo | DE ↑ | direção ↑ | MMD ↓ | variograma ↓ |
|---|---:|---:|---:|---:|
| summary_small atual | 0,4355 | 0,4362 | 0,01858 | 0,000819 |
| E037 células→resumos small | 0,3710 | 0,3987 | 0,02209 | 0,000967 |
| delta por grupo | 0,5645 | 0,4381 | 0,02356 | 0,000777 |
| E038 deltas celulares small | 0,5806 | 0,4263 | 0,02444 | 0,000775 |
| E038 deltas celulares medium | 0,5323 | 0,4356 | 0,02457 | 0,000747 |
| E038 deltas celulares large | 0,5484 | 0,4385 | 0,02389 | 0,000727 |

**Checkpoints/custo:** small131.873 parâmetros/época32/lossval0,0016262708; medium774.433/87/0,0015779341; large4.110.369/49/0,0015071470. Execução172,7s, pico CPU RSS4.223,95MiB e CUDA alocada173,54MiB. Loss nova não comparável numericamente à antiga. Todos1.024 inputs/alvos de treino e256 de validação usados; inferência completa nas2.048 queries, com contexto2.029 células. Loss celular de treino usa30 grupos comuns; fonte/target têm um grupo vazio cada, massa target sem fonte3,41796875%, proporções continuam supervisionadas. Sampling registra também as limitações de validação/teste.

**Diagnóstico de saída:** previsão individual contém deltas variáveis, mas eles são quase uniformes dentro de cada grupo. Fração da energia quadrática dos deltas associada à variação intragrupo: small0,020571%/medium0,030291%/large0,008063%. Portanto, não afirmar que o treino aprendeu deformações ricas ou subestados novos: o resultado é predominantemente uma translação por grupo aprendida, apesar da saída arquitetural ser celular. Diagnóstico reproduzível a partir de future/source/labels nos NPZ e `delta_diagnostics.json`; hashes h5ad registrados ali.

**Conclusão/decisão:** melhoria parcial; nenhum modelo passa o gate conjunto frente a summary_small, por MMD. Large ganha DE(+25,9%), direção(+0,53%) e variograma(erro−11,2%), mas MMD piora28,6%. Small tem maior DE, large domina medium nas quatro métricas. Medium e large superam os baselines de resumos da mesma capacidade nos quatro componentes, e superam E037 células→resumos das mesmas capacidades; small melhora DE/direção/variograma frente a E037 small, mas perde MMD. Frente ao delta direto, small ganha DE e praticamente empata variograma, mas perde direção/MMD; large perde pouco DE/MMD, ganha pouco direção e melhora variograma. E036 permanece candidata atual. Saída e loss mudaram juntas, sem isolamento causal; uma seed/transição conhecida. Próxima hipótese proposta: dar melhor escala/informação residual às queries para aprender variação intragrupo, mantendo controles; não executada ou retunada nesta tarefa. Nenhuma candidata E10.5 gerada.

**Validação/comandos:** 14 testes passaram, com1 aviso histórico PyTorch; testes de identidade inicial, permutações de queries/contexto, padding, tamanhos distintos, singletons/ausências e gradientes finitos. `compileall` dos três arquivos novos e `git diff --check` passaram. Três populações locais512×32285 com512 perfis únicos, float32, genes oficiais, finitude/não negatividade e erro CP10k<=0,01; referência/alvo exatamente iguais E037, hashes de dados originais inalterados. Scorer/proxies seed0/42, sem falha; aviso sklearn n_jobs sem efeito registrado. Os oito comparadores E037 estão preservados em comparison.csv/metrics.json.

**Artefatos/encerramento:** model/runner/tests novos, EXPERIMENTS/STATUS atualizados, abordagens anteriores preservadas. Em `outputs/population_transformer/E038/seed42_pca32_k32_s128_n512/`: config/provenance, sampling/máscaras, projeções/quantis, checkpoints/históricos, conjuntos latentes completos por célula com índices de âncoras, h5ad locais, JSONs veckit/proxies, comparison.csv, validation.json, delta_diagnostics.json e README.md. Critérios técnicos atendidos; melhoria conjunta/deformação rica não demonstradas. Sem fontes externas, Ollama, dados reais E10.5 ou submissão automática.

### E038 — geração posterior autorizada: large, 1.500 células

O responsável solicitou explicitamente uma população E10.5 do delta celular large para submissão manual, apesar do gate conjunto local negativo. Sem retreino: checkpoint large E038, representação E037 PCA32/K32, contexto128/seed44, queries completas de5.000 células E9.5 amostradas com seed1042, seleção sem reposição de1.500/seed42, decoder E032 beta0,10, suporte de genes calculado no treino oficial E9.5 (partição1024/256/512, seed43). Sem dados reais E10.5 ou fontes externas. Novo runner `src/scripts/run_e038_generate.py`; comando `uv run --no-sync python -m src.scripts.run_e038_generate`. Verificação: replay do baseline local large congelado, contrato estrutural, genes/ordem, unicidade, CP10k, leitura do arquivo salvo e hashes dos inputs. Artefatos/configuração em `outputs/population_transformer/E038/final_large_beta0.1_seed42_n1500/`.

**Resultado da geração:** candidata salva com1.500 perfis únicos×32.285 genes oficiais, float32 finita/não negativa, ordem gênica preservada. Replay local large exatamente igual (erro máximo0); erro máximo CP10k0,001953125<=0,01; leitura pós-gravação exatamente igual e hashes dos dados/representação/checkpoint inalterados. `config.json`, `validation.json` e `latent_prediction.npz` salvos junto da candidata. Critérios técnicos atendidos; gate científico conjunto permanece negativo e não há score oficial dessa candidata. Próximo passo: submissão manual e comparação com E036 total51,00.

### E038 — candidata small de 1.500 células autorizada

Mesmo protocolo da candidata large: beta0,10, seed42, PCA32/K32 E037 congelados, contexto128/seed44, pool5.000 E9.5/seed1042, suporte treino E9.5/seed43. Apenas checkpoint e baseline de replay passam a small E038; sem retreino ou dados E10.5. Runner recebe opção `--model`, preservando large como padrão. Comando: `uv run --no-sync python -m src.scripts.run_e038_generate --model small`. Artefatos em `outputs/population_transformer/E038/final_small_beta0.1_seed42_n1500/`. Geração e validação em andamento; gate científico anterior preservado.

**Resultado small:** arquivo salvo e validado:1.500 perfis únicos×32.285 genes, ordem oficial, float32 finita/não negativa. Replay do baseline local small exatamente igual (erro0); erro CP10k máximo0,001953125; leitura do h5ad exatamente igual; hashes dos dados e artefatos congelados inalterados. Configuração, hashes e checks em config.json/validation.json, latentes e seleção em latent_prediction.npz. Contrato técnico e `git diff --check` passaram; gate científico conjunto continua negativo, score oficial ainda desconhecido. Próximo passo: submissão manual e comparação com large/E036.

### E039 — Validade preditiva do pseudo-teste local frente ao leaderboard

**Data:** 2026-10-15. **Marco:** M5/M7 (análise, sem treino). **Estado do código:** base `b916e67` com alterações locais preexistentes preservadas; sem commit.

**Hipótese:** as métricas locais do `veckit` (transição conhecida E8.5→E9.5, 512 células) ordenam as candidatas como o leaderboard E10.5 ordena. Suspeita: não (ex.: E034 local DE 0,53 vs LB 43,5).

**Dados/configuração:** 15 candidatas com score informado (copy_last, E020, E021, E029 delta/small, E030 0,125/0,25, E031, E032, E033, E034, E035 PCA32/K32 e PCA64/K64, E036 beta 0,10/0,30); scores copiados em dicionário documentado no script (fontes: EXPERIMENTS/STATUS, `leaderboard_reported.json`, apresentação HTML para E033/E034). Métricas locais lidas de JSONs `veckit` existentes; `copy_last` local calculado nesta tarefa. Qualidade do pareamento: `exact` (copy_last, E035 x2), `same_config_diff_run` (E029 x2, E032, E036 beta0,10 via E032 zero_0.1), `approx` (E021 em outro protocolo E8.25→E8.5/1024; E030 0,25 via ancoragem rígida E031; E031 assumido small; E034 inferido PCA32/K32 small), sem local (E020, E030 0,125, E033, E036 beta0,30). Seed 0, 10.000 permutações (bicaudal, sem correção de multiplicidade); Spearman, Kendall tau-b, concordância par-a-par (empates excluídos; mmd/variograma/pb_rel_err/JSD com sinal invertido). Totais ausentes recomputados com pesos 0,25/0,25/0,30/0,20 (E031: 47,665).

**Comandos:** `uv run veckit --task T1 --input <reference.h5ad> --target <target.h5ad> --seed 0 --out outputs/analysis/E039/copy_last_*.json` (E029 e E035; idênticos); `uv run python -m src.scripts.analyze_e039_local_vs_leaderboard`; `uv run pytest tests/test_e039_analysis.py -q` (2 passed).

**Resultados (grupo P95_all, n=10):** DE local→LB DE rho 0,02 (p 0,97; sem copy_last n=9: 0,41, p 0,28); direção→direção 0,95 (p<0,001; concordância 93%); mmd→mmd 0,59 (p 0,08); variograma→variograma 0,38 (p 0,28; sem copy_last 0,61, p 0,09). Qualquer métrica local→LB total: rho entre −0,19 e 0,40, todos p>0,25; DE local→total tem concordância de pares 41%. Subgrupo `exact` n=3: sem poder. Misturar protocolos (E021) altera correlações (ex.: mmd→mmd 0,69, p 0,03) — confundido, não usar. Detalhes em `outputs/analysis/E039/correlations.csv`.

**Lacunas/inconsistências:** `copy_last` local tem DE/direção 0 por construção e LB 50 por definição, o que ancora correlações de DE/direção; o modelo submetido em E031 não é especificado; E033/E034 só têm números na apresentação (configuração E033 não identificada); candidatas E010.5 (1.500/2.500 células, pool 5.000) diferem do teste local (512); candidata E032 histórica não reproduzida bit a bit; scores do LB têm uma casa decimal e uma seed.

**Conclusão:** só a direção local acompanha a direção do LB; DE e variograma locais não são confiáveis para ranquear DE/variograma do LB, e nenhuma métrica local prediz o total. Com n≈10, candidatas correlatas e pareamento parcialmente aproximado, o poder é baixo: ausência de correlação não é prova de ausência, e correlações significativas isoladas não corrigem múltiplos testes.

**Decisão:** não selecionar configurações por uma métrica local isolada nem usar o local como proxy do total LB; manter o local como checagem de contrato/sanidade, e considerar DE/variograma locais com ceticismo. Artefatos: `src/scripts/analyze_e039_local_vs_leaderboard.py`, `tests/test_e039_analysis.py`, `outputs/analysis/E039/{table.csv,correlations.csv,config.json,README.md,copy_last_*.json}`. Nenhum dado real E10.5 ou fonte externa usado.

### E041 — Auditoria do dataset externo D012 (GSE150817, Feulner et al. 2024)

**Data:** 2026-10-15. **Marco:** auditoria de dados externos (sem treino, sem alterar o pipeline). **Estado do código:** base `b916e67` + alterações locais não commitadas; scripts novos `src/scripts/audit_e041_gse150817.py`, `src/scripts/audit_e041_analysis.py`, `tests/test_e041_reader.py`.

**Hipótese:** D012 pode ser harmonizado aos 32.285 genes oficiais e os genes que mudam E8.5→E9.5 continuam mudando em E14.5+; a plataforma (Drop-seq vs oficial) é um confundidor a quantificar.

**Configuração:** seed 0; leitura do TSV em blocos de 250 genes → CSR células×genes float32 (UMI crus); normalização `log1p(CP10k)` com CP10k sobre os 23.249 genes de D012 e depois restrição aos genes compartilhados na ordem oficial; HVG = scanpy `seurat` top-2000 em E8.5+E9.5 oficiais; top-500 = maiores |Δ pseudobulk log1p| E8.5→E9.5 (32.285 genes). Config e SHA-256 em `outputs/analysis/E041/config.json`.

**Dados:** `data/external/GSE150817/*.tsv.gz` (SHA-256 em `SHA256SUMS`, conferidos contra `DATA_POLICY.md`), `data/E85.h5ad`, `data/E95.h5ad` (somente leitura). Cache derivado (gitignored): `data/external/GSE150817/derived/gse150817_raw.h5ad` + `gse150817_raw.provenance.json`.

**Comandos:** `uv run pytest tests/test_e041_reader.py -q` (1 passed); `uv run python src/scripts/audit_e041_gse150817.py cache` (12 min, pico 2,9 GB); `uv run python src/scripts/audit_e041_gse150817.py analyze` (pico ~8,9 GB RSS).

**Resultados:**
- Forma: 67.330 células × 23.249 genes, 84.917.768 não zeros, inteiros 1–1136 (UMI crus). Oficial: 16.787/17.057 × 32.285, `log1p(CP10k)` (soma expm1 por célula = 10.000), sem `.raw` nem layers: contagens cruas do oficial não existem nos arquivos.
- Reconciliação 49.769: o arquivo `final_cells` já está filtrado (is_doublet sempre FALSE, nFeature ≥ 500, percent.mt ≤ 15, nCount 606–10.000). Nenhum filtro nem soma de estágios reproduz 49.769; o mais próximo numa grade arbitrária (scrublet<0,1 & mt<8: 49.771) é coincidência, não evidência. **Não reproduzido.**
- Genes: ambos símbolos MGI (sem Ensembl); sem duplicatas nem colisões de caixa. Sobreposição exata 19.320 (59,8% dos oficiais; 83,1% de D012); 12.965 oficiais ausentes (muitos `Gm*`/`*Rik`); 3.929 ids de D012 ausentes do oficial (anotação mais nova, ex. `Gm38148`). HVG-2000: 1.532 (76,6%). Top-500 mudando: 494 (ausentes: Afp, Ambp, Lin28a, Atp5o, AY036118, Gm7324).
- Plataforma: zeros nos genes compartilhados 0,78 (oficial) vs 0,93–0,94 (D012); genes detectados/célula ~4.100–4.200 (oficial) vs ~1.000–1.230 (D012); UMI mediana D012 1.930–2.650 (oficial não comparável: normalizado); fração mt mediana 3–6% (D012) vs 6,0–6,5% (oficial, 13 genes mt-).
- Diagnóstico: 1−Pearson do pseudobulk até E9.5: E8.5 0,006; E14.5 0,177; E16.5 0,191; E18.5 0,215; P0 0,243; P4 0,221; P7 0,237 (Spearman vs dias 0,83, **não** estritamente monotônico: P0 > P4). Corr. de Δ1=E9.5−E8.5 com E14.5−E9.5: Pearson 0,20/Spearman 0,16 (todos os genes), 0,31/0,32 (top-500); nulo por permutação sd 0,007. Dentro de D012 (sem plataforma): Δ1 vs E16.5−E14.5 r=0,13 (top-500: 0,14); correlações entre deltas consecutivos instáveis (+0,35, −0,14, −0,48, +0,38). Após projetar fora o offset comum D012−E9.5 (≈96% da variância de Δ2), a correlação com Δ1 cai a ≈0 (−0,02 a 0,07), limite inferior conservador pois remove também biologia comum. Top-k (k=50/100/250/500, E14.5−E9.5): interseção 3/12/53/135 (aleatório 0,13/0,5/3,2/12,9), mesmo sinal 2/5/40/102.
- Composição: E14.5–P0 dominados por cardiomiócitos ventriculares (33–39%) e fibroblastos (13–22%); P4/P7 por fibroblastos (39%/50%).

**Conclusão:** D012 usa os mesmos símbolos e cobre 60% dos genes (77% HVG), mas o offset de plataforma é muito maior que a mudança E8.5→E9.5 e contamina qualquer diferença E9.5→E14.5. Há sinal fraco de continuidade (acima do nulo, concentrado em genes que mais mudam) que não sobrevive à remoção do offset comum e é confundido com biologia tardia (fibroblastos, maturação). Exploratório.

**Decisão:** D012 permanece PERMITIDO e auditado; nenhum modelo usa D012 até haver correção de plataforma (p.ex. rank/quantil por gene ou normalização por pseudobulk) e um desenho que trate só genes compartilhados. 49.769 permanece não reconciliado (D012 não alterado). Artefatos: `outputs/analysis/E041/` (summary.json, config.json, CSVs, README.md).

### E042 — Interpolação com deslocamento D012 (E14.5): teste local E8.5→E9.5 e candidatas E10.5

**Data:** 2026-10-15. **Marco:** M5/M7. **Estado do código:** base `b916e67` + alterações locais não commitadas; `src/scripts/run_e042_d012_interpolation.py`, `tests/test_e042_interpolation.py` (3 passed).

**Hipótese:** o contraste D012(E14.5) − E8.5, após remover o efeito de nível de expressão/plataforma, aponta a direção E8.5→E9.5 e melhora o pseudo-teste local frente a copy_last; aplicado a E9.5 (t=0,2) pode mover o LB E10.5 (E036 β0,10 = 51,00). Hipótese cautelosa: E041 mostrou que o offset de plataforma domina e que o sinal de continuidade é fraco.

**Configuração (registrada em `outputs/analysis/E042/config.json` antes de pontuar, incluindo a regra de seleção):** regra anti-vazamento: nenhum braço usa E9.5 (a função de braços só recebe médias de E8.5 e D012; teste de pytest inspeciona fonte/assinatura). D012 E14.5 normalizado log1p(CP10k) nos próprios genes (como E041), restrito aos 19.320 genes compartilhados; genes não compartilhados inalterados. t=(9,5−8,5)/(14,5−8,5)=1/6. Braços: A0 copy_last (512 células `reference.h5ad` de E035); A1 shift ingênuo t·(m14−m85); A2 resíduo de Δ após mediana por 50 bins de quantil de m85 (interpolação linear), shift t·r; A3 mapeamento por quantil de m14 sobre a distribuição de m85 entre genes, shift t·(mapeado−m85); A4 top-k |r| de A2 (base A2 fixada antes dos scores), k=100/500. Clip ≥0, sem renormalização CP10k. Médias de E8.5 em `data/E85.h5ad` completo (entrada legítima). Scorer: `veckit --task T1 --input <braço> --target E035/train/target.h5ad --reference E035/train/reference.h5ad --seed 0` (convenção E039; A0 reproduz os valores do E039). Seed de geração 42. **Regra de seleção:** vencedor = maior `de_direction` local entre braços com `mmd_u ≤ mmd_u(A0)+0,01` e direção > A0; sem vencedor → resultado negativo e A2 rotulado como tal. DE/variograma/total reportados, não preditivos (E039).

**Comandos:** `uv run pytest tests/test_e042_interpolation.py -q`; `uv run python -m src.scripts.run_e042_d012_interpolation local` (2:37, pico 2,2 GB); `uv run python -m src.scripts.run_e042_d012_interpolation submit` (11 s, pico 2,6 GB).

**Resultados locais (512 células, seed 0):**

| Braço | DE | Direção | MMD | Variograma | Energy | pb_rel_err |
|---|---|---|---|---|---|---|
| A0 copy_last | 0,000 | 0,000 | 0,0389 | 0,00134 | 0,531 | 0,1108 |
| A1 ingênuo | 0,129 | 0,209 | 0,0413 | 0,00220 | 0,556 | 0,1094 |
| A2 resíduo-nível | 0,129 | 0,267 | 0,0355 | 0,00327 | 0,494 | 0,1074 |
| A3 quantil | 0,113 | **0,274** | 0,0363 | 0,00450 | 0,518 | 0,1083 |
| A4 k=100 | 0,097 | 0,070 | 0,0374 | 0,00155 | 0,547 | 0,1121 |
| A4 k=500 | 0,129 | 0,139 | 0,0363 | 0,00188 | 0,531 | 0,1108 |

Referência: E036/E035 small (modelo, não é braço) tem direção local 0,445 e DE 0,436 (E035), muito acima de qualquer braço. **Vencedor pela regra: A3** (direção 0,274; ΔMMD −0,0026). A2 está praticamente empatado (0,267; MMD melhor). Variograma piora em todos os braços globais (até 3,4×); A4 é o que menos o piora, mas com pior direção. Direção de A0 é 0 por construção (reference=input), logo qualquer deslocamento "bate" A0 nesse critério; a ressalva vale e foi declarada.

**Diagnóstico por gene (pós-hoc; Δ verdadeiro = média E9.5 − média E8.5 oficiais, 19.320 genes):** correlação de Pearson (todos / top-500 |Δ|) do shift com o Δ verdadeiro: A1 0,377/0,576; A2 0,380/0,521; A3 0,411/0,557; A4 k100 0,186/0,287 (somente genes ativos: 0,486); A4 k500 0,286/0,433 (ativos 0,490). Concordância de sinal no top-500: A1 0,72; A2 0,78; A3 0,77; A4 k100 0,10 e k500 0,28 (gating pelo resíduo escolhe genes cujo sinal está majoritariamente errado, apesar da correlação positiva — sinal de que a magnitude, não a direção, domina). Ressalva: m85 aparece no Δ verdadeiro (m95−m85) e no shift (m14−m85), inflando a correlação via ruído/regressão à média; por isso o valor não é comparável ao 0,20 de E041 (Δ1 vs E14.5−E9.5). Arquivos: `local_metrics.csv`, `per_gene_diagnostics.csv`, `local_results.json`.

**Parte 2 — candidatas E10.5 (E9.5 + D012 E14.5, t=0,2, A3 refeito com m95 e m14):** 1) PRIMARY: E036 β0,10 reaproveitado (SHA-256 `481f0daee8055073d74bad0098d94f6a275924cbd1b1a0f82a16500eed25aa8d`, não regenerado) + shift A3, `outputs/population_transformer/E042/e10_5_E036_beta0.1_plus_D012_A3_1500.h5ad`, SHA-256 `426dfa5f71fd2f95684edf074884b6dd9423b80ea06601b8503e41b64c6e36a6`. 2) SECUNDÁRIA: copy_last E9.5 (1.500 células, `default_rng(42)`) + shift A3, `e10_5_copylast_E95_plus_D012_A3_1500.h5ad`, SHA-256 `4282d26e3eb649dc35a555b73056de798e0f83ce8ba7b91719fcb0963f2f3b6c`. Ambos passam `validate_task1_output` (1500×32285, float32, finitos, ≥0, ordem oficial; 1.500 células únicas). Shift médio absoluto 0,019 (máx. 0,70); 19.277 genes com shift não nulo. **Efeitos colaterais a registrar:** a fração de zeros da primária cai de 0,731 (E036) para 0,605, pois shifts positivos ativam zeros — o desenho de suporte de zeros do E032/E036 (β) é parcialmente desfeito; a soma CP10k por célula deixa de ser 10.000 (9.082–10.895 primária; 9.305–10.233 secundária). Config/hashes em `outputs/population_transformer/E042/config.json`.

**Leaderboard E10.5 (2026-10-15, informado pelo responsável).**

| Arquivo | Total | DE | Direção | MMD | Variograma |
|---|---|---|---|---|---|
| E036 β0,10 (referência) | 51,00 | 45,5 | 54,7 | 56,2 | 45,5 |
| E036 β0,10 + A3 | 47,13 | 45,5 | 55,3 | 53,4 | 29,5 |
| copy_last E9.5 (referência) | 50,00 | 50 | 50 | 50 | 50 |
| copy_last E9.5 + A3 | 43,9 | 42,2 | 53,7 | 46,7 | 29,5 |

**Conclusão.** O deslocamento D012 traz um ganho pequeno de direção (+0,6 sobre E036; +3,7 sobre copy_last), coerente com a continuidade fraca medida no E041, mas destrói o variograma (−16 a −20 pontos, idêntico nos dois arquivos, logo causado pelo shift) e piora MMD; DE não melhora. A queda é compatível com a ativação de zeros (0,731→0,605) e com o deslocamento comum de plataforma. **Decisão:** encerrar o uso de D012 como deslocamento aditivo de expressão. Uso residual possível (não planejado): apenas como sinal de direção restrito a genes já não nulos, sem tocar zeros. Próximo: E040.

**Dados externos a declarar em qualquer submissão desses arquivos:** GSE150817 (Feulner et al. 2024), estágio E14.5, e GSE109247 (fonte das réplicas E14.5, WT). D012 já está em `DATA_POLICY.md`; E10.5 real não foi usado.

**Conclusão:** resultado local positivo porém modesto e frágil: a correção por quantil/nível melhora direção local (≈0,27) e MMD ligeiramente, mas fica bem abaixo do próprio modelo E036 (0,445) e piora o variograma; só 19.320 genes; A2 e A3 não são distinguíveis (0,267 vs 0,274, uma seed/512 células, sem intervalo). Pela E039, direção local prevê a direção do LB, mas DE/variograma não; o risco no LB é a perda de variograma (E036 β0,10 ganhou +2,4 nele) e a mudança de suporte de zeros. Plataforma domina (E041); o ganho de direção pode refletir viés comum de offset e não biologia.

**Decisão:** submeter a primária (e opcionalmente a secundária como diagnóstico) ao LB declarando os dados externos; não tunar braços após ver os scores; resultado do LB decide se D012 entra no pipeline. Limitações: uma seed de scorer, 512 células, D012 só E14.5, braços pré-registrados sem afinar t nem bins.

### E040 — Magnitude γ e ruído entre checkpoints (base E036)

**Hipótese:** a magnitude da extrapolação E9.5→E10.5 (γ=1 herdado de E8.5→E9.5) está mal calibrada; independentemente, a escolha do checkpoint explica parte relevante do score (E034 47,3 vs E035 50,6 com treino equivalente). Desenho pré-registrado em `docs/NEXT_STEPS.md`.

**Código/estado:** árvore de trabalho sobre `b916e67` (sem commit). Mudanças default-preservantes: `--magnitude-gamma` (padrão 1,0) e `scale_prediction` em `src/scripts/run_e031_selective_activation.py`; `--model-seed` (padrão = `--seed`) em `run_e029_grouped_official.py`. Driver: `src/scripts/run_e040_gamma_seeds.py` (estágios sanity/train/build/diagnose). Teste: `tests/test_e040_gamma.py` (3 passam: identidade em γ=1, linearidade do deslocamento de centros e da log-proporção, γ=0 devolve a fonte).

**Definição de γ:** `latent_mean = c_src + γ(c_pred − c_src)`; `p = exp(log p_src + γ(log p_pred − log p_src))` renormalizado (piso 1e-8). Dispersão intragrupo não é escalada. Resíduos, decodificação, beta 0,10 em zeros suportados, amostragem de células (seed 42) inalterados. Em γ=1 a predição é devolvida sem tocar.

**Checkpoint:** o do E036 existe (`outputs/population_transformer/E035/pca32_k32_seed42/train/small_checkpoint.pt`, época 246, loss 0,00613003), logo não foi retreinado. **Seeds de checkpoint:** `--model-seed` 43/44/45 variam *apenas* inicialização/dropout do Transformer; partição de dados, encoder Nyström+PCA32 e K-means permanecem seed 42 (isola o ruído de treino do Transformer e mantém os grupos comparáveis ao E036). Treino idêntico ao E035 (`--models small`, PCA32, K32, 250 épocas, paciência 25).

**Sanidade (obrigatória):** γ=1,0 no checkpoint E036 reproduz o arquivo E036 β0,10 com SHA-256 idêntico (`481f0daee8055073d74bad0098d94f6a275924cbd1b1a0f82a16500eed25aa8d`), erro máximo 0, mesmos genes/forma/group_id (`outputs/population_transformer/E040/sanity.json`).

**Comandos:** `uv run --no-sync python -m src.scripts.run_e040_gamma_seeds {sanity,train,build,diagnose}`. Config por arquivo em `E040/<nome>/config.json`; comandos em `commands.jsonl`; `manifest.json` com SHA-256 e contrato. Tempo: sanidade 40 s (pico 4,2 GB RSS), treino+geração ≈ 10 min, diagnóstico local ≈ 7 min. Todos passam `validate_task1_output` (1500×32285, float32, finitos, ≥0, ordem oficial).

**Manifesto (arquivo `outputs/population_transformer/E040/<nome>/e10_5_small_zero_0.1_1500.h5ad`):**

| nome | γ | seed modelo | época | val loss | SHA-256 |
|---|---|---|---|---|---|
| g0.5 | 0,5 | 42 | 246 | 0,006130 | 78688b0ed040450812b8578b2f28d542278ce4860e89c94f67bf6dbaf160b0bd |
| g0.75 | 0,75 | 42 | 246 | 0,006130 | dd0dbb8857c1b88d9db3fc6689b376e53590be5a151f27a6107d8f47058036e3 |
| g1.25 | 1,25 | 42 | 246 | 0,006130 | dfbc1c2210f91a6c9265503fd6a2d77e7e9627aecfa74f77380ecd236c61824c |
| g1.5 | 1,5 | 42 | 246 | 0,006130 | 0282289f1ee1e568aa7cb52988d16334dcfa2cc7961da272e90f36aa09ef08d5 |
| seed43_g1 | 1 | 43 | 242 | 0,004889 | 9469fb7220dc7cadbfa45610b7562734122701ac699a6fad62175abc309ff966 |
| seed44_g1 | 1 | 44 | 246 | 0,009119 | 4a199ab38d5bbb99acd4fdefb1b50b2082e13d1b7ab7775d3157581187202c13 |
| seed45_g1 | 1 | 45 | 248 | 0,007368 | 24ee3da2cae927eef8fbb3ed8be010492629f36939bcb11c25024fe7c72a827e |

**Diagnósticos locais (E8.5→E9.5, E035 train reference/target, scorer veckit T1 seed 0, 512 células; não usados para seleção; pela E039 só a direção local prediz o LB — DE, variograma e total locais não são preditivos).** Arquivo `E040/diagnostics_local.json`.

| configuração | DE | direção | MMD | variograma | pb_rel_err | JSD |
|---|---|---|---|---|---|---|
| γ=0,5 | 0,323 | 0,383 | 0,0245 | 0,0010 | 0,089 | 0,022 |
| γ=0,75 | 0,436 | 0,430 | 0,0185 | 0,0008 | 0,080 | 0,020 |
| γ=1 (E036) | 0,436 | 0,436 | 0,0186 | 0,0008 | 0,080 | 0,019 |
| γ=1,25 | 0,387 | 0,449 | 0,0148 | 0,0008 | 0,084 | 0,018 |
| γ=1,5 | 0,387 | 0,408 | 0,0175 | 0,0010 | 0,099 | 0,020 |
| seed 43 | 0,371 | 0,389 | 0,0216 | 0,0010 | 0,095 | 0,016 |
| seed 44 | 0,452 | 0,448 | 0,0160 | 0,0008 | 0,079 | 0,016 |
| seed 45 | 0,484 | 0,420 | 0,0184 | 0,0008 | 0,082 | 0,022 |

**Estatísticas E10.5 frente ao E036** (`E040/diagnostics_e105.json`): fração de zeros 0,727–0,737 (E036 0,731); diferença média absoluta do pseudobulk frente ao E036 0,005–0,006 (γ) e 0,007–0,009 (seeds); L1 das proporções de grupo 0,11–0,16 (γ) e 0,16–0,20 (seeds); 32 grupos ativos em todos. A variação entre seeds de checkpoint (pseudobulk e proporções) é maior que a de γ∈[0,5;1,5].

**Leitura (local, não evidência de LB):** a direção local é não monotônica em γ, com máximo em 1,25 (+0,013 sobre γ=1) e queda em 0,5 e 1,5; a variação entre seeds em γ=1 (direção 0,389–0,448; DE 0,371–0,484) é maior que o efeito de γ em torno de 1. Loss de validação não ordena a qualidade local (seed 43 tem a menor loss e a pior direção). Uma seed/transição/512 células, sem intervalo.

**Critério de seleção (pré-registrado):** total do leaderboard E10.5 (referência E036 51,00; 45,5/54,7/56,2/45,5). Melhor γ na borda da grade → estender a grade; grande dispersão entre seeds → dia 2 = ensemble de deltas por seeds no melhor γ (não gerado; o código aceita isso trivialmente via `scale_prediction` + média de `raw` por checkpoint, ainda não implementado).

**Limitações:** γ escala só deslocamento de centros e log-proporções (não dispersão nem decoder/zeros); seeds variam só o treino do Transformer, não a partição/K-means; 1.500 células por arquivo com seed de amostragem 42 fixa. **Status:** aguardando leaderboard.

#
**Leaderboard E10.5 parcial (2026-10-15, informado pelo responsável).**

| Arquivo | Seed modelo | γ | val loss | Total | DE | Direção | MMD | Variograma | Direção local |
|---|---|---|---|---|---|---|---|---|---|
| g0.5 | 42 | 0,5 | 0,006130 | 49,74 | 43,7 | 54,1 | 53,6 | 46,0 | 0,383 |
| γ=1 (sanidade, = E036) | 42 | 1 | 0,006130 | 51,04 | 45,5 | 54,7 | 56,2 | 45,5 | 0,436 |
| g1.25 | 42 | 1,25 | 0,006130 | 51,30 | 46,9 | 53,7 | 57,1 | 45,1 | 0,449 |
| **seed43_g1** | 43 | 1 | **0,004889** | **54,38** | 49,8 | 58,2 | 60,2 | 46,6 | 0,389 |

Leituras:

- Re-submeter o arquivo idêntico ao E036 deu 51,04 vs 51,00: o avaliador é praticamente determinístico (ruído ≈0,04).
- γ tem efeito pequeno e monotônico (0,5 → 1 → 1,25: 49,74 → 51,04 → 51,30); a hipótese "γ<1 recupera DE/variograma" é refutada (DE cai com γ menor).
- O checkpoint domina: seed43 ganha +3,3 sobre o E036, com ganho em todos os componentes; é a primeira candidata com variograma e MMD claramente acima de 50 junto com DE ≈50.
- **A direção local falhou aqui**: seed43 tem a pior direção local (0,389) e a melhor direção oficial (58,2). O E039 (Spearman 0,95) não generaliza para comparação entre checkpoints.
- **Hipótese nova, pré-registrada antes dos scores de seed44/45:** o val loss do treino ordena o leaderboard entre checkpoints (seed43 0,00489 → 54,38; E035/E036 0,00613 → 51,0; E034 0,00623 → 47,3). Previsão: seed45 (0,00737) e seed44 (0,00912) ficam **abaixo de 51**. Se confirmada, o val loss vira o seletor de checkpoint sem leaderboard, essencial para E12.5 (2 submissões).

**Teste adicional de β no seed43 (2026-10-20, pedido do responsável, sem nova versão).** Hipótese: reduzir a amplitude das ativações em zeros suportados (β, E032) de 0,1 para 0,01 melhora o variograma sem perder DE. Mesmo checkpoint `train_modelseed43` (época 242, val 0,004889), γ=1, seed 42, 1.500 células, pool 5.000; só `--zero-change-scales` muda. Comando: `uv run --no-sync python -m src.scripts.run_e031_selective_activation --output-dir outputs/population_transformer/E040/seed43_g1_beta0.01 --small-checkpoint outputs/population_transformer/E040/train_modelseed43/small_checkpoint.pt --models small --zero-change-scales 0.1 0.01 --magnitude-gamma 1.0 --latent-dim 32 --groups 32 --seed 42 --threads 4 --device auto --final-e10 --n-cells 1500 --final-source-pool-cells 5000` (local: mesmo comando sem `--final-e10 --n-cells --final-source-pool-cells`, saída `E040/local/seed43_g1_beta0.01`). Sanidade: β=0,1 reproduz `seed43_g1` bit a bit (SHA-256 `9469fb72…`). Depois do LB, mesma chamada com β∈{0,01; 0,001; 0} em `E040/seed43_g1_beta0` (β=0,01 idêntico, SHA-256 `b13b86e5…7daf17`). Todos os arquivos: 1500×32285, float32, finitos, ≥0, 1.500 células únicas.

| β | LB total | DE | direção | MMD | variograma | DE local | direção local | MMD local | variograma local | zeros E10.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0,1 (seed43_g1) | 54,38 | 49,8 | 58,2 | 60,2 | 46,6 | 0,371 | 0,389 | 0,02156 | 0,001041 | 0,731 |
| **0,01** | **55,21** | 49,7 | 57,8 | 60,3 | **51,2** | 0,371 | 0,382 | 0,02129 | 0,000975 | 0,731 |
| 0,001 | não submetido | | | | | 0,371 | 0,382 | 0,02126 | 0,001023 | 0,731 |
| 0 | não submetido | | | | | 0,371 | 0,377 | 0,02126 | 0,001057 | 0,878 |

LB informado pelo responsável. Local = E8.5→E9.5, scorer veckit T1 seed 0, alvo/referência E035 train, 512 células. Métricas em `E040/seed43_g1_beta0.01/diagnostics.json` e `E040/seed43_g1_beta0/diagnostics.json`.

Leituras:

- **Novo melhor: β=0,01 = 55,21** (+0,83); ganho quase todo no variograma (+4,6), DE/MMD estáveis, direção −0,4. Diferença média absoluta vs β=0,1 na matriz E10.5: 0,00064 (máx. 0,23); β muda só a amplitude, não o suporte.
- β=0 (zeros do âncora permanecem zero) muda a estrutura: zeros 0,731 → 0,878 com média praticamente igual. Localmente o variograma é não monotônico em β (mínimo em 0,01; β=0 pior que 0,1) e a direção cai. Hipótese do responsável (zeros devem continuar zero) não testada no LB; previsão local: β=0 pior que β=0,01.
- **Score local e β:** dentro de um checkpoint fixo, o sinal das mudanças locais bateu com o LB em todos os componentes, em 0,1→0,01 (seed43) e em 0,2→0,1 (E032 local × E036 LB). Isso contrasta com a falha do local entre checkpoints (E040/E044/E046). Hipótese: o local orienta o sentido de pós-processamentos com checkpoint fixo, sem calibrar magnitude; n=2, aguarda confirmação pelo β=0.
- **Decisão:** nova referência = seed43 β=0,01 (55,21). Próximo teste sugerido: submeter β=0 (`E040/seed43_g1_beta0/e10_5_small_zero_0_1500.h5ad`) e, se houver submissão, β=0,001 para separar amplitude de zeros exatos.

- **LB e040_seed43_g1.25_beta0.01** (2026-10-21T00:27:26+00:00, submissão `2495a0c185cc4980bf5a9c87eaccc6b0`): status `scored`; total **56.8065** (DE 50.0, direção 58.3703, MMD 63.6647, variograma 53.0726); rank 134/367; referência 55.21 → acima. Anotado automaticamente por `src/scripts/submit_queue.py`.

- **LB e040_seed43_g1_beta0** (2026-10-21T00:39:21+00:00, submissão `40dd96b60ee74521842cc375315d0c6c`): status `scored`; total **55.5896** (DE 49.6714, direção 57.7981, MMD 60.3368, variograma 53.106); rank 134/367; referência 56.81 → não supera. Anotado automaticamente por `src/scripts/submit_queue.py`.

- **LB e040_seed43_g1.5_beta0.01** (2026-10-22T00:52:28+00:00, submissão `c216cb9f5f1242008a701325fcbd5cdd`): status `scored`; total **57.0748** (DE 50.6735, direção 57.739, MMD 64.9384, variograma 52.451); rank 132/369; referência 56.81 → acima. Anotado automaticamente por `src/scripts/submit_queue.py`.

- **LB e040_seed43_g2_beta0.01** (2026-10-22T00:54:25+00:00, submissão `b9b67b32207541ffb579d6cfc6bcb13f`): status `scored`; total **57.2982** (DE 50.447, direção 57.3409, MMD 65.6026, variograma 53.3523); rank 126/369; referência 56.81 → acima. Anotado automaticamente por `src/scripts/submit_queue.py`.

- **LB e040_seed43_g2.5_beta0.01** (2026-10-22T00:59:08+00:00, submissão `cc1c630f384f487d81009102d468f603`): status `scored`; total **56.1462** (DE 51.1327, direção 56.6421, MMD 63.5477, variograma 50.6911); rank 126/369; referência 57.3 → não supera. Anotado automaticamente por `src/scripts/submit_queue.py`.

- **LB e040_e052_d32_h4_l1_seed51_g2_beta0.01** (2026-10-22T01:01:47+00:00, submissão `4627221d53d34420b4a027f44a76cde4`): status `scored`; total **53.2158** (DE 46.0275, direção 53.7666, MMD 61.1393, variograma 49.6274); rank 126/369; referência 57.3 → não supera. Anotado automaticamente por `src/scripts/submit_queue.py`.

### E043 — Ensemble de 24 seeds de checkpoint e seleção por val loss (base E036)

**Hipóteses (pré-registradas em `outputs/population_transformer/E043/config.json`, antes dos arquivos finais).** H1: a val loss do treino ordena os checkpoints no leaderboard (escolher a menor entre muitas seeds). H2: a média dos estados E10.5 previstos de muitos checkpoints dá score robusto, ao menos igual ao de uma seed típica.

**Código/estado:** árvore de trabalho sobre `b916e67` (sem commit). Driver `src/scripts/run_e043_multiseed_ensemble.py` (config/train/states/sanity/build/diagnose); função `ensemble_states` em `src/approaches/population_transformer/state_ensemble.py`; teste `tests/test_e043_ensemble.py` (4 passam: identidade com 1 checkpoint, proporções somam 1 e médias aritméticas, determinismo/invariância de ordem, estados idênticos). Mudança default-preservante em `run_e031_selective_activation.py`: `--prediction-npz`, `--dump-prediction`, `--predict-only`.

**Desenho:** treino idêntico ao E040 (`run_e029_grouped_official --models small --model-seed S`, dados/encoder/K-means seed 42) para seeds 46–65; seeds 42–45 reutilizam checkpoints existentes (E035, E040). Estado de entrada (pool E9.5 de 5.000 células) idêntico entre seeds (verificado). Estado bruto previsto de cada seed salvo em npz. Ensemble: média aritmética de `latent_mean` e `latent_dispersion`; proporções médias e renormalizadas; geração como E036 (γ=1, β0,10, 1.500 células, seed 42).

**Sanidade (aprovada):** estado da seed 42 regenera o arquivo E036 bit a bit (SHA `481f0dae…`, erro máx 0) e o da seed 43 regenera `E040/seed43_g1` bit a bit (SHA `9469fb72…`). `E043/sanity.json`.

**Distribuição de val loss (24 seeds, ordenada):**

| posto | seed | época | val loss | train loss |
|---|---|---|---|---|
| 1 | 53 | 192 | 0,004718 | 0,007308 |
| 2 | 43 | 242 | 0,004889 | 0,006566 |
| 3 | 61 | 238 | 0,005517 | 0,005829 |
| 4 | 42 | 246 | 0,006130 | 0,006014 |
| 5 | 58 | 245 | 0,006295 | 0,005820 |
| 6 | 50 | 248 | 0,006342 | 0,006205 |
| 7 | 65 | 249 | 0,006491 | 0,005143 |
| 8 | 47 | 243 | 0,006710 | 0,005588 |
| 9 | 48 | 243 | 0,006808 | 0,006279 |
| 10 | 54 | 241 | 0,006825 | 0,006356 |
| 11 | 46 | 233 | 0,006918 | 0,006614 |
| 12 | 64 | 247 | 0,007158 | 0,005543 |
| 13 | 45 | 248 | 0,007368 | 0,005725 |
| 14 | 56 | 245 | 0,007389 | 0,005316 |
| 15 | 55 | 246 | 0,007546 | 0,005425 |
| 16 | 59 | 249 | 0,007585 | 0,006304 |
| 17 | 49 | 205 | 0,007918 | 0,006692 |
| 18 | 63 | 246 | 0,008206 | 0,005212 |
| 19 | 60 | 248 | 0,008675 | 0,006422 |
| 20 | 52 | 244 | 0,008911 | 0,005991 |
| 21 | 44 | 246 | 0,009119 | 0,005926 |
| 22 | 62 | 246 | 0,009502 | 0,005982 |
| 23 | 57 | 240 | 0,009575 | 0,006081 |
| 24 | 51 | 234 | 0,010228 | 0,006492 |

Mediana ≈ 0,0070; a menor é a **seed 53 (0,004718, época 192)**, não a 43; a seed 43 é a 2ª. As seeds já pontuadas (42: 51,04; 43: 54,38) ocupam os postos 4 e 2.

**Arquivos E10.5 (1.500×32.285, validados por `validate_task1_output`):**

| arquivo | membros | SHA-256 |
|---|---|---|
| F1 `lowest_val` (seed 53) | 53 | 2fad2ed38f56fd8e447c307f2bd39acef4597411e77392ef55717336acb3a7a1 |
| F2 `ensemble_all` | 24 seeds | c70d8e177c2539470f2b5d6fd6ed1add508858fc289fbef3649611aa3266446d |
| F3 `ensemble_top5` | 53, 43, 61, 42, 58 | 091c000b2dc803248db1c86d7baf0c534f378115661eeb7ecf99d4d724a6de75 |

Caminhos: `outputs/population_transformer/E043/files/<nome>/e10_5_small_zero_0.1_1500.h5ad`. Como a menor val loss não é a seed 43, F1b não foi necessário.

**Diagnósticos (não são seleção; `E043/diagnostics.json`, `seeds_diagnostics.csv`).**
(a) Métricas locais veckit: **não pontuadas para as seeds 46–65, por decisão do responsável** (execução interrompida); só há as seeds 42–45 (E040, n=4), logo as correlações locais (ex.: val loss vs MMD ρ=−1,0; vs direção ρ=0,8, p=0,2) não têm poder e não devem ser lidas. (b) Distância ao estado médio das 24 seeds: val loss vs RMS do deslocamento dos centros ρ=0,94 (p≈2e-11, n=24); vs L1 das proporções ρ=−0,13; vs deslocamento médio ponderado ρ=0,25; vs dispersão ρ=−0,09. Ou seja, val loss alta ≈ checkpoint longe do consenso em centros; não em proporções.
(c) Estatísticas E10.5 (fração de zeros; |Δ| médio do pseudobulk e L1 de proporções de grupo vs E036 / vs seed43): F1 0,742; 0,0073/0,165 e 0,0089/0,227. F2 0,729; 0,0051/0,131 e 0,0081/0,211. F3 0,736; 0,0057/0,139 e 0,0069/0,160 (E036 0,731; seed43 0,731). O ensemble fica mais próximo do E036 que as seeds individuais; F3 é o mais próximo da seed 43.

**Ordem de submissão recomendada:** `seed44_g1`, `seed45_g1` (testam H1 conforme pré-registro do E040: previsão <51), depois F1, F2, F3. Se seeds 44/45 ficarem <51 e F1 (menor val loss) > 54, H1 ganha suporte; F2/F3 testam H2 contra 51,04/54,38.

**Limitações:** val loss vem de uma única subamostra de 256 células E9.5 e de uma transição; a seed 53 parou na época 192 (outro regime); média aritmética de proporções/centros pode borrar grupos; sem avaliação local das seeds 46–65; só 2 pontos de LB para H1 até seed44/45. Custos: treino 20 seeds 448 s (3 em paralelo), estados 386 s, sanidade 92 s, build 120 s; pico ≈3,6 GB RSS; E043 ocupa 3,0 GB (pode-se apagar `train_modelseed*/*.h5ad`). **Status:** aguardando leaderboard.

**Leaderboard E10.5 (2026-10-19, informado pelo responsável).**

| Arquivo | Val loss (posição em 24) | Total | DE | Direção | MMD | Variograma |
|---|---|---|---|---|---|---|
| seed43 (E040) | 0,004889 (2ª) | **54,38** | 49,8 | 58,2 | 60,2 | 46,6 |
| F1 seed53 | 0,004718 (1ª) | 53,4 | 46,3 | 57,2 | 59,2 | 48,5 |
| F3 ensemble top5 | — | 52,4 | 47,0 | 56,4 | 57,3 | 46,9 |
| seed42 (E036) | 0,006130 (4ª) | 51,04 | 45,5 | 54,7 | 56,2 | 45,5 |
| seed45 (E040) | 0,007368 (13ª) | 51,0 | 45,0 | 54,9 | 56,2 | 46,0 |
| F2 ensemble 24 | — | 50,0 | 44,9 | 53,4 | 54,8 | 45,0 |
| seed44 (E040) | 0,009119 (21ª) | 49,1 | 44,5 | 52,4 | 53,9 | 43,7 |

**Conclusão.**

- **H1 apoiada.** Nos 5 checkpoints com score, a ordem da val loss quase reproduz a do LB (Spearman 0,90; única inversão é 53↔43, ambos no topo). Previsão pré-registrada no E040: seed44 < 51 confirmada (49,1); seed45 < 51 ficou no limite (51,0, empate com seed42), não estritamente confirmada.
- **H2 refutada para a média de todas as seeds.** O ensemble de 24 (50,0) fica abaixo da seed típica; o top5 (52,4) fica abaixo das duas melhores seeds isoladas. Média de estados entre checkpoints dilui o deslocamento dos centros (coerente com ρ=0,94 entre val loss e distância ao consenso: seeds boas não são "o consenso").
- **Decisão.** Regra de seleção de checkpoint: menor val loss entre seeds. Candidatas atuais: seed43 (54,38) e seed53 (53,4). Próximos passos propostos: tornar a val loss menos ruidosa (várias subamostras de validação) antes de ampliar o número de seeds, e testar γ=1,25 nas seeds do topo.

- **LB e043_seed53_g1_beta0.01** (2026-10-21T00:42:53+00:00, submissão `cc86c05ea5274713bf479716f480de12`): status `scored`; total **54.0126** (DE 46.216, direção 56.8009, MMD 59.2491, variograma 52.4184); rank 134/367; referência 56.81 → não supera. Anotado automaticamente por `src/scripts/submit_queue.py`.

- **LB e043_seed53_g1_beta0.01** (2026-10-21 00:42 UTC, submissão `cc86c05ea5274713bf479716f480de12`, anotado manualmente): checkpoint F1 seed53 com β=0,01, γ=1, arquivo `E043/files/F1_seed53_beta0.01/e10_5_small_zero_0.01_1500.h5ad` (SHA-256 `343d4b1a…`). Total **54,01** (DE 46,22, direção 56,80, MMD 59,25, variograma 52,42) vs 53,4 com β=0,1 (+0,6; previsão do NEXT_STEPS ~54,2) e vs 55,21 do seed43 β=0,01 (abaixo).

### E044 — Treino com reamostragem, zero-init e validação multi-subamostra (base E036)

**Hipótese (pré-registrada em `outputs/population_transformer/E044/config.json`, antes do treino).** As seeds divergem porque o modelo é ajustado a uma única amostra fixa (memoriza seu ruído amostral) e a inicialização escolhe a solução. Reamostrar a transição a cada época, partir de copy-last e validar em várias subamostras deveria (a) reduzir a dispersão entre seeds e (b) baixar a val loss rumo ao nível da seed 43. Variante única (as três mudanças juntas, sem ablação, decisão do responsável).

**Código/estado:** árvore de trabalho sobre `b916e67` (sem commit). `src/scripts/run_e044_resampled_training.py` (setup/config/train/evaluate/sanity/build); `tests/test_e044_resampled.py` (6 passam: zero-init dá centro = centro de entrada e não altera os outros parâmetros; pools disjuntos; reamostrador determinístico e restrito ao pool de treino; validação multi-subamostra determinística; `state_from_labels` = `group_state`). Mudança default-preservante: `GroupTransitionTransformer(..., zero_init_center=False)` em `nonlinear_pca.py`.

**Desenho.** Encoder, K-means (K=32), genes e pool-fonte E10.5 (5.000 células E9.5) idênticos ao E036 (verificado: estado de entrada difere de `E043/states/seed42.npz` em ≤1,5e-8). Pools por estágio (`setup_checks.json`): *local_test* = partição 3 do E029/E035 (E8.5 2.048 / E9.5 512); *val* = 2.000 células sorteadas (RNG 2129/2139) entre as que não estão em {treino antigo 1.024, val antiga 256, local_test}; *treino* = todas as demais (E8.5 12.739, E9.5 14.545; inclui as células de treino/val antigas). Cada época: nova subamostra de 1.024 células por estágio (sem reposição; `default_rng(seed+10000)`), `group_state` com o K-means fixo, 1 passo AdamW (lr 1e-3, wd 1e-4, dropout 0,05, arquitetura small), `center_delta` inicializado em zero. Val loss = média de `state_loss` em R=10 pares fixos de subamostras de 256 células (RNG 2044, iguais para todas as seeds); usada para early stopping (250 ép., pac. 25) e ranking. Os 24 checkpoints antigos (E035/E040/E043) foram reavaliados com a mesma métrica (sem retreino). Estados E10.5 antigos reproduzidos a ≤1,5e-4 dos npz do E043. Sanidade: estado da seed 42 antiga regenera o arquivo E036 bit a bit (SHA `481f0dae…`).

**Resultado pré-registrado (250 épocas, paciência 25).** Val loss na mesma métrica de 10 subamostras:

| | média | mediana | sd | mín | IQR |
|---|---|---|---|---|---|
| antigos (24 ckpts E043) | 0,002772 | 0,002757 | 0,000161 | 0,002507 | 0,000213 |
| novos (24, 250/25) | 0,001777 | 0,001870 | 0,000271 | 0,001240 | 0,000319 |
| novos suplemento (500/100) | 0,000931 | 0,000927 | 0,000020 | 0,000891 | 0,000028 |

Dispersão entre seeds dos estados E10.5 previstos (24 seeds por conjunto):

| | RMS par-a-par dos centros | L1 par-a-par das proporções | dist. média ao consenso (centros RMS / L1 prop.) |
|---|---|---|---|
| antigos | 0,525 | 0,152 | 0,363 / 0,105 |
| novos 250/25 | 0,130 | 0,374 | 0,088 / 0,261 |
| novos 500/100 | 0,043 | 0,076 | 0,030 / 0,053 |

Consenso antigo vs consenso novo: centros RMS 0,113 (250) / 0,111 (500); L1 prop. 0,237 / 0,142.

**Critérios pré-registrados (todos exigidos):** (1) sd novo < sd antigo: **FALHOU** (2,71e-4 vs 1,61e-4); (2) dispersão par-a-par de centros novo < antigo: atendido (0,130 < 0,525); (3) mediana nova ≤ 0,0055: atendido (0,00187). **Resultado: NÃO atendido.** Causa do (1): bimodalidade — 18 de 24 seeds param na época 18–25 (platô perto de copy-last, paciência 25 se esgota), val ≈ 0,0019; 6 seeds escapam e chegam a 0,0012–0,0014 batendo no teto (best_epoch 248–249). Teto: 6/24 (não "a maioria"), logo a contingência pré-registrada de 500 épocas não foi acionada.

**Suplemento post hoc (NÃO pré-registrado; 500 épocas, paciência 100).** Rodado por ser barato, dado o platô. As 24 seeds batem no teto (best_epoch ≥ 476; ainda melhorando), val 0,00089–0,00097, sd 2,0e-5, dispersão de centros 0,043; os três critérios seriam atendidos (sd 2,0e-5 < 1,6e-4; 0,043 < 0,525; 0,00093 ≤ 0,0055), mas isso é leitura post hoc e o treino não convergiu. Para esse suplemento, proporções passam a concordar mais (L1 0,076 vs 0,152 antigo).

**Antigas seeds sob a nova métrica vs LB.**

| seed | LB | val original (1 subamostra) | val nova (10 subamostras) | posto novo em 24 antigos |
|---|---|---|---|---|
| 43 | 54,38 | 0,004889 | 0,002679 | 8 |
| 53 | 53,4 | 0,004718 | 0,002801 | 16 |
| 42 | 51,04 | 0,006130 | 0,002545 | 2 |
| 45 | 51,0 | 0,007368 | 0,002637 | 6 |
| 44 | 49,1 | 0,009119 | 0,002811 | 17 |

Spearman(LB, −val): 0,90 com a val original → **0,20** com a nova métrica (n=5). A faixa da val loss antiga colapsa (0,0025–0,0030, sd 1,6e-4) sob 10 subamostras: a ordenação antiga, que correlacionava com o LB, não se reproduz — o sinal "val loss ordena o LB" do E043 era, ao menos em parte, específico da subamostra única (ou o LB depende de algo que a val E8.5→E9.5 não mede). Spearman val vs distância ao consenso na nova métrica: antigos 0,56 (era 0,94 com a val original), novos 0,82 (250) / 0,39 (500).

**Arquivos E10.5 (1.500×32.285, γ=1, validados por `validate_task1_output`; critérios gerais: NÃO atendidos para os da execução pré-registrada).**

| arquivo | seed | val nova | SHA-256 | critérios |
|---|---|---|---|---|
| N1 `files/N1_seed48/…` | 48 | 0,001240 | 00e313a1774202858f61e9bf77ddb299414c04518b56cce8c223d485e19e6759 | não atendidos |
| N2 `files/N2_seed63/…` | 63 | 0,001343 | ac7319a108a7a4ce907599983393211bd15df9dc11bd7b10a0eb38589411a398 | não atendidos |
| S1 `files/N1_seed55_500/…` | 55 | 0,000891 | 82806a7de12bfad63bf9fd1f3d0f8916282a6059c4be3c5730229d4b875c0fb6 | atendidos (post hoc) |
| S2 `files/N2_seed52_500/…` | 52 | 0,000900 | fd0f2abd63f644f9d4636efb03c3d1e8af6c13ab8a1d450f21b7287e22a9d322 | atendidos (post hoc) |

Caminhos: `outputs/population_transformer/E044/files/<nome>/e10_5_small_zero_0.1_1500.h5ad`; `manifest.json`, `manifest_500.json`.

**Limitações.** Sem ablação (não se sabe qual das três mudanças atua); a val loss mede a transição E8.5→E9.5 e não o E10.5, e a nova métrica não reproduz a ordem do LB nas 5 seeds antigas; early stopping com paciência 25 pára cedo em platô na maioria das seeds; o suplemento 500 não convergiu; o estado de entrada E10.5 (5.000 células) difere em tamanho das entradas de treino (1.024); modelos novos podem estar muito próximos de copy-last + deslocamento médio (consenso novo dista só 0,11 do antigo), o que o LB dirá. Custos: setup 1 min, treino 24 seeds 55 s (250) / ≈4 min (500), pico ≈1,6 GB RSS (cache latentes lidos por coluna dos 512 genes, sem matriz densa completa); E044 ocupa ≈340 MB. **Status:** aguardando leaderboard.

**Leaderboard E10.5 do E044 (2026-10-19, informado pelo responsável).**

| Arquivo | Treino | Val loss (10 subamostras) | Total | DE | Direção | MMD | Variograma |
|---|---|---|---|---|---|---|---|
| N1_seed55_500 | 500 ép./pac. 100 | 0,000891 | 47,1 | 42,3 | 52,1 | 49,4 | 43,4 |
| N2_seed52_500 | 500 ép./pac. 100 | 0,000900 | 48,0 | 44,1 | 52,9 | 50,0 | 43,6 |
| N1_seed48 | 250 ép./pac. 25 | 0,001240 | 45,0 | 38,6 | 50,1 | 47,0 | 43,3 |
| *ref.* seed43 (E040) | antigo | 0,002679 | 54,38 | 49,8 | 58,2 | 60,2 | 46,6 |
| *ref.* E036 (seed42) | antigo | 0,002545 | 51,04 | 45,5 | 54,7 | 56,2 | 45,5 |

**Conclusão.**

- A convergência entre seeds se confirma no LB (seeds 55 e 52 de 500 épocas: 47,1 e 48,0), mas para uma solução **pior** que a média dos checkpoints antigos e que o copy_last.
- Ajustar melhor a transição E8.5→E9.5 (val loss 3× menor) piora a extrapolação E9.5→E10.5 em todos os componentes. É o mesmo padrão de E028 (mais capacidade piora): o early stopping precoce do treino antigo funcionava como regularização em direção ao copy_last.
- Junto com a reavaliação das seeds antigas (Spearman val loss × LB caiu de 0,90 para 0,20 com a métrica robusta), isto **invalida a regra "menor val loss" adotada no E043**: nenhuma validação sobre E8.5→E9.5 mede a qualidade da extrapolação para E10.5. O 0,90 anterior é provavelmente acaso de uma subamostra (n=5).
- **Decisão.** Abandonar o treino reamostrado/longo. Melhor resultado segue seed43 (54,38). O único seletor confiável de checkpoint para E10.5 é o leaderboard (variar parâmetros e escolher pelo score é permitido pelas regras).

### E045 — Loss de direção no espaço gênico (base E036/E043)

**Hipótese (de `docs/NEXT_STEPS.md`).** A `state_loss` mede o deslocamento dos centros no espaço PCA32, onde cada coordenada pesa igual, mas o avaliador trabalha nos genes. Somar um termo de direção nos 32.285 genes deve alinhar os deslocamentos previstos com os genes que realmente mudam e melhorar DE/direção no E10.5. Critério pré-declarado: média do LB das seeds 42, 43, 44, 45, 53 com a loss nova vs. antiga (51,8).

**Implementação (código no estado b916e67 + diff não versionado).**

- `src/approaches/population_transformer/gene_space_loss.py`: `group_pseudobulk_delta` (média de expressão por grupo K-means em E9.5 − em E8.5, só grupos presentes nos dois estágios; sem pareamento celular), `group_weights` (proporção E9.5 dos grupos presentes, renormalizada) e `gene_direction_loss` = Σ_k w_k (1 − cos(Δz_k W, Δg_k)), com W = linhas do decoder linear (`encoder.decoder_[:-1]`, 32 × 32.285; o intercepto cancela no delta; o ReLU do decoder é ignorado).
- `src/scripts/run_e029_grouped_official.py`: `--gene-direction-weight λ` (padrão 0). Loss de treino = `state_loss + λ·gene`; early stopping/checkpoint continuam usando só a `state_loss` da validação (decisão do responsável em 2026-10-19; a sondagem abaixo usou a soma). Com λ>0 o histórico registra `*_state_loss`, `*_gene_loss` e `validation_total_loss`. Com λ=0 nenhum cálculo novo é executado.
- Testes: `tests/test_gene_space_loss.py` (4 testes: deltas por grupo e grupos ausentes, pesos, invariância de escala / oposto = 2, grupos com peso 0 ignorados, gradiente finito).

**Sanidade (aprovada).** λ=0, seed de modelo 43: mesma época (242), mesma val loss (0,004889453), state_dict e histórico idênticos ao `E040/train_modelseed43`.

**Sondagem de escala (diagnóstico, não seleção; `outputs/population_transformer/E045/probe/`).**

| Execução | Época | state treino | gene treino | state val | gene val |
|---|---|---|---|---|---|
| λ≈0 (1e-9), seed 42, época 0 | 0 | 0,996 | 1,002 | 0,903 | 0,993 |
| λ≈0 (1e-9), seed 42, fim | 249 | 0,00619 | 0,828 | 0,00630 | 0,835 |
| λ≈0 (1e-9), seed 43, fim | 249 | 0,00517 | 0,785 | 0,00502 | 0,811 |
| λ=0,01, seed 42 (checkpoint) | 145 | 0,00872 | 0,706 | 0,00872 | 0,766 |
| λ=0,1, seed 42 (checkpoint) | 245 | 0,00860 | 0,501 | 0,01131 | 0,743 |
| λ=1, seed 42 (checkpoint) | 200 | 0,02475 | 0,447 | 0,03045 | 0,731 |

Tetos (`src/scripts/diagnose_e045_gene_ceiling.py`, `probe/ceiling.txt`): delta latente oráculo decodificado 1−cos = 0,445 (treino, 30 grupos, ~30 células/grupo) e 0,654 (validação, 24 grupos, ~7 células/grupo); melhor possível no espaço gerado por W: 0,420 / 0,628; concordância entre metades do treino dos deltas reais 0,766 (ruído amostral alto).

**Leitura.** Os modelos antigos quase não se alinham aos deltas gênicos reais por grupo (cos ≈ 0,17–0,21), embora a loss latente caia 160×. O termo novo tem espaço para melhorar, mas troca por pior ajuste latente; com λ=1 o treino atinge o teto in-sample (sobreajuste ao ruído dos grupos) e a val state sobe 5×. Os dois termos valem ≈1 na inicialização, mas no fim a `state_loss` é ~100× menor que o termo gênico.

**Decisão do responsável (2026-10-19, antes do treino).** λ = 0,01 (regra: razão state/gene no fim do treino antigo da seed 42, 0,0062/0,83 ≈ 0,0075, arredondada); checkpoint pela menor `state_loss` de validação. Pré-registro em `outputs/population_transformer/E045/config.json`.

**Execução.** `uv run python -m src.scripts.run_e045_gene_direction_loss {config,train,build}` (treino 94 s, 3 em paralelo; build 201 s). Geração idêntica ao E043: `run_e031_selective_activation`, β 0,10, γ 1, 1.500 células, pool 5.000, seed de dados/geração 42.

| Seed | Época | state val nova | state val antiga | gene val nova (1−cos) | gene treino nova | Zeros novo / antigo | \|Δpseudobulk\| vs antigo | LB antigo |
|---|---|---|---|---|---|---|---|---|
| 42 | 245 | 0,00697 | 0,00613 | 0,753 | 0,635 | 0,721 / 0,731 | 0,0079 | 51,04 |
| 43 | 239 | 0,00572 | 0,00489 | 0,755 | 0,664 | 0,726 / 0,731 | 0,0106 | 54,38 |
| 44 | 243 | 0,00989 | 0,00912 | 0,761 | 0,658 | 0,725 / 0,720 | 0,0079 | 49,1 |
| 45 | 247 | 0,00829 | 0,00737 | 0,755 | 0,620 | 0,727 / 0,737 | 0,0101 | 51,0 |
| 53 | 192 | 0,00542 | 0,00472 | 0,763 | 0,656 | 0,729 / 0,742 | 0,0090 | 53,4 |

Referência antiga de gene val (sondagem λ≈0): seed 42 0,835, seed 43 0,811. A `state_loss` de validação piora 11–17% em todas as seeds; o 1−cos gênico de validação cai ~0,06–0,08. A ordem das seeds pela state val se mantém (53 < 43 < 42 < 45 < 44).

Arquivos (contrato Task 1 aprovado: 1.500 × 32.285, float32, finitos, ≥ 0): `outputs/population_transformer/E045/files/seed{42,43,44,45,53}/e10_5_small_zero_0.1_1500.h5ad`; SHA-256 em `E045/manifest.json`.

**Métricas locais (diagnóstico, não seleção; E039: não preveem o LB).** veckit T1, seed 0, 512 células, E8.5→E9.5 com referência/alvo do E035 (`run_e045_gene_direction_loss local`, `E045/diagnostics_local.json`). Antigas das seeds 42–45 vêm de `E040/diagnostics_local.json`; a seed 53 antiga foi pontuada agora pela primeira vez (`E045/local/old_seed53`).

| Métrica (média de 5 seeds) | Antiga | Nova | Seeds em que melhora |
|---|---|---|---|
| de_score ↑ | 0,4194 | 0,4387 | 3/5 |
| de_direction ↑ | 0,4158 | 0,4095 | 3/5 |
| mmd_u ↓ | 0,0191 | 0,0191 | 3/5 |
| energy_distance ↓ | 0,2748 | 0,4345 | 0/5 |
| variogram ↓ | 0,00090 | 0,00102 | 0/5 |
| pb_rel_err ↓ | 0,0851 | 0,0976 | 0/5 |
| composition_JSD ↓ | 0,0184 | 0,0179 | 3/5 |

Leitura: DE, direção, MMD e composição ficam praticamente iguais (mudanças dentro da variação entre seeds); energy distance, variograma e erro de pseudobulk pioram em todas as seeds, coerente com a piora da `state_loss`. Localmente, o termo gênico não melhorou a direção, que era o objetivo.

**Critério (pré-registrado).** Média do total do LB dos 5 arquivos novos vs. 51,8 (mesmas seeds, loss antiga); comparação pareada por seed. **Status:** aguardando leaderboard.

**Leaderboard E10.5 (2026-10-19, informado pelo responsável).** Só a seed 43 foi submetida (melhor seed antiga), para economizar submissões.

| Arquivo | Total | DE | Direção | MMD | Variograma |
|---|---|---|---|---|---|
| E045 seed43 (λ=0,01) | **52,1** | 49,1 | 54,3 | 59,9 | 41,4 |
| *ref.* seed43 antiga (E040) | 54,38 | 49,8 | 58,2 | 60,2 | 46,6 |
| Δ | −2,3 | −0,7 | −3,9 | −0,3 | −5,2 |

**Conclusão.** A loss gênica piorou os quatro componentes no par seed 43. A maior perda foi na direção (−3,9), justamente o alvo do termo, e no variograma (−5,2), o que é coerente com a piora local do variograma nas 5 seeds. Continua acima do copy_last (50) e da média antiga (51,8), mas o critério pré-registrado era pareado e o único par disponível é claramente negativo. Hipótese provável: o termo aprende ruído amostral dos deltas por grupo (concordância entre metades 1−cos ≈ 0,77) e desvia os centros do que extrapola bem. n=1 par: não exclui efeito de checkpoint, mas não justifica gastar as outras 4 submissões.

**Decisão.** Encerrar o E045 como negativo, sem submeter as seeds 42/44/45/53. Manter `--gene-direction-weight` no código (padrão 0, bit a bit idêntico). O melhor resultado continua sendo a seed43 antiga (54,38).

### E046 — Calibração do score local (escala do LB e ruído)

**Hipóteses (pré-registradas em `outputs/analysis/E046/config.json`, antes de qualquer pontuação).** H1: o total local na escala do LB tem ICC entre checkpoints >= 0,5 (medida única). H2: a média sobre R alvos x G seeds de geração tem Spearman >= 0,7 com o total do LB (n = 8). H3: a média de réplicas melhora o Spearman frente ao protocolo de alvo único. Critério: "utilizável" se ICC(total) >= 0,5 E Spearman(total) >= 0,7; "só com réplicas" se a confiabilidade da média >= 0,5 e Spearman >= 0,7, mas ICC único < 0,5; caso contrário NEGATIVO.

**Código/estado:** árvore de trabalho sobre `b916e67` (sem commit). `src/scripts/run_e046_local_calibration.py` (config/targets/generate/score/analyze, retomável); flag opt-in `--generation-seed` em `run_e031_selective_activation.py` (semente só da amostragem/decodificação; padrão = `--seed`); testes `tests/test_e046_calibration.py` e `tests/test_e046_generation_seed.py` (6 passam). Nenhuma parte do código veio do opencode/DeepSeek.

**Sanidade da flag.** Sem a flag, a saída local do checkpoint seed 53 tem SHA-256 `09174498...c8033c7`, idêntico ao arquivo existente `E045/local/old_seed53/small_zero_0.1.h5ad`; com `--generation-seed 42` também (teste automático); com 43 muda (`a273c9cb...`).

**Passo 1 — mapeamento (achado oficial, não suposição).** virtualembryo.ai/challenge/evaluation?task=1&section=scoring (lido em 2026-10-19): skill = min(d_floor / (d_floor + d(m)), 1), nota = 100 x (0,25 DES + 0,25 DCS + 0,30 MMD + 0,20 CSS); piso (copy_last) = 50, teto = 100. Âncoras oficiais (alvos de validação ocultos): DES teto 0,8464 (piso 0); DCS teto 0,7901 (piso 0); MMD piso 0,08359/teto 0,00406; CSS piso 0,005219/teto 0,000158. **Suposição local:** DE e direção usam os tetos oficiais (piso copy_last = 0 localmente, confirmado); para MMD (`mmd_u`) e variograma o piso é o copy_last do mesmo alvo e o teto mantém a razão teto/piso oficial (0,0486 e 0,0303). Sanidade: copy_last local = 50,0. Os totais locais ficam em 58-69 (alvo local é mais fácil, como já se sabia).

**Passo 2 — desenho.** Alvos: o do E035 (alvo 0, conferido bit a bit com `read_partition`) + 7 amostras disjuntas de 512 células E9.5 fora da partição de 1.792 células (rng 46001, `celltype` preservado; disjunção verificada). Referência fixa (primeiras 512 do pool E8.5). Geração local 512 células, seeds de geração 42/101/102 (modelo/encoder/K-means em 42). 13 pontos: s42, s43, s44, s45, s53, três E044 (seed55_500, seed52_500, seed48; geração a partir do checkpoint, conferida contra os `states/*.npz` usados nos arquivos submetidos, diferença máxima 1,3e-7) e cinco E045 (sem LB). 320 pontuações (8 alvos x (39 + copy_last)), ~35 s cada com 2 processos. Modelo de variância: efeitos aleatórios cruzados checkpoint x alvo x geração (EMS, negativos truncados em 0).

**Comandos.** `uv run python -m src.scripts.run_e046_local_calibration {config,targets,generate}`; `score --shard 0/2` e `--shard 1/2` em paralelo; `analyze`. Artefatos: `outputs/analysis/E046/{config.json,results.json,scores_shard*.jsonl,commands.jsonl,targets/,gen/}` (2 GB, não versionar).

**Resultados — variância e ICC (13 checkpoints).**

| Métrica (escala LB) | ICC única | Confiab. R=8,G=3 | dp entre ckpts | dif. típica | R p/ separar dif. típica (G=1 / G=3) |
|---|---|---|---|---|---|
| DE | 0,77 | 0,95 | 3,52 | 3,87 | 4 / 1 |
| Direção | 0,89 | 0,97 | 1,89 | 1,55 | 5 / 1 |
| MMD | 0,91 | 0,98 | 5,02 | 3,88 | 2 / 1 |
| Variograma | 0,91 | 0,98 | 3,90 | 4,04 | 1 / 1 |
| **Total** | **0,88** | **0,97** | 2,83 | 2,00 | 7 / 2 |

Para total: 83% da variância é entre checkpoints, 6% alvo (comum a todos, não afeta ranking), 5% checkpoint x alvo, 4,5% checkpoint x geração, ~1% resíduo. Para a diferença típica (2,0 pontos, IC unilateral 95%): G=1 exige R=7 alvos, G=3 exige R=2. Para metade dela (1,0 ponto) só G=10 com R=6 funciona (o ruído checkpoint x geração impõe um piso). **Sensibilidade sem os 3 E044** (10 checkpoints; alvos novos são in-sample para o E044): ICC total 0,74, confiabilidade 0,93; ou seja, a dispersão entre checkpoints inflada pelo E044 explica parte do ICC alto, mas não todo.

**Resultados — Spearman local x LB (n = 8; IC95 bootstrap sobre checkpoints; p de permutação).**

| Protocolo | DE | Direção | MMD | Variograma | Total |
|---|---|---|---|---|---|
| Atual (alvo 0, geração 42) | -0,29 | -0,21 | 0,54 | -0,19 | **0,02** [-1,00; 0,82], p 0,98 |
| Média de 3 gerações (alvo 0) | -0,24 | -0,29 | 0,55 | -0,21 | 0,10 |
| Média de 8 alvos (geração 42) | -0,24 | -0,24 | 0,56 | -0,26 | 0,05 |
| **Média 8 alvos x 3 gerações** | -0,26 | -0,26 | 0,51 | -0,29 | **0,02** [-1,00; 0,82], p 0,98 |

Todos os ICs cobrem [-0,8; +0,6] ou mais (n = 8, muito baixo poder). Post hoc: nos 5 checkpoints com LB fora do E044, Spearman do total local x LB = **-1,0** (n = 5, não inferencial). Total local médio: s43 (melhor LB, 54,4) = 64,4 (pior local); s42 = 67,9; s44 (LB 49,1) = 68,6; E044 seed48 (LB 45,0) = 58,3.

**Conclusão.** NEGATIVO pelo critério pré-registrado: ICC (0,88) passa, Spearman (0,02) falha. O score local não é ruidoso; é **preciso mas mede outra coisa**: ajuste à transição E8.5→E9.5 do treino (E044: melhor ajuste, pior E10.5). Réplicas não corrigem isso (H3 refutada), apenas reduziriam um ruído que já é pequeno (G=3, R=2 bastam para diferenças de ~2 pontos). O mapeamento oficial pode, no entanto, ser reutilizado.

**Limitações.** n = 8 com LB; alvos novos são in-sample para os 3 E044; a escala local usa piso por alvo e teto por razão (suposição); alvos E9.5 não são extrapolação; ICC depende da dispersão dos 13 checkpoints escolhidos (inclui outliers E044).

**Decisão.** Não selecionar checkpoint pelo score local, mesmo com réplicas. Próximo: passo 3, backtest de extrapolação na série D003-D011 (ver `docs/NEXT_STEPS.md`). O item antigo "E046 — penalidade de magnitude" foi renumerado E047.

### E048 — Viabilidade do backtest de extrapolação na série `_ex`

**Data:** 2026-10-19. **Análise sem treino**, executada por agente Haiku a pedido do responsável e conferida pelo agente principal (plataforma 0,2051, oficial 0,0056, continuidade da janela 5 r = −0,008 reproduzidos de forma independente). Script `src/scripts/audit_e048_ex_series.py` (seed 0); saídas `outputs/analysis/E048/feasibility/{summary.json,README.md}`.

**Hipótese.** Treinar em A→B, aplicar em B e pontuar contra C na série D004–D011 reproduz a estrutura do LB (extrapolação de um passo) e pode julgar métodos localmente.

**Resultados.**
- Formato compatível: 32.285 genes na ordem oficial, `log1p(CP10k)` exato (soma expm1 = 10.000). E6.5 tem 4 células e E6.75 158: inutilizáveis.
- **Plataforma:** 1−r de pseudobulk entre E8.5_ex e o E8.5 oficial = 0,205, 37× a mudança oficial E8.5→E9.5 (0,0056). Restringir o oficial a rótulos cardíacos/faríngeos mantém 0,204. Genes de alta detecção diferem (por exemplo mt-Atp6 em 99,9% das células oficiais e 0,2% das `_ex`), o que indica processamento distinto.
- **Tempo:** a distância cresce com o intervalo (Spearman 0,91, 28 pares). Um passo de 0,25 dia `_ex` (0,0074) já é maior que o passo de 1 dia oficial; a escala não é proporcional.
- **Continuidade:** r(Δ1, Δ2) por janela −0,60 / +0,08 / −0,17 / −0,46 / −0,01. Em nenhuma janela B + Δ1 ou B + 0,5·Δ1 fica mais perto de C que copy_last nas duas métricas (L2 e 1−r).
- **Composição:** troca forte de linhagens entre estágios (TV até 0,56); só 1–2 tipos com ≥ 20 células nas três etapas.
- **Tamanho:** nenhuma janela comporta 1.024/256/512; seria preciso reduzir para ~60/15/25% do menor estágio.

**Conclusão.** No LB, os modelos que seguem a tendência E8.5→E9.5 ganham direção (54–58 > 50), ou seja, a continuidade vale no alvo oficial. Na série `_ex` ela é nula ou negativa. Um backtest ali premiaria o oposto do que o LB premia, além de estar em outra plataforma e outro tecido. A primeira versão do critério temporal comparava contra a distância entre plataformas e foi corrigida para o piso de ruído; o veredito não muda.

**Decisão.** Não montar o backtest com `_ex`. Com E046 (local in-sample não prediz o LB) e E048, não há juiz local de extrapolação disponível só com dados permitidos; o leaderboard E10.5 é o único seletor.

## Errata e decisões de 2026-10-15

**E034 — candidata de 2.500 células existe e checkpoint difere de E035.** Investigação somente leitura constatou que `outputs/population_transformer/E034/final_pca32_k32_seed42_n2500/e10_5_e034_small_pca32_k32_beta0.2_2500.h5ad` foi gerado em 2026-09-29 08:33 por um comando ad hoc não versionado (schema de `generation.json` não escrito por nenhum script em `src/`), a partir de `E034/pca32_k32_seed42_n512/small_checkpoint.pt` (época 247, val 0,006229; seed 42, beta 0,20, pool 5.000, 73,65% zeros). O registro original "candidata final ainda não gerada" está desatualizado. Esse checkpoint é um treino distinto do E029/E032/E035 (época 246, val 0,006130; reproduzido exatamente por E035), embora entradas, seeds, beta e alvo/referência locais sejam idênticos; o treino E034 usou `run_e033_ex_grid.py --official-only`, possivelmente antes do commit b916e67 (não verificado). Leaderboard informado na apresentação: E034 47,3 contra E035 50,62 — a variação entre treinos equivalentes (~3 pontos) excede o ganho total sobre copy_last (+1,0). Seed do scorer E034 não registrada (provavelmente 0, não confirmado). Somente 2 dos 9 pontos da grade E034 existem em `outputs/`.

**D-ENC-001 — encoder efetivo.** E028–E038 usam `ApproximateKernelPCA` (Nyström-RBF 256 landmarks + PCA 32D, 512 genes), não scGPT; a troca não tinha registro (E027 a rejeitou). O responsável formalizou: Nyström+PCA é o encoder do pipeline de submissão; scGPT (M001) fica como histórico/ablação e fora de submissão sem nova decisão. Ver `docs/ARCHITECTURE.md` §2.0.

**Planejamento.** E040 (varredura γ + ruído entre checkpoints) foi desenhado e adiado pelo responsável; ver `docs/NEXT_STEPS.md`.

### E049 — Geração em três classes por entrada e regressão por correlação (base seed43 β=0,01)

**Hipótese (proposta do responsável, 2026-10-20).** O variograma oficial sorteia pares de genes uniformemente entre os 32.285 (≈97% dos pares não tocam os 512 genes do encoder), e hoje toda entrada expressa fora dos 512 recebe integralmente a mudança decodificada de posto 32. Copiar a âncora nessas entradas, ou ajustá-las por regressão sobre os genes mais correlacionados dos 512 (preservando a relação gene–gene medida em E8.5/E9.5), deve melhorar o variograma sem perder DE/direção.

**Regra por entrada (célula × gene):** (1) gene nos 512: âncora + mudança decodificada, β=0,01 nos zeros suportados (inalterado); (2) fora dos 512 e âncora = 0: `beta` (atual) ou `copy` (0); (3) fora dos 512 e âncora > 0: `decoder` (atual), `copy` (âncora) ou `correlation` = max(âncora + Δ₅₁₂ · W_g, 0), com W_g = ridge sobre os k=10 genes dos 512 de maior |Pearson|, ajustada só nas células de treino E8.5+E9.5 em que g > 0 (mín. 20), multiplicada por clip(R² de validação, 0, 1).

**Braços (checkpoint `E040/train_modelseed43`, γ=1, β=0,01, seed 42, 1.500 células, pool 5.000):**

| Braço | zeros fora dos 512 | expressos fora dos 512 |
|---|---|---|
| A0 | beta | decoder (= seed43 β0,01, LB 55,21; deve reproduzir bit a bit) |
| A1 | beta | copy |
| A2 | beta | correlation |
| A3 | copy | correlation |

**Verificações e gates declarados antes da execução.** Sanidade: A0 idêntico ao arquivo `E040/seed43_g1_beta0.01` (SHA-256). Diagnósticos: distribuição do R² de validação; estabilidade das inclinações ajustadas só em E8.5 vs só em E9.5 (correlação e concordância de sinal); preservação da correlação gene–top-k na saída vs E9.5 treino (mediana |Δcorr|). Local (E8.5→E9.5, mesma configuração do teste de β; usado só para sinal com checkpoint fixo): A2 é candidata a submissão se variograma local < A0 e DE e direção locais ≥ 95% de A0. A1 serve de controle; A3 isola o efeito dos zeros. Contrato: 1.500 × 32.285, ordem oficial, float32, finito, ≥ 0, células únicas. Decisão final de submissão pelo responsável; o LB decide.

**Código/estado:** árvore de trabalho sobre `b916e67` (sem commit). Implementação delegada a subagente Sonnet e revisada pelo agente principal (exploração do fluxo via opencode/DeepSeek, somente leitura de código). Módulo novo `src/approaches/population_transformer/gene_correlation_decoder.py` (`fit_correlation_slopes[_full]`, `correlation_preservation`); `decode_three_class` em `nonlinear_pca.py`; `generate_zero_weighted(..., three_class=None)` em `run_e029_grouped_official.py`; flags `--nonhvg-zero-mode`, `--nonhvg-expressed-mode`, `--corr-k`, `--corr-ridge`, `--corr-min-cells` em `run_e031_selective_activation.py` (defaults = caminho antigo). Testes `tests/test_e049_three_class.py` + E043/E046: 9 passam (defaults ≡ regra atual bit a bit; copy preserva âncora; g=2A → coef≈2, R²>0,99; gene independente → coef≈0; float32/finito/≥0).

**Comandos:** `outputs/population_transformer/E049/run_local.sh` (4 braços, `run_e031_selective_activation` local com checkpoint `E040/train_modelseed43`, `--zero-change-scales 0.01 --magnitude-gamma 1.0 --latent-dim 32 --groups 32 --seed 42 --threads 4`) e `uv run --no-sync python outputs/population_transformer/E049/score_local.py` (veckit T1, seed 0, alvo/referência E035 train, 512 células). Resultados em `outputs/population_transformer/E049/scores_local.json` e `local/*/metrics.json`.

**Ajuste de W (dados reais):** 31.773 genes fora dos 512; 14.288 ajustados (≥20 células expressas); R² de validação q05/q25/q50/q75/q95 = −0,746/−0,003/0,066/0,145/0,306; 7.995 genes com R²>0,05 e 1.969 com R²>0,2; estabilidade só E8.5 × só E9.5 (7.579 genes) correlação dos coeficientes 0,416, concordância de sinal 0,670; 102.535 entradas não nulas em W; 47 s, pico 2,3 GB.

**Sanidade:** A0 idêntico (np.array_equal) a `E040/local/seed43_g1_beta0.01/small_zero_0.01.h5ad`. Todos os braços 512 células únicas, contrato válido.

| Braço | DE ↑ | direção ↑ | MMD ↓ | variograma ↓ | energia ↓ | zeros |
|---|---|---|---|---|---|---|
| A0 beta/decoder | 0,371 | **0,382** | **0,02129** | **0,000975** | **0,388** | 0,738 |
| A1 beta/copy | 0,371 | 0,325 | 0,02304 | 0,001049 | 0,414 | 0,738 |
| A2 beta/correlation | 0,371 | 0,328 | 0,02273 | 0,001038 | 0,405 | 0,738 |
| A3 copy/correlation | 0,371 | 0,322 | 0,02272 | 0,001156 | 0,406 | 0,881 |

Preservação de correlação gene–top-k vs E9.5 treino (500 genes com R²>0,05, mediana |Δcorr|): decoder 0,0528; correlation 0,0532 (beta) / 0,0533 (zcopy) — sem diferença.

**Conclusão:** hipótese rejeitada localmente. Remover a mudança decodificada nas entradas expressas fora dos 512 (A1) piora variograma (+7,6%), direção (−15%) e MMD (+8%); a regressão por correlação (A2) recupera só uma fração mínima disso (variograma +6,5% vs A0, direção 86% de A0) e não altera a preservação de correlação. Logo, a mudança de posto 32 do decoder nesses genes carrega sinal útil, inclusive para a covariação; o R² baixo (mediana 0,066) e instável entre estágios explica por que a regressão gene a gene fica perto da cópia. A3 confirma de novo que zerar as ativações fora dos 512 piora o variograma (como β=0 no E040). Ressalva: local só orienta sinal com checkpoint fixo (n=2 confirmações no E040); não houve submissão.

**Decisão:** pelo gate pré-registrado, A2 não é candidata e nenhum E10.5 foi gerado. Melhor segue seed43 β=0,01 (55,21). Código mantido (defaults inalterados) para eventual reuso.

### E050 — Análise da correlação gene–gene entre estágios e na predição (sem alterar o gerador)

**Pergunta (responsável, 2026-10-20):** a correlação dos genes fora dos 512 com os 512 do encoder corresponde entre E8.5 e E9.5? Onde a predição atual (A0 = seed43 β=0,01) a preserva ou quebra? Somente análise; qualquer ajuste manual decorrente será um experimento novo e pré-registrado.

**Medidas declaradas:** por gene (≥20 células expressas em cada estágio): Pearson do vetor de correlações com os 512 entre E8.5 e E9.5; Jaccard dos top-10 parceiros; concordância de sinal nas correlações |r|>0,2. O mesmo dentro de cada grupo K-means com ≥30 células em ambos os estágios (correlação intra-grupo). Na predição: o mesmo vetor na saída local A0 vs alvo real E9.5 (E035 train target), e classificação dos genes em estável-e-preservado / estável-e-quebrado / instável. Estratificar por expressão média e pelo R² do E049.

**Código/comandos:** `src/scripts/analyze_e050_gene_correlation.py` (Sonnet, revisado) e `tests/test_e050_correlation.py` (2 passam). `uv run --no-sync python -m src.scripts.analyze_e050_gene_correlation` (A0) e, como controles adicionados pelo agente principal após ver o resultado, o mesmo com `--pred` = copy_last (`E035/.../train/reference.h5ad`, células E8.5 reais), β=0,1, β=0, A1 (E049) e decoder cru, saídas em `outputs/population_transformer/E050/{analysis.json,per_gene.csv,controls/*}`. Seeds 42/43; 60 s; 2,3 GB.

**Resultados:** 12.219 genes candidatos. stage_r (E8.5 vs E9.5, 1.024 células cada) q25/q50/q75 = 0,335/0,573/0,757; copy_r (E9.5 treino vs alvo E9.5 de 512) 0,322/0,576/0,777; Jaccard top-10 mediano 0,053; concordância de sinal (|r|>0,2) mediana 1,0. Intra-grupo (grupos ≥30 células): stage_r mediano 0,028; |r| médio 0,131 intra vs 0,052 global. Predição vs alvo (512 × 512 células), mediana de pred_r: copy_last 0,416; decoder cru 0,417; β=0 0,402; β=0,1 0,401; **A0 (β=0,01) 0,399**; A1 0,385. "Estável-quebrado" (stage_r ≥0,5, pred_r <0,5): A0 2.647; copy_last 2.436. Estratificação: o gap stage_r − pred_r aparece em todos os quintis de expressão e faixas de R².

**Leitura:** (1) a correlação gene–512 é tão estável entre E8.5 e E9.5 quanto entre duas amostras de E9.5 — mudança de estágio não é detectável acima do ruído amostral. (2) Ela é estrutura entre grupos: dentro dos grupos não se repete (0,028) e o |r| intra maior é o esperado por ruído com n≈30–100 (≈1/√n). (3) A queda de stage_r 0,57 para pred_r 0,40 é sobretudo tamanho de amostra (512 vs 512): células E8.5 reais sem modificação (copy_last) já ficam em 0,416. O gerador perde só ~0,017 frente ao copy_last; a maior parte das 2.647 "quebradas" ocorre também no copy_last. A ordem A1 < A0 repete o E049 (mudança do decoder ajuda). A leitura do subagente de que "dentro do grupo as correlações são mais fortes" foi corrigida: é ruído de amostra pequena.

**Decisão:** não há margem relevante para ajuste manual por correlação gene–gene; o déficit de variograma provavelmente está em níveis/marginais (|x_i − x_j|^0,5 depende de nível e fração de zeros, não só de correlação). Nenhuma mudança no gerador.

### E051 — Decomposição do erro de variograma (análise, sem alterar o gerador)

**Pergunta:** de onde vem o erro de variograma local de A0 (seed43 β=0,01)? Hipótese: níveis/marginais e fração de zeros, não a correlação (E050 mostrou correlação gene–gene quase intacta).

**Medidas declaradas:** replicar exatamente `common.core_metrics.variogram_score` (seed 0, 20.000 pares, p=0,5) e conferir igualdade com o scorer. Para cada par (i,j): d = va − vb. Decompor (1) a soma de d² por categoria de gene (nível de expressão média no alvo em quintis + "nunca expresso"; pertence ou não aos 512) do par; (2) va e vb em contribuições por tipo de entrada célula a célula (zero/zero, zero/expresso, expresso/expresso) e o d resultante de cada tipo; (3) sinal de d (predição com mais ou menos dispersão que o alvo). Contrafactual oráculo (só diagnóstico local, E9.5, nunca para E10.5): mapear por quantis a marginal de cada gene da predição para a marginal do alvo, preservando o posto das células, e recalcular o variograma; se cair perto de zero, o erro é de marginais. Controles: copy_last, β=0,1, β=0, A1.

**Código/comandos:** `src/scripts/analyze_e051_variogram.py` + `tests/test_e051_variogram.py` (Sonnet, revisado; 5 passam). `PYTHONPATH=.venv/lib/python3.11/site-packages:. uv run --no-sync python -m src.scripts.analyze_e051_variogram` (seed 0, 20.000 pares, p=0,5, igual ao `T1/metrics_v2.py`); saída `outputs/population_transformer/E051/analysis.json`. VS replicado = oficial (|Δ|<1e-12) nas 5 predições. Verificação independente pelo agente principal: A0 0,000975 e oráculo 0,0000613 reproduzidos; piso real adicionado: 512 células reais E9.5 de treino vs alvo = **0,000349**.

**Resultados:**

| predição | VS | oráculo de marginais | só fração de zeros (versão do subagente) |
|---|---|---|---|
| copy_last | 0,001341 | 0,000068 | 0,000388 |
| **A0 (β=0,01)** | **0,000975** | 0,000061 | 0,000818 |
| β=0,1 | 0,001041 | 0,000061 | 0,000718 |
| β=0 | 0,001057 | 0,000064 | 0,000535 |
| A1 | 0,001049 | 0,000060 | 0,000891 |

Tipos de entrada (fração de pares-célula; alvo 0,774 ambos zero / 0,210 um zero / 0,016 ambos >0): A0/β0,1/A1 0,548/0,381/0,071; β=0 0,783/0,202/0,015; copy_last 0,772/0,212/0,016. Em A0, d médio "um zero" −0,035 e "ambos >0" +0,032 (se compensam). Zeros por quintil de expressão (alvo vs A0): q2 0,983/0,800; q3 0,908/0,541; q4 0,729/0,388; q5 0,389/0,218; β=0 e copy_last acompanham o alvo. Valores não nulos de A0 em q1 têm média x^0,5 0,050 (alvo 0,753): ativações minúsculas. Categorias: pares com 0 genes dos 512 = 79–86% do VS; zero|q5 (gene nunca expresso no alvo × gene muito expresso) 25–29%, com d médio negativo em A0/β=0 e positivo em copy_last. Top pares (mesmos em todas): Gm35438–Tpm3-rs7, Arid3c–BC004004 (va 0,5–0,7 vs vb 0,1–0,2).

**Leitura:** (1) Trocar só as marginais por gene pelas do alvo, mantendo o posto das células da predição, leva o VS de 0,000975 a 0,000061 — abaixo até do piso de duas amostras reais (0,000349, porque o oráculo copia a amostra-alvo). A estrutura conjunta da predição é, portanto, suficiente; o erro reducível (~0,00063) é de marginais por gene, coerente com o E050. (2) O ganho de β=0,01 não vem de "zeros corretos": A0 tem bem menos zeros exatos que o alvo; as ativações minúsculas transformam pares "um zero" em "ambos >0" e funcionam como piso de ruído que compensa sub-dispersão em pares de genes pouco expressos. β=0 e copy_last acertam os zeros e têm VS pior, logo o erro deles está nos níveis dos valores expressos (genes que mudam de expressão entre estágios). (3) O contrafactual "só zeros" é uma definição do subagente e não deve ser interpretado com rigor. Ressalva: o oráculo usa o alvo, é limite otimista e não pode ser aplicado a E10.5.

**Decisão:** o alvo de melhoria do variograma é prever as marginais por gene (nível e forma) em E10.5, aplicadas por mapeamento de quantis com posto preservado. Próximo experimento a definir com o responsável; nenhuma mudança no gerador.

### E052 — Arquiteturas menores que o small (base seed43 β=0,01)

**Hipótese (pedido do responsável):** com o resto do pipeline do melhor LB (55,21: checkpoint small seed43, γ=1, β=0,01) fixo, Transformers menores que o small generalizam melhor para E10.5. E028/E029 já indicavam que aumentar o modelo piora; nunca se testou reduzir.

**Código/estado:** árvore de trabalho sobre `b916e67` (sem commit). Flag default-preservante `--small-architecture MODEL_DIM HEADS LAYERS` em `run_e029_grouped_official.py` e `run_e031_selective_activation.py` (sem ela, comportamento idêntico; o `metrics.json` do treino passa a reportar a arquitetura efetiva). Driver `src/scripts/run_e052_small_architectures.py` (sanity/train/summary/build/diagnose); teste `tests/test_e052_architecture.py` (3 passam, junto com `test_e040_gamma.py`). Código escrito por subagente Sonnet, revisado pelo agente principal.

**Desenho pré-registrado:** arquiteturas d32_h4_l2 (32/4/2), d64_h4_l1 (64/4/1), d32_h4_l1 (32/4/1), d16_h2_l1 (16/2/1); seeds de modelo 42–51 (dados, encoder Nyström/PCA32 e K-means em seed 42), treino idêntico ao E040 (250 épocas, paciência 25, dropout 0,05, lr 1e-3). Referência small: mesmas seeds de E035/E040/E043. Regra de escolha por arquitetura: menor val loss (apoiada por E043, Spearman 0,90; ressalva E044). Geração igual ao 55,21: β=0,01, γ=1, 1.500 células, pool 5.000, seed 42. Local E8.5→E9.5 só diagnóstico (E039/E046).

**Sanidade:** `--small-architecture 64 4 2` no checkpoint seed43 reproduz o arquivo 55,21 bit a bit (SHA-256 `b13b86e5…7daf17`; `E052/sanity.json`).

**Comandos:** `uv run --no-sync python -m src.scripts.run_e052_small_architectures {sanity,train --jobs 3,summary,build,diagnose}`. Tempos: treino 40 execuções 467 s; build 124 s; diagnose 198 s.

**Val loss por arquitetura (10 seeds; `E052/summary.json`):**

| arquitetura | parâmetros | mín | mediana | média | máx | melhor seed |
|---|---|---|---|---|---|---|
| small 64/4/2 (ref.) | 77.505 | 0,00489 | 0,0069 | 0,0072 | 0,0102 | 43 |
| d32_h4_l2 | 22.401 | 0,00452 | 0,0053 | 0,0059 | 0,0108 | 51 |
| d64_h4_l1 | 44.033 | 0,00479 | 0,0069 | 0,0071 | 0,0097 | 43 |
| d32_h4_l1 | 13.857 | 0,00468 | 0,0052 | 0,0056 | 0,0099 | 51 |
| d16_h2_l1 | 4.913 | 0,00708 | 0,0078 | 0,0078 | 0,0087 | 50 |

As duas variantes d32 têm val loss mediana ~25% menor que o small e 9/10 seeds abaixo da mediana do small; uma seed de cada (50) é outlier (~0,010). d64_h4_l1 empata com o small; d16 é pior. As variantes d32 e d16 param quase sempre nas épocas 247–249: ainda melhoravam no teto de 250 épocas (não convergidas).

**Arquivos E10.5 (`E052/final/<arch>_seed<S>/e10_5_small_zero_0.01_1500.h5ad`, `E052/manifest.json`; todos passam `validate_task1_output`, 1500×32285, float32, ≥0):**

| arquivo | época | val loss | SHA-256 (prefixo) |
|---|---|---|---|
| d32_h4_l2_seed51 | 249 | 0,004517 | 467886c002d4 |
| d64_h4_l1_seed43 | 247 | 0,004789 | ca10eef6bcbe |
| d32_h4_l1_seed51 | 249 | 0,004680 | e4d9c0aaa350 |
| d16_h2_l1_seed50 | 249 | 0,007085 | de269c4d48ac |

**Local E8.5→E9.5 (diagnóstico, veckit T1 seed 0, alvo/referência E035 train, 512 células; `E052/diagnostics_local.json`):**

| ponto | DE | direção | MMD | variograma | energy |
|---|---|---|---|---|---|
| small seed43 (55,21) | 0,3710 | 0,3823 | 0,0213 | 0,0010 | 0,3877 |
| d32_h4_l2 seed51 | 0,4194 | 0,4189 | 0,0195 | 0,0008 | 0,2849 |
| d64_h4_l1 seed43 | 0,3387 | 0,3943 | 0,0231 | 0,0009 | 0,2785 |
| d32_h4_l1 seed51 | 0,3548 | 0,4137 | 0,0178 | 0,0009 | 0,2890 |
| d16_h2_l1 seed50 | 0,3387 | 0,3468 | 0,0215 | 0,0010 | 0,3789 |

**Leitura:** reduzir a largura para 32 baixa e estreita a distribuição de val loss entre seeds; reduzir só a profundidade (64/4/1) não muda nada; 16 dims subajusta. Localmente d32_h4_l2 supera o small seed43 nas cinco métricas, mas o local não ordena o LB entre checkpoints (E040/E046), então só o LB decide. **Limitações:** uma seed de dados/K-means; val loss em 256 células; teto de 250 épocas trunca os modelos menores; regra de val loss parcialmente contestada pelo E044. **Status:** aguardando leaderboard dos 4 arquivos (prioridade sugerida: d32_h4_l2, d32_h4_l1).

- **LB e052_d32_h4_l2_seed51** (2026-10-21T00:04:54+00:00, submissão `6a71ba6e53724274a0dcad018abe4a59`): status `scored`; total **51.4142** (DE 44.7523, direção 54.0979, MMD 55.8458, variograma 49.7396); rank 152/367; referência 55.21 → não supera. Anotado automaticamente por `src/scripts/submit_queue.py`.

- **LB e052_d32_h4_l1_seed51_forced** (2026-10-21T12:42:43+00:00, submissão `94c853d3cf1144df8957b9b72423888c`): status `scored`; total **52.9571** (DE 45.2911, direção 56.4639, MMD 57.8148, variograma 50.8694); rank 136/368; referência 56.81 → não supera. Anotado automaticamente por `src/scripts/submit_queue.py`.

### E053 — Marginais por gene previstas e mapeamento de quantis (base seed43 β=0,01)

(Numeração: E052 foi usado por outro agente em paralelo, `run_e052_small_architectures.py`.)

**Motivação:** E051 mostrou que o erro de variograma local é de marginais por gene (oráculo 0,000975 → 0,000061) e que a estrutura conjunta da predição basta. O Transformer não é alterado nem retreinado; é pós-processamento da saída do gerador atual.

**Construção da marginal prevista por gene:** para cada grupo g da fonte (local: pool E8.5; final: pool E9.5): distribuição empírica real do gene no grupo (fração expressa π, valores expressos). Mudança média prevista Δμ[g] = decode(centro previsto_g) − decode(centro fonte_g) (decoder linear, todos os genes). Regra de divisão calibrada em E8.5→E9.5 treino por (gene, grupo): Δμ_frac = (π95−π85)·m85, Δμ_nível = π95·(m95−m85); α por quintil de expressão = Σ Δμ_frac·Δμ / Σ Δμ² (fração da mudança carregada pela fração expressa). Previsto: π' = clip(π + α·Δμ/m), nível dos expressos deslocado aditivamente para m' tal que π'·m' = π·m + Δμ (m' ≥ 0). Mistura dos grupos com as proporções previstas (as mesmas usadas na geração). Mapeamento: valores de cada gene na saída A0 substituídos pelos quantis da marginal prevista, mantendo o posto das células (empates com desempate aleatório semeado); depois a normalização CP10k usual.

**Braços:** A0 (atual); M0 = só composição (Δμ=0); M1 = composição + deslocamento; M1f = M1, mas entradas que mapeiam para 0 e eram ativações β em A0 mantêm o valor de A0 (preserva o piso de ruído que o E051 indicou útil).

**Gate (mesmo do E049):** braço candidato se variograma local < A0 e DE e direção locais ≥ 95% de A0; MMD reportado. Contrato válido, células únicas. Ressalva declarada: no local a regra α é calibrada na mesma transição E8.5→E9.5 (partição treino) avaliada no alvo (partição teste) — M1 local é otimista; M0 não depende de α. Com checkpoint fixo, o local só orienta sinal; submissão decidida pelo responsável.

**Código/estado:** Sonnet, revisado. Novo `src/approaches/population_transformer/marginal_mapping.py` (`calibrate_split_alpha`, `predict_group_marginals`, `map_marginals`); `tests/test_e053_marginal_mapping.py`; adições com default inalterado: `decode_zero_weighted_change(..., return_anchor_zero=False)`, `generate_zero_weighted(..., return_anchor_zero=False)`, flags `--marginal-mode {none,composition,shift,shift_floor}`, `--marginal-bins 5`, `--marginal-min-cells 10` em `run_e031_selective_activation.py`. 11 testes passam (E053+E049+E046). Braço `none` de ponta a ponta idêntico ao A0 do E049. Comandos em `outputs/population_transformer/E053/local/run_arms.sh` e `E053/score_local.py`; métricas em `E053/scores_local.json`. Mapeamento aplicado antes da normalização CP10k; 11–17 s por braço.

**α calibrado (E8.5→E9.5 treino):** bordas de μ 0,005/0,038/0,104/0,223/0,456/5,18; α = 0,821/0,876/0,837/0,787/0,553 (fração da mudança média carregada pela fração expressa; cai nos genes mais expressos); pares com μ85=0: α=1 (472.220 de 774.840).

| Braço | DE ↑ | direção ↑ | MMD ↓ | variograma ↓ | energia ↓ | zeros |
|---|---|---|---|---|---|---|
| **A0** | 0,371 | 0,382 | **0,02129** | **0,000975** | **0,388** | 0,738 |
| M0 composição | 0,161 | 0,399 | 0,02245 | 0,001045 | 0,393 | 0,882 |
| M1 + deslocamento | **0,452** | 0,450 | 0,02737 | 0,001215 | 0,471 | 0,881 |
| M1f + piso β | **0,452** | **0,455** | 0,02740 | 0,001288 | 0,471 | 0,744 |

**Leitura:** (1) As marginais previstas a partir das distribuições reais por grupo da fonte são piores, para o variograma, que as marginais implícitas do A0: M0 (0,001045) fica entre copy_last (0,001341) e A0. A distribuição do gene dentro do grupo muda entre estágios, e o A0 (âncora + mudança decodificada + piso β) captura isso melhor do que a composição sozinha. (2) Realizar a mudança média sobretudo pela fração de células expressas (α≈0,8) eleva muito DE (+22%) e direção (+18–19%), mas piora MMD (+29%), energia (+21%) e variograma (+25%). (3) Manter o piso β (M1f) não recupera o variograma neste contexto. Ressalva: M1 local é otimista (α calibrado na mesma transição; são só 6 números).

**Decisão:** gate não atendido; nenhum E10.5 gerado. A0 (seed43 β=0,01, 55,21) segue como melhor. **Atualização 2026-10-20: o responsável decidiu submeter M1 como sondagem de LB, apesar do gate local negativo**; geração final, sanidade e previsões registradas em `docs/NEXT_STEPS.md` ("Fila de submissões E10.5"), a cargo de outro agente. O ganho de DE/direção de M1 é sinal novo; uma eventual continuação (ex.: aplicar M1 só aos genes de maior |Δμ| e manter A0 no resto) exige novo pré-registro.

- **LB e053_m1_shift_seed43** (2026-10-21T00:19:45+00:00, submissão `76f5808e17e0497ab65e1853e58d9b4b`): status `scored`; total **55.6221** (DE 48.2912, direção 60.0791, MMD 60.5251, variograma 51.8598); rank 146/367; referência 55.21 → acima. Anotado automaticamente por `src/scripts/submit_queue.py`.


### E054 — Diagnóstico de γ por grupo (análise local, sem geração)

**Hipótese:** o erro de magnitude do Transformer varia por grupo K-means de forma consistente entre checkpoints, justificando γ_k por grupo em vez de γ global.

**Código/estado:** árvore de trabalho sobre `fefd041`. Script `src/scripts/diagnose_e054_group_gamma.py` (representação idêntica a E036/E040/E043, seed 42; 24 checkpoints small seeds 42–65 com encoder/K-means compartilhados). Comando: `uv run --no-sync python -m src.scripts.diagnose_e054_group_gamma` (pico 3,6 GB RSS). Saída `outputs/population_transformer/E054/{diagnostics,config}.json`.

**Método:** por grupo k, γ_k* = ⟨Δpred_k, Δtrue_k⟩/‖Δpred_k‖² nos centros latentes (Δ = centro − centro fonte; fonte = pool E8.5 2.048, alvo = 512 células E9.5 held-out, sem pareamento). Grupos válidos: ≥10 células na fonte e no alvo (20/32). Bootstrap de 200 sobre células alvo; ganho honesto por 50 split-halves (ajusta γ numa metade, mede resíduo na outra) para γ global, γ_k e γ_k com shrinkage λ∈{1,4,16}. Lado E10.5 (sem alvo): razão ‖Δpred(E9.5→E10.5)‖/‖Δtrue(E8.5→E9.5 treino)‖.

**Resultados (medianas sobre 24 checkpoints):**
- γ global local ótimo ≈ 0,33–0,43 (seeds 53/43/42); γ_k* < 1 em todos os grupos e checkpoints (mediana 0,15–0,69).
- Spearman de γ_k* entre checkpoints 0,71 (IQR 0,65–0,77): o perfil relativo entre grupos é estável.
- Redução do resíduo held-out frente a γ=1: global 0,531; por grupo 0,549; shrunk λ=1 0,549; λ=4 0,542; λ=16 0,535. Por grupo vence o global em 98–100% dos splits, mas o ganho é ≈+1,8 p.p.
- IC95% de γ_k exclui o γ global em 9/20 grupos (mediana).
- Spearman γ_k* × razão de deslocamento E10.5: −0,71 (grupos em que o modelo extrapola mais são os que localmente ele exagera).

**Conclusão:** o nível absoluto local (γ≈0,4) contradiz o leaderboard (γ 0,5 < 1 < 1,25 em E040); o local mede o ajuste E8.5→E9.5 (E046), não a extrapolação, logo não serve para fixar o nível. O perfil relativo por grupo é consistente mas o ganho local sobre o global é pequeno.

**Decisão proposta (não executada):** γ_k = γ_LB · r_k, com r_k = γ_k*/γ_global* (mediana entre checkpoints, shrinkage λ=1, normalizado para média ponderada 1) e γ_LB escolhido pelo leaderboard (1,25, melhor conhecido). Testar no checkpoint seed43 β=0,01 com uma submissão; depende de autorização do responsável.

**Candidata E10.5 (2026-10-21, autorizada pelo responsável).** Flag default-preservante `--group-gamma-json` em `run_e031_selective_activation.py` (`scale_prediction` aceita um γ por grupo); teste novo em `tests/test_e040_gamma.py` (4 passam). Perfil `outputs/population_transformer/E054/group_gamma_lb1.25.json`: mediana dos γ_k* dos 24 checkpoints, shrinkage λ=1 (n_k = células alvo/10) para o γ global local mediano 0,376, r_k = γ_k/γ_global, normalizado para média ponderada 1 nos 20 grupos válidos, r_k=1 nos 12 restantes; γ_k = 1,25·r_k ∈ [0,66; 2,03]. Comando: `uv run --no-sync python -m src.scripts.run_e031_selective_activation --output-dir outputs/population_transformer/E054/seed43_groupgamma_lb1.25_beta0.01 --small-checkpoint outputs/population_transformer/E040/train_modelseed43/small_checkpoint.pt --models small --zero-change-scales 0.01 --group-gamma-json outputs/population_transformer/E054/group_gamma_lb1.25.json --latent-dim 32 --groups 32 --seed 42 --threads 4 --device auto --final-e10 --n-cells 1500 --final-source-pool-cells 5000`. Arquivo `e10_5_small_zero_0.01_1500.h5ad`, SHA-256 `863cfe37…52a09c9`, 1500×32285 float32, finitos, ≥0, zeros 0,733; |Δpseudobulk| médio frente a `E040/seed43_g1.25_beta0.01` (LB 56,81) 0,0075. **Critério pré-registrado:** total LB > 56,81 (γ global 1,25 no mesmo checkpoint/β). Aguardando LB.

- **LB e054_seed43_groupgamma_lb1.25_beta0.01** (2026-10-21T12:59:33+00:00, submissão `e4a65f3f30f8417385de10642d08d8c3`): status `scored`; total **56.0249** (DE 49.891, direção 56.9606, MMD 62.9841, variograma 52.084); rank 136/368; referência 56.81 → não supera. Anotado automaticamente por `src/scripts/submit_queue.py`.

**Leitura do LB (2026-10-21):** 56,02 vs 56,81 do γ global 1,25 no mesmo checkpoint/β — critério NÃO atendido; pior nos quatro componentes (DE 49,9/50,0; direção 57,0/58,4; MMD 63,0/63,7; variograma 52,1/53,1). **CONCLUÍDO_NEGATIVO:** o perfil relativo de γ por grupo estimado em E8.5→E9.5 não transfere para E10.5; o local volta a falhar como seletor (E046). Mantém-se γ global 1,25 (56,81). Não variar λ/nível deste perfil sem nova hipótese.

### E055 — γ por grupo pela continuidade da trajetória (base seed43 β=0,01)

**Hipótese:** grupos cuja extrapolação prevista E9.5→E10.5 continua a direção observada em E8.5→E9.5 seguem um programa persistente e merecem γ maior; grupos que viram merecem γ menor. Perfil sem alvo e sem score local (lição do E054).

**Regra pré-registrada (antes de calcular):** c_k = cos(u_k, v_k), u_k = deslocamento previsto pelo seed43 a partir do pool E9.5 5.000, v_k = deslocamento observado entre os centros de treino E8.5/E9.5; c_k = 0 se o grupo tem <10 células em algum dos três estados. r_k = 1 + 0,5·c_k, média ponderada 1 pelas proporções do pool E9.5; γ_k = 1,25·r_k. Gate: não submeter se Spearman(r_k, r_k E054) > 0,5. Critério: LB > 56,81.

**Código/comandos:** `src/scripts/diagnose_e055_continuity_gamma.py` (`uv run --no-sync python -m src.scripts.diagnose_e055_continuity_gamma`); geração com `run_e031_selective_activation` igual ao E054 trocando `--group-gamma-json outputs/population_transformer/E055/group_gamma_lb1.25.json` e `--output-dir outputs/population_transformer/E055/seed43_continuity_lb1.25_beta0.01`. Saídas em `outputs/population_transformer/E055/`.

**Resultados do perfil:** 26/32 grupos válidos; c_k do seed43 entre 0,51 e 0,79 nos válidos (todos positivos: a extrapolação segue a direção observada); estabilidade de c_k entre os 24 checkpoints Spearman mediano 0,49; Spearman com o r_k do E054 0,41 (gate aprovado); γ_k ∈ [0,97; 1,37]. Na prática o perfil dá ≈1,3 aos grupos válidos e 0,97 aos 6 grupos pequenos. Arquivo E10.5 SHA-256 `1bebf137269dc3f0fdde26d9f3b51e3456b4748ec7389766de2064398aed41ba`, 1500×32285 float32, finito, ≥0.

- **LB e055_seed43_continuity_lb1.25_beta0.01** (2026-10-21T13:08:02+00:00, submissão `aad026b6dcb04f809f67f701cf4aab27`): status `scored`; total **56.7889** (DE 49.5608, direção 58.7391, MMD 64.1837, variograma 52.2939); rank 136/368; referência 56.81 → não supera. Anotado automaticamente por `src/scripts/submit_queue.py`.

**LB (2026-10-21, submissão `aad026b6…`):** total **56,79** vs 56,81 (γ global 1,25): critério NÃO atendido, empate dentro do ruído do avaliador (≈0,04). Componentes vs referência: DE 49,56/50,00; direção 58,74/58,37; MMD 64,18/63,66; variograma 52,29/53,07. Diferente do E054 (pior em tudo): continuidade sobe direção e MMD, perde DE e variograma. **CONCLUÍDO_NEUTRO.** Nota: o perfil é quase "γ≈1,3 nos grupos válidos e 0,97 nos pequenos", logo confunde continuidade com atenuar grupos raros. A anotação automática falhou (sem linha E055 no STATUS) e foi feita à mão.

### E056 — γ por grupo pela concordância entre checkpoints (tática 1; não submetido)

**Hipótese:** grupos em que os 24 checkpoints (seeds 42–65, encoder/K-means compartilhados) concordam no deslocamento E9.5→E10.5 têm sinal e merecem γ maior; os discordantes são ruído de treino e devem ser atenuados (shrinkage tipo James–Stein).

**Regra pré-registrada:** SNR_k = ‖média_s D_sk‖² / Σ_dim var_s D_sk; r_k = SNR_k/(SNR_k+λ), λ = mediana do SNR nos grupos válidos (≥10 células em E8.5/E9.5 treino e no pool); média ponderada 1 (proporções do pool E9.5) só nos válidos; inválidos r_k = 1; γ_k = 1,25·r_k no seed43 β=0,01. Gate: Spearman(r_k, r_k E055) ≤ 0,5. Critério: LB > 56,81.

**Código/comando:** `src/scripts/diagnose_e056_agreement_gamma.py` (`uv run --no-sync python -m src.scripts.diagnose_e056_agreement_gamma`), que também gera o perfil do E057. Saídas em `outputs/population_transformer/E056/`.

**Resultado:** λ = 1,02; Spearman SNR × tamanho do grupo −0,17 (não é efeito de tamanho); Spearman com o r_k do E055 0,53 (**gate reprovado**) e com o r_k do E054 0,83. **NÃO SUBMETIDO:** o perfil por concordância praticamente reproduz o perfil local do E054 (56,02, negativo). Leitura: os grupos que o modelo exagera localmente são os de menor concordância entre seeds.

### E057 — Perfil E054 invertido (tática 3, checagem de sinal post hoc)

**Hipótese (post hoc, definida após o LB do E054):** se o perfil local do E054 tem sinal real, mas invertido para a extrapolação, então r_k = 1/r_k(E054) supera o γ global. Escolha posterior ao resultado, portanto exposta a ajuste ao leaderboard; registrada como checagem de sinal e não como seleção.

**Regra:** r_k = 1/r_k(E054), média ponderada 1 nos 20 grupos válidos do E054 (pesos = células alvo do E054), demais r_k = 1; γ_k = 1,25·r_k ∈ [0,71; 2,17]; seed43 β=0,01. Pela correlação 0,83 entre E054 e E056, equivale aproximadamente a amplificar os grupos de baixa concordância entre seeds. Critério: LB > 56,81.

**Comando:** geração como no E054 com `--group-gamma-json outputs/population_transformer/E057/group_gamma_lb1.25.json --output-dir outputs/population_transformer/E057/seed43_inv054_lb1.25_beta0.01`. Arquivo SHA-256 `8bc1312e1daa2129b4a2630b4d701b2bcb751c42d7bd8aa7dc6b9cfa12e6c149`, 1500×32285 float32, finito, ≥0, zeros 0,730.

- **LB e057_seed43_inv054_lb1.25_beta0.01** (2026-10-22T00:48:48+00:00, submissão `0d34356d0e094a279ee2f6ea355df3b9`): status `scored`; total **56.9657** (DE 50.2225, direção 59.0994, MMD 63.7004, variograma 52.6256); rank 132/369; referência 56.81 → acima. Anotado automaticamente por `src/scripts/submit_queue.py`.

**Leitura do LB E057:** 56,97 vs 56,81 (+0,16, acima do ruído ≈0,04 do avaliador); DE 50,22/50,00; direção 59,10/58,37; MMD 63,70/63,66; variograma 52,63/53,07. **Novo melhor total, mas post hoc e pequeno.** Somado ao E054 (perfil direto 56,02), o sinal é consistente: amplificar os grupos que o modelo exagera localmente e que têm pouca concordância entre seeds ajuda, e atenuá-los prejudica. Hipótese para testar com regra nova pré-registrada: o local mede sobreajuste de E8.5→E9.5 e esses grupos são justamente os que mudam mais em E10.5. Variograma cai em E055 e E057: custo comum de γ>1,25 em parte dos grupos.

**Leitura γ global alto (2026-10-21, seed43 β=0,01, pedido do responsável):** γ 1,25 → 1,5 → 2: 56,81 → 57,07 → **57,30** (novo melhor). MMD sobe de forma monotônica (63,7 → 64,9 → 65,6); direção cai (58,4 → 57,7 → 57,3); DE ≈50; variograma 53,1/52,5/53,4. O melhor γ está na borda da grade, e a regra do E040 manda estender (2,5; 3). O ganho de E057 (+0,16, perfil com média ponderada 1,25) é menor que o de só subir o nível global, logo a vantagem do γ por grupo continua não demonstrada.

**Extensão da grade γ (2026-10-21, pedido do responsável):** seed43 β=0,01 γ=2,5 → 56,15 (DE 51,13; direção 56,64; MMD 63,55; variograma 50,69), pior que γ=2 (57,30): curva 1,25/1,5/2/2,5 = 56,81/57,07/57,30/56,15, pico em 2 (γ=3 não testado). Modelo menor E052 d32_h4_l1 seed51 com γ=2 → 53,22 (46,03/53,77/61,14/49,63) vs 52,96 em γ=1: γ alto ajuda pouco nesse checkpoint e ele segue bem abaixo do seed43. Arquivos em `outputs/population_transformer/E040/seed43_g2.5_beta0.01/` e `E040/e052_d32_h4_l1_seed51_g2_beta0.01/`. Melhor segue seed43 β=0,01 γ=2 (57,30).

### E058 — Transformer medium na representação do seed43, γ=2 (pré-registrado 2026-10-21)

**Hipótese:** um Transformer maior (medium) na mesma representação PCA32/K32 seed42 extrapola melhor que o small com o melhor γ. Os medium existentes (E029/E033) usam outra representação (E033 com `_ex`) e não são compatíveis. **Desenho:** `run_e029_grouped_official --models medium --model-seed S --latent-dim 32 --groups 32 --seed 42 --threads 4` para S∈{42,43,53}, escolha pela menor val loss (H1 do E043), geração β=0,01 γ=2, 1.500 células. Critério: LB > 57,30.

- **LB e058_medium_seed43_g2_beta0.01** (2026-10-22T01:11:43+00:00, submissão `8d3a21953f424714b5ce23abf89cc1cf`): status `scored`; total **47.0293** (DE 41.0914, direção 48.856, MMD 50.6367, variograma 46.7572); rank 116/369; referência 57.3 → não supera. Anotado automaticamente por `src/scripts/submit_queue.py`.

### E059 — γ=2 no segundo melhor checkpoint (seed53)

**Hipótese:** o ganho de γ=2 (seed43: 55,21 → 57,30) é geral entre checkpoints e não sorte do seed43; importante para E12.5. **Desenho:** checkpoint `E043/train_modelseed53` (LB 54,01 em γ=1 β=0,01), β=0,01, γ=2. Critério de generalização: ganho ≥ +1,0 sobre 54,01; de melhor: > 57,30.

- **LB e059_seed53_g2_beta0.01** (2026-10-22T01:07:02+00:00, submissão `0ebaf0a2b3374a079bd35fb95bc88b2c`): status `scored`; total **56.5337** (DE 47.6791, direção 56.2589, MMD 63.9206, variograma 56.8652); rank 126/369; referência 57.3 → não supera. Anotado automaticamente por `src/scripts/submit_queue.py`.

### E060 — Perfil por grupo E057 no nível γ=2

**Hipótese:** o perfil E057 (1/r_k do E054, +0,16 em nível 1,25) acrescenta ganho em cima do melhor nível global. **Desenho:** γ_k = 2·r_k(E057) ∈ [1,13; 3,47], seed43 β=0,01; perfil `outputs/population_transformer/E060/group_gamma_lb2.json`. Critério: > 57,30 (γ=2 global).

- **LB e060_seed43_inv054_lb2_beta0.01** (2026-10-22T01:08:52+00:00, submissão `aa492fd6ecc84532a4a4a1484f18e191`): status `scored`; total **58.2302** (DE 50.9021, direção 58.6389, MMD 66.3801, variograma 54.6544); rank 116/369; referência 57.3 → acima. Anotado automaticamente por `src/scripts/submit_queue.py`.

**Resultados E058–E060 (2026-10-21):**
- **E058 medium:** val loss seeds 42/43/53 = 0,0152/0,0104/0,0124 (épocas 145/119/130, early stop), muito pior que o small (0,0049). Escolhido seed43 → LB **47,03** (41,09/48,86/50,64/46,76). NEGATIVO: o medium não aprende bem com 1.024 células por estágio; o small segue preferível.
- **E059 seed53 γ=2:** LB **56,53** (47,68/56,26/63,92/56,87) vs 54,01 em γ=1 (+2,52). Generalização de γ=2 CONFIRMADA em um segundo checkpoint (o seed43 ganhou +2,09); o seed53 tem o maior variograma até agora (56,87).
- **E060 perfil E057 × 2:** LB **58,23 (novo melhor)** (50,90/58,64/66,38/54,65) vs 57,30 de γ=2 global (+0,93, ganho em todos os componentes). O perfil por grupo (amplificar grupos que o modelo exagera localmente e com baixa concordância entre seeds) acrescenta sobre o nível global, e mais em nível 2 que em 1,25 (+0,16). Ressalva: o perfil nasceu post hoc (E057); E060 é a primeira confirmação, pré-registrada, de que o perfil transfere para outro nível.

### E061 — E060 com PCA linear (sem Nyström)

**Hipótese:** o Nyström-RBF (256 landmarks, γ=0,002) antes do PCA não é necessário; com PCA linear direto 512 → 32 na mesma entrada z-normalizada, a cadeia do E060 iguala ou supera 58,23. **Desenho (pré-registrado 2026-10-26, pedido do responsável):** `--encoder linear` (`LinearPCAEncoder`, PCA sklearn seed 42; decoder ridge 0,01 inalterado). Como espaço latente, grupos K-means e checkpoints mudam, toda a cadeia é refeita: 24 checkpoints small (model seeds 42–65; dados/encoder/K-means seed 42) → diagnóstico E054 (`--checkpoints-dir`) → perfil E054 invertido (E057) × 2 via `src/scripts/build_e061_group_gamma.py` → geração seed43 β=0,01, 1.500 células, pool final 5.000. Critério: LB total vs 58,23 (E060); ≥ 58,23 → PCA linear basta, Nyström vira complexidade dispensável; < 58,23 → Nyström mantido. Limitação: perfis E054/E057 originais não estão mais em `outputs/`, então o construtor de perfil não pôde ser conferido bit a bit contra o perfil Nyström.

- **LB e061_linearpca_seed43_inv054_lb2_beta0.01** (2026-10-26T17:59:19+00:00, submissão `71ded07fe63a4576bbec8da09cc3d386`): status `scored`; total **52.565** (DE 45.5642, direção 54.1944, MMD 56.6695, variograma 53.1227); rank 133/398; referência 58.23 → não supera. Anotado automaticamente por `src/scripts/submit_queue.py`.

**Resultado E061 (2026-10-26):** LB **52,57** (DE 45,56 / direção 54,19 / MMD 56,67 / variograma 53,12) vs 58,23 do E060 → **−5,67, NEGATIVO**, perda em todos os componentes (maior no MMD, −9,71). Treino: 24 checkpoints em ~43 s cada (melhor época 62–155; val loss 1,63–1,83, sem comparação direta com o Nyström porque a escala do latente muda). Diagnóstico E054 no espaço linear: γ global mediano 0,79 (só 19 grupos válidos), perfil invertido ×2 bem mais plano, γ_k ∈ [1,66; 2,35] vs [1,13; 3,48] no E060. Saída validada: 1500×32285, float32, finita, ≥0, mesma ordem de genes do E060; SHA-256 `3ac70cc0bc92…`. Artefatos em `outputs/population_transformer/E061/` (checkpoints, `diag/diagnostics.json`, `group_gamma_lb2.json`, saída e logs) e fila `configs/submission_queue_e061.json`. **Conclusão:** o Nyström-RBF não é complexidade dispensável. O PCA linear direto piora a distribuição gerada, e o nível γ=2 (calibrado no espaço Nyström) também não transfere, porque o γ local ótimo no espaço linear é < 1. **Decisão:** manter Nyström + PCA como encoder padrão; o PCA linear fica disponível via `--encoder linear` apenas para diagnóstico.

### E062 — Efeito isolado do encoder: PCA linear × Nyström em γ=1

**Hipótese:** a perda do E061 (−5,67) mistura o efeito do encoder com o de γ=2 e do perfil, ambos calibrados no espaço Nyström. Sem amplificação (γ=1 global, sem perfil), a diferença entre PCA linear e Nyström + PCA mede só o encoder. **Desenho (pré-registrado 2026-10-26, pedido do responsável):** checkpoint `E061/train_modelseed43` (PCA linear), `--magnitude-gamma 1`, sem `--group-gamma-json`, β=0,01, seed 42, 1.500 células, pool 5.000. Controle já submetido: Nyström seed43 γ=1 β=0,01 = **55,21**. Critério: ≥ 55,21 → o encoder não é a causa da perda do E061 (a culpa é da calibração de γ); < 55,21 → o Nyström contribui por si só.

- **LB e062_linearpca_seed43_g1_beta0.01** (2026-10-26T18:04:47+00:00, submissão `28a45a3a753542d5bc2f3c30121a105c`): status `scored`; total **50.8304** (DE 45.1101, direção 54.1795, MMD 52.7702, variograma 50.8848); rank 133/398; referência 55.21 → não supera. Anotado automaticamente por `src/scripts/submit_queue.py`.

**Resultado E062 (2026-10-26):** LB **50,83** (DE 45,11 / direção 54,18 / MMD 52,77 / variograma 50,88) vs Nyström nas mesmas condições 55,21 (49,7/57,8/60,3/51,2) → **−4,38, NEGATIVO** para o PCA linear, perda em todos os componentes (maior no MMD, −7,5). SHA-256 `24b65cdd46fb…`; config confirma `magnitude_gamma` 1,0 e sem perfil; fila `configs/submission_queue_e062.json`. **Decomposição da perda do E061 (−5,67):** ≈ −4,4 vem só do encoder (E062 vs controle γ=1); o restante (≈ −1,3) vem de o ganho de γ=2 + perfil ser menor no espaço linear (+1,74, de 50,83 para 52,57) do que no Nyström (+3,02, de 55,21 para 58,23). **Conclusão:** o Nyström-RBF contribui por si só, sem depender da calibração de γ. **Decisão:** Nyström + PCA segue como encoder; encerrar a linha do PCA linear.

### Registro de comunicação V005 — Slides de continuação E052–E060

**Data:** 2026-10-26. **Objetivo:** apresentação de continuação pedida pelo responsável, no padrão de `presentations/virtual_embryo_E32/`, cobrindo apenas: como o Nyström + PCA é aplicado e por quê; testes de arquitetura (E052/E058, só LB, sem val loss); γ global (E040/E059) e a falha do score local em escolhê-lo (E054/E046); γ por grupo (E055, E057 + E060). Comunicação, sem novo ID experimental e sem avanço de marco.

**Configuração/fontes:** LB copiado de `docs/EXPERIMENTS.md` (linhas anotadas por `submit_queue.py`); perfil γ do E060 lido de `outputs/population_transformer/E060/group_gamma_lb2.json`; parâmetros contados instanciando `GroupTransitionTransformer` (small 77.505; medium 550.977; d32·2 22.401; d32·1 13.857). Nenhum treino, scorer, inferência ou leitura de `.h5ad`. Sem uso de Ollama/opencode.

**Comandos:** `uv run --no-sync python presentations/virtual_embryo_E60/build.py`; `node presentations/virtual_embryo_E60/render.mjs` com Playwright/Chromium e libnss3/libnspr4/libasound instalados no scratchpad da sessão (fora do repositório).

**Artefatos/validação:** `presentations/virtual_embryo_E60/` — HTML autossuficiente, PDF de 12 páginas, roteiro por slide, `data/leaderboard.csv`, `data/perfil_gama_E060.csv`, `fontes.json` (SHA-256), capturas e `validation.json` (navegação ok; 0 violações de layout nos 12 slides). Inspeção visual corrigiu marcadores de seta ocultos (IDs duplicados), transbordamento do slide 6, legendas sobrepostas e "γ" em caixa alta. **Revisão 2026-10-26 (pedido do responsável):** paleta só verde/vermelho (azul só para células), rodapé sem fontes, arquiteturas descritas por camadas/largura/parâmetros em tabela (sem "small/medium/d32"), "leaderboard" em vez de "LB", "seed" em vez de "checkpoint", slide do E055 redesenhado (grupo que segue reto × grupo que faz curva); 0 violações de layout.

**Limitações:** desenhos do Nyström e de γ são esquemáticos; perfis E054/E055/E057 não estão mais em `outputs/` (E057 representado via E060 = mesmo r_k × 2); nunca houve comparação direta Nyström + PCA × PCA linear no LB.

### E063 — Score local E10.5 idêntico ao leaderboard

**Data:** 2026-10-27. **Hipótese:** com o E10.5 liberado pela organização (`data/E105.h5ad`, baixado como `E10.5_RNA.h5ad`; 24.979 células × 32.285 genes, log1p CP10k, X CSC; amostras _1 8.957 / _2 4.204 / _3 11.818) é possível reproduzir localmente o LB T1:val. **Estado do código:** branch `togs`, `src/scripts/score_e105_local.py` (corte do servidor é o padrão; `--full` usa os arquivos completos); versão para colegas `src/scripts/score_local.py` (`score_local(local_e105, previsao, local_e95)`, pico ~1,5 GB, ~15–20 s), commitada no master em `c5ff390`. **Seed:** 0 (subamostra, `split_half` e métricas). **Uso de dados:** E10.5 real apenas para avaliação local (ver `DATA_POLICY.md`, D013); não entra em previsões nem em treino.

**1ª tentativa (falhou):** `veckit.score(T1)` com E10.5 completo como alvo e E9.5 completo como referência. A ordem das 3 submissões foi preservada, mas os valores não: local 56,77 / 52,18 / 51,30 vs LB 58,23 / 52,57 / 50,83; `copy_last` local MMD 0,07888 / variograma 0,005197 vs pisos oficiais 0,08359 / 0,005219. O `veckit.score` original consumiu ~27 GB e causou OOM que derrubou a WSL (incidente); desde então todo job pesado roda via `systemd-run --user` com `MemoryMax`.

**Testes negativos (nenhum reproduziu):** subconjuntos por amostra do E10.5; metades/frações aleatórias; filtros de genes; referência E9.5 só da amostra 1; grade de pesos de mistura por amostra (melhor erro máximo de direção 0,016, superfície plana); veckit 0.1.2 é a versão mais recente do PyPI.

**Solução:** a página https://virtualembryo.ai/challenge/data diz que o scorer subamostra cada estágio a 10% e divide o alvo ao meio; https://virtualembryo.ai/challenge/panels/index.json (T1:val) dá `truth_cells` 1249, `ref_cells` 1706, `min_cells` 1000, `max_cells` 5118. Receita encontrada por busca de semente (seed 0): `idx = np.sort(np.random.default_rng(0).choice(n, round(0.1 n), replace=False))` para E9.5 (1.706) e E10.5 (2.498); `a, b = split_half(2498, seed=0)`; alvo = E10.5_sub[a] (1.249 células, na ordem de `a`); teto = E10.5_sub[b] contra o alvo; `copy_last` = referência subamostrada.

**Verificação:** reproduz exatamente as 6 âncoras oficiais (teto 0,8464 / 0,7901 / 0,00406 / 0,000158; piso MMD 0,08359 / variograma 0,005219) e as 3 submissões ainda em disco, com SHA-256 idêntico ao submetido, nos 4 componentes e no total com 4 casas: E060 58,2302 (50,9021 / 58,6389 / 66,3801 / 54,6544), E061 52,5650, E062 50,8304.

**Artefatos:** `outputs/analysis/e105_local_lb/` (`server_split.json`, `server/*.json`, `fingerprint*.json`, `seed_search*`, `panels_index.json`).

**Conclusão:** o LB T1:val agora pode ser calculado localmente em segundos, o que substitui o proxy E8.5→E9.5 (E046, sem correlação com o LB). **Decisão/cuidado:** o alvo tem 1.249 células fixas; selecionar configurações só por ele é sobreajustar a validação, e o teste final (T1:test, E12.5) é outro alvo. Reportar também o score contra o E10.5 completo (`--full`) ou outras metades como checagem de robustez. Uso para treino depende da confirmação do opt-in P3 pelo responsável.
