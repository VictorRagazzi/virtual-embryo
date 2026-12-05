# Registro de experimentos

## Como usar

1. Reserve o próximo ID antes da execução.
2. Declare hipótese e critério de decisão antes de observar resultados.
3. Registre inclusive resultados negativos.
4. Nunca sobrescreva resultados anteriores; acrescente uma nova entrada.
5. As entradas E001–E063 foram movidas em 2026-11-11 para `docs/archive/EXPERIMENTS_E001-E063.md` (arquivo morto, texto literal); este arquivo mantém o índice de todos os IDs e as entradas de E064 em diante.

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

### Índice completo por ID (E001–E097)

Um ID por linha. E001–E063 estão no arquivo morto; E064 em diante estão neste arquivo. A tabela acima (anterior à reorganização de 2026-11-11) foi preservada e traz hipótese, configuração e resultado de parte dos IDs.

- **E001** — Auditoria, contrato e baselines M0 — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E002** — Proveniência do checkpoint scGPT heart — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E003** — K=100 equilibra detalhe e estabilidade (planejado, nunca executado) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E004** — Centros + resíduos empíricos preservam diversidade (planejado, nunca executado) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E005** — Triagem de candidato oficial scGPT — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E006** — Autorização de uso exploratório do M001 — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E007** — Round-trip linear congelado — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E008** — Decoder não linear com perda de variância — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E009** — Decoder linear com perda de variância moderada — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E010** — Maior cobertura de genes de entrada — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E011** — Perda de covariância populacional normalizada — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E012** — Projeção vazada em referência E9.5 — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E013** — Correção por resíduo-oráculo da validação — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E014** — Embeddings e tokens populacionais M2 — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E015** — Gerador conhecido por centros e resíduos — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E016** — Transferência de resíduos de expressão E8.5→E9.5 — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E017** — Baselines temporais em tokens — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E018** — Transformer temporal mínimo — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E019** — Predição E10.5 exploratória ponta a ponta — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E020** — Transformer v2 com DE/ranking e RFF-MMD — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E021** — Transformer residual com geração ancorada — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E022** — Loss DE assinada em múltiplos cortes — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E023** — Base híbrida temporal/DE — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E024** — Correção simples por tendência gênica recente — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E025** — Tendência somente em genes de maior mudança — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E026** — Reduzir a competição das saídas auxiliares — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E027** — Kernel PCA aproximada e entrada celular crua — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E028** — Apenas dados oficiais e escala do Transformer — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E029** — Transição oficial pareada por grupos compartilhados — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E030** — Decodificação esparsa ancorada em expressão — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E031** — Ativação seletiva de zeros por prevalência — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E032** — Shrinkage da mudança do decoder somente em zeros — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E033** — Treino multi-transição `_ex` e grade PCA × K — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E034** — Grade PCA × K official-only — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E035** — Repetição controlada de E034 usando a base E032 — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E036** — Candidatas beta0,10 e beta0,30 com base E035 PCA32/K32 congelada — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E037** — Entrada de conjuntos celulares por grupo com saída em resumos — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E038** — Saída de conjuntos celulares por deltas latentes — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E039** — Validade preditiva do pseudo-teste local frente ao leaderboard — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E040** — Magnitude γ e ruído entre checkpoints (base E036) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E041** — Auditoria do dataset externo D012 (GSE150817, Feulner et al. 2024) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E042** — Interpolação com deslocamento D012 (E14.5): teste local E8.5→E9.5 e candidatas E10.5 — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E043** — Ensemble de 24 seeds de checkpoint e seleção por val loss (base E036) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E044** — Treino com reamostragem, zero-init e validação multi-subamostra (base E036) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E045** — Loss de direção no espaço gênico (base E036/E043) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E046** — Calibração do score local (escala do LB e ruído) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E047** — ID reservado (penalidade de magnitude + pesos balanceados, ver `docs/archive/NEXT_STEPS_ate_2026-11-10.md`); sem entrada própria no registro
- **E048** — Viabilidade do backtest de extrapolação na série `_ex` — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E049** — Geração em três classes por entrada e regressão por correlação (base seed43 β=0,01) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E050** — Análise da correlação gene–gene entre estágios e na predição (sem alterar o gerador) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E051** — Decomposição do erro de variograma (análise, sem alterar o gerador) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E052** — Arquiteturas menores que o small (base seed43 β=0,01) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E053** — Marginais por gene previstas e mapeamento de quantis (base seed43 β=0,01) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E054** — Diagnóstico de γ por grupo (análise local, sem geração) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E055** — γ por grupo pela continuidade da trajetória (base seed43 β=0,01) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E056** — γ por grupo pela concordância entre checkpoints (tática 1; não submetido) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E057** — Perfil E054 invertido (tática 3, checagem de sinal post hoc) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E058** — Transformer medium na representação do seed43, γ=2 (pré-registrado 2026-10-21) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E059** — γ=2 no segundo melhor checkpoint (seed53) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E060** — Perfil por grupo E057 no nível γ=2 — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E061** — E060 com PCA linear (sem Nyström) — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E062** — Efeito isolado do encoder: PCA linear × Nyström em γ=1 — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E063** — Score local E10.5 idêntico ao leaderboard — detalhe em `docs/archive/EXPERIMENTS_E001-E063.md`
- **E064** — Revisita de configurações não submetidas com o score local (2026-11-01)
- **E065** — ID usado só por script de análise de movimento por grupo; sem entrada própria no registro
- **E066** — Grid genes de entrada × componentes do PCA (2026-11-09, pré-registro)
- **E067** — Outros métodos de redução de dimensionalidade (2026-11-09, pré-registro)
- **E068** — γ e β em checkpoints salvos (só inferência; E068/E068b/E068c) (dentro da entrada agrupada "E068–E074")
- **E069** — Grid do autoencoder (512 genes, γ2, β0) (dentro da entrada agrupada "E068–E074")
- **E070** — Novas seeds Nyström (44–51), γ {2; 2,5; 3} (dentro da entrada agrupada "E068–E074")
- **E071** — γ {2,5; 3; 3,5} nos 10 melhores AE do E069 (dentro da entrada agrupada "E068–E074")
- **E072** — Hold-out fora do corte dos finalistas (dentro da entrada agrupada "E068–E074")
- **E073** — Seeds para AE latent 48 (hidden 256/512, 200 épocas), γ {2,5; 3; 3,5} (dentro da entrada agrupada "E068–E074")
- **E074** — Fase B em torno de ae_p48_h256_e200 (seeds 42/43/53[/44], γ3) (dentro da entrada agrupada "E068–E074")
- **E075** — Estratégia 1: treino com E8.5→E9.5 e E9.5→E10.5 e rollout autorregressivo até E12.5 (2026-11-10)
- **E076** — γ por passo num rollout de 2 passos com verdade conhecida (2026-11-10, só inferência)
- **E077** — E12.5 com γ 3/2, 3/1 e 2/2 a partir do checkpoint do E075 + comparação visual (2026-11-10, só inferência)
- **E078** — Correções da inflação de globinas: A (clip por gene) e B (γ=1 em grupos eritroides) (2026-11-10, só inferência)
- **E079** — γ separado em centros/proporções (γ_center × γ_prop) e teto de proporção por grupo (2026-11-10, só inferência)
- **E080** — γ_center=1 com γ_prop=1,5 no rollout E12.5 (2026-11-10, só inferência)
- **E081** — Proxy de 2 passos no regime de produção em 11 seeds de modelo (2026-11-10, só inferência)
- **E082** — Ensemble de seeds de modelo na bancada do E081 (2026-11-10, só inferência)
- **E083** — Origem da inflação de sangue e de outras linhagens no rollout E12.5 (2026-11-10, só inferência)
- **E084** — Gate de linhagem na mudança decodificada: proxy E10.5 e produção E12.5 (2026-11-10, só inferência)
- **E085** — Gate de linhagem parcial (fator 0,25 / 0,5 fora da linhagem) (2026-11-10, só inferência)
- **E086** — Tipos celulares oficiais nas previsões e filtro de dissecção do E12.5 (2026-11-10, só inferência)
- **E087** — Ensaio de dissecção: 3 γ × 4 filtros × 4 gabaritos E10.5 (2026-11-11, só inferência)
- **E088** — Diagnóstico do variograma no proxy E10.5 (2026-11-11, só inferência)
- **E089** — Filtro de valores pequenos (x < t → 0) na previsão de passo único 64,94 (2026-11-11, só inferência)
- **E090** — Arredondar a previsão para contagens inteiras (2026-11-11, só inferência)
- **E091** — Diagnóstico do variograma após o corte 0,3 (passo único 64,94) (2026-11-11, só inferência)
- **E092** — γ por grupo × gene (top 20% por grupo) no proxy de 2 passos (2026-11-11, só inferência)
- **E093** — Top 10% vs 20%, ligar subconjunto dos top, γ1,75 e β>0 (2026-11-11, só inferência)
- **E094** — Classificador kNN retreinado com todas as células (2026-11-11)
- **E096** — Dinâmicas simples (sem Transformer) no proxy E10.5 de passo único (2026-11-11)
- **E097** — Diagnóstico da queda de ribossomais na candidata E12.5 (2026-11-11)

## Template detalhado

O texto do modelo de entrada original não tinha conteúdo próprio; as entradas de E064 em diante, abaixo, servem de modelo (hipótese, desenho pré-registrado, comandos, métricas, conclusão e decisão).

## E064 — Revisita de configurações não submetidas com o score local (2026-11-01)

**Hipótese:** o limite de submissões deixou de fora configurações melhores que o E060 (58,23), agora mensuráveis com `score_e105_local` (E063).

**Estado do código:** branch `togs`, base `75fece2`, com `docs/` não commitado. Scripts em `outputs/population_transformer/E064/` (`run_batch1..4.sh`, `lib.sh`, `holdout_score.py`, `greedy_pool.py`), que é git-ignored. Comandos completos e `rc` em `manifest.jsonl`.

**Dados e seeds:** treino e geração só com fontes permitidas (E8.5, E9.5); E10.5 só no scorer. `--seed 42` na geração, `--model-seed` 42–55, 1.500 células, perfil = `group_gamma_lb2.json`.

**Resultados (LB local; nada disso é score oficial; de/dir/mmd/vario):**

| Configuração | Total | Componentes |
|---|---|---|
| Mistura 750 s43 β=0 + 750 s53 β=0,0003, perfil E060 | **60,72** | ver reamostragem |
| s43 perfil E060 β=0 | 58,79 | 50,90/58,57/66,42/57,50 |
| s43 perfil E060 β=0,001 | 58,64 | 50,90/58,63/66,42/56,64 |
| s43 perfil E060 β=0,01 (E060) | 58,23 | 50,90/58,64/66,38/54,65 |
| s43 γ=2 β=0,001 | 57,68 | 50,45/57,32/65,64/55,26 |
| s43 perfil nível 2,25 / 2,5 / 1,75 / 1,5 / 3,0, β=0,001 | 57,56 / 57,56 / 57,50 / 57,44 / 56,50 | |
| s53 perfil β=0 | 56,85 | |
| s47 / s51 / s46 perfil β=0 | 56,29 / 54,75 / 54,25 | |
| Grid P×K, seed 42, γ=2 β=0: p64k16 / p64k32 / p32k16 | 55,13 / 53,34 / 51,34 | outros ≤ 48,83 |
| Melhor E049 (A3) / E053 (M1f) / E045 (s53) | 53,40 / 55,21 / 53,60 | |
| Melhor arquitetura E052 (d32l1 s49) | 52,92 | |
| medium s42 / s53, γ=2 | 50,65 / 48,45 | |

Seeds isoladas com perfil e β=0 variam de 49,79 a 58,79: a seed pesa mais que qualquer outro parâmetro testado aqui.

**Confirmação fora do corte do LB** (3 lotes de 3.000 células de E10.5 fora do alvo de 1.249; escala LB, âncoras iguais): E060 = 56,72/57,96/58,21; s43 β=0 = 57,29/58,54/58,79; s53 = 55,91/57,45/57,95; mistura = 59,36/60,85/61,35. O ganho da mistura sobre o E060 (+2,6 a +3,1) se mantém.

**Seleção gulosa de misturas:** s43+s53 venceu; o terceiro membro (s46, 60,58) piorou o total e a busca parou. Trocar a semente de subamostragem das células da mistura dá 60,75 / 60,29 / 59,81, então o 60,72 tem ruído de cerca de ±0,5 e tende ao lado otimista.

**Falhas:** 9 gerações do lote 1 falharam por argumento posicional a mais em `genx` (corrigido); 7 do grid falharam por checkpoint treinado com K=32 fixo (`$C` sobrescrevia P/K; retreinado com `trainx`). Sanidade: seed43 e seed42 reproduziram o LB.

**Limitações:** s43 e s53 e o perfil foram escolhidos no corte do LB (o hold-out vem da mesma população e não elimina esse viés); β e mistura seguem sem score oficial. Só s43 e s53 foram testadas em β diferente de 0 na mistura; o tier 3 (E038, E031, E030, E044 N2, E056) não rodou.

**Lote 5:** p64k16 γ=2 β=0, seeds 43/46/47/51/53 = 50,24 / 54,73 / 55,06 / 53,73 / 56,09 (média 53,97; seed 42 = 55,13). Repartição s43/s53, média ± desvio de 5 subamostragens (LB; fora do corte): 1000/500 = 60,25 ± 0,47; 58,89. 900/600 = 60,29 ± 0,34; 58,97. 750/750 = 60,30 ± 0,34; 59,06. 600/900 = 59,98 ± 0,24; 58,76. 500/1000 = 59,59 ± 0,28; 58,41. Estimativa honesta da mistura 50/50: 60,3, não 60,72.

**Não executados** (rc -1 no manifest): E038 e E056 (saída fixa e checkpoints ausentes), E031 e E030 (receita não documentada), E044 N2 (artefatos apagados), E054/E055 (γ_k* não documentados).

**Decisão:** candidato = `keep/pool_s43_s53_submit.h5ad` (SHA-256 `b558838d…`, 1.500 × 32.285), mantido sem score oficial porque a submissão está bloqueada; manter 750/750. p64k16 não substitui a base.

## E066 — Grid genes de entrada × componentes do PCA (2026-11-09, pré-registro)

**Hipótese:** 512 genes e PCA 32D (herdados do E028) não são ótimos para E10.5; outra combinação de genes (variância alta em E8.5+E9.5) × dimensão latente do Nyström-PCA melhora o LB local.

**Desenho (declarado antes dos resultados):** grade 4 × 8 = 32 configurações: `--input-genes` ∈ {256, 512, 1024, 2048} × `--latent-dim` ∈ {8, 16, 24, 32, 48, 64, 96, 128}. Fixos: Nyström-RBF com 256 landmarks, K=32, small, γ de magnitude 2 global, β=0, 1.500 células, `--seed 42` (dados). O γ do kernel escala como 0,002·512/G (largura comparável com G genes padronizados). O perfil γ por grupo do E060 não entra porque depende do K-means de 512/32. Cada configuração roda com 3 seeds de modelo (42, 43, 53), porque no E064 a seed sozinha moveu o score de 49,8 a 58,8.

**Critério:** média do total (`score_e105_local`, escala LB) nas 3 seeds; desvio e mínimo também reportados. Referência interna: g512/p32. Sanidade: g512/p32 s43 β=0,001 deve dar 57,68 (E064 `j_s43_g2`). Uma configuração só substitui a base se a média superar a de g512/p32 por mais que o DP entre seeds.

**Execução:** `outputs/population_transformer/E066/run_grid.sh` (lib = cópia do E064 com caminhos E066; manifesto `manifest.jsonl`); tabela `table.py` → `table.md`/`table.json`.

## E067 — Outros métodos de redução de dimensionalidade (2026-11-09, pré-registro)

**Hipótese:** um encoder diferente do Nyström-RBF+PCA gera um espaço latente onde o Transformer de grupos extrapola melhor para E10.5. (E062 já mostrou PCA linear −4,4 contra Nyström.)

**Desenho:** novos `--encoder`: `ica` (FastICA), `fa` (análise fatorial), `nystrom_laplacian` (kernel laplaciano), `isomap`, `umap`, `autoencoder` (MLP determinístico em CPU, latente padronizado), além de `nystrom` e `linear`. Todos usam o mesmo decoder ridge latente → 32.285 genes. Config fixa g512/p32, K=32, small, γ=2, β=0, seeds 42/43/53; critério igual ao do E066 (média de 3 seeds frente ao `nystrom` do E066). Código e testes: `nonlinear_pca.py`, `tests/test_encoders.py`.

### E066/E067 — Resultados (2026-11-09)

Execução: 96 + 21 rodadas, todas com rc 0; sanidade g512/p32 s43 β=0,001 = 57,6843 (igual ao E064). Tabelas completas em `outputs/population_transformer/E066/table.md`, `table_max.md` e `E067/table.md`, `table_max.md`. LB local, γ=2 global, β=0, sem perfil por grupo.

**E066 (média de 3 seeds):** base g512/p32 = **55,85 ± 2,69** (52,79/57,84/56,93), a melhor média; seguem g256/p48 53,71 ± 4,65, g2048/p128 53,51 ± 0,55, g256/p32 53,41. Poucos componentes (8–16) pioram: 44–51. **Melhor rodada isolada:** g256/p48 s42 = **59,06** (51,0/57,2/66,1/60,8), +1,2 sobre a melhor base (g512/p32 s43 57,84), com ganho principal no variograma (+4,7); as outras seeds dessa configuração deram 50,71 e 51,35.

**E067 (g512/p32, média de 3 seeds):** fa 55,14 ± 0,86; nystrom_laplacian 53,92; autoencoder 53,69 ± 3,50; isomap 52,61; ica 52,19; linear 51,56; umap 51,13. Nenhum supera o Nyström-RBF (55,85). Melhor rodada isolada: autoencoder s43 = 57,60 (51,8/57,5/61,3/59,4); fa tem o menor desvio entre seeds (0,86).

**Conclusão:** pelo critério pré-registrado (média), nenhuma configuração substitui g512/p32 Nyström-RBF. Pelo máximo, g256/p48 s42 (59,06) é a melhor rodada já vista sem perfil γ por grupo, mas 1 de 3 seeds; não validada fora do corte. **Decisão:** pendente do responsável (validar g256/p48 s42 fora do corte, β pequeno, mistura).

## E068–E074 — Exploração autônoma de encoders, γ e β (2026-11-09/10)

Mandato do responsável (2026-11-09): explorar livremente métodos de redução, nº de componentes, nº de genes, β e γ (magnitude global), **sem mudar a estratégia** (Transformer de grupos K=32 small, decoder ridge, 1.500 células; sem perfil γ por grupo, sem mistura). Meta: > 61 no LB local. Avaliação: `score_e105_local` (idêntico ao T1:val); finalistas também no hold-out fora do corte (E072). Código: mesmo estado do E066/E067 (não commitado) + flags `--ae-*` (hidden, epochs, layers, noise, lr, dropout) em run_e029/run_e031; `tests/test_encoders.py` (20 testes) passa. Saídas em `outputs/population_transformer/E0xx/` (scripts `run_*.sh`, `manifest.jsonl`, `scores/`, `logs/`). Dados: E8.5/E9.5 para treino (seed de dados 42), alvo E10.5 do LB. Curvas γ: `python3 outputs/population_transformer/gcurve.py E068 E068b ...`.

### E068 / E068b / E068c — γ e β em checkpoints salvos (só inferência)
- E068: γ ∈ {1,5; 2; 2,5; 3} × β ∈ {0; 0,001; 0,003} em 12 checkpoints (E066/E067). Sanidade: 59,06 e 57,84 reproduzidos. **β > 0 sempre piora** (−0,1 a −0,3). Modelos de 256 genes sobem com γ: g256_p48_s42 γ3 = **60,83** (γ2,5 60,70); g512/g2048 pioram com γ > 2.
- E068b: γ ∈ {3,5; 4; 5} em 8 checkpoints: ótimo em γ≈3 (exceto AE: ae_s43 γ3,5 59,78); γ ≥ 4 piora tudo.
- E068c: γ ∈ {2,5; 3; 3,5} em todos os 21 checkpoints g256 restantes: nenhum > 60,83; a seed domina (g256_p48: s42 60,8, s43/s53 ≈ 51–52).

### E069 — Grid do autoencoder (512 genes, γ2, β0)
latent {16,32,48,64} × hidden {128,256,512,1024} × epochs {200,400} × seeds {42,43,53} = 96 rodadas (rc 0; sanidade ae_p32_h256_e200 s43 = 57,60). Tabelas `E069/table.md`, `table_max.md`. Melhor média: **ae_p48_h256_e200 58,83 ± 3,70** (58,73/55,19/62,58), > Nyström g512/p32 (55,85). Melhores rodadas: ae_p48_h256_e200 s53 62,58; ae_p48_h512_e200 s42 61,37.

### E070 — Novas seeds Nyström (44–51), γ {2; 2,5; 3}
g256_p48, g256_p32, g256_p24, g512_p32: máximo 56,93 (g512_p32 s46 γ3). Confirma que g256_p48 s42 (60,83) foi seed favorável.

### E071 — γ {2,5; 3; 3,5} nos 10 melhores AE do E069
Sanidade γ2 = 61,37 reproduzido. ae_p48_h512_e200_s42 γ3 = **62,99**; ae_p48_h256_e200_s42 γ3 = 62,46. γ3 é o melhor na maioria; γ3,5 só ajuda ae_p64_h128_e400_s43 (60,84).

### E073 — Seeds para AE latent 48 (hidden 256/512, 200 épocas), γ {2,5; 3; 3,5}
Seeds 43, 53 (checkpoints E069) + 44–51 novas.
| Config | γ | n | média | máx |
|---|---|---|---|---|
| ae_p48_h256_e200 | 3,0 | 10 | **60,28** | **64,94** (s53) |
| ae_p48_h256_e200 | 3,5 | 10 | 59,63 | 63,98 |
| ae_p48_h256_e200 | 2,5 | 10 | 59,01 | 64,56 |
| ae_p48_h512_e200 | 2,5 | 10 | 56,31 | 58,76 |
| ae_p48_h512_e200 | 3,0 | 10 | 55,92 | 57,68 |
Por seed (h256, γ3): 43 57,07 · 44 63,46 · 45 56,32 · 46 54,75 · 47 64,18 · 48 62,90 · 49 59,60 · 50 58,53 · 51 61,07 · 53 64,94 (+ s42 62,46 do E071 → 11 seeds, média 60,48). 6 de 11 seeds > 61. h512 só é bom na s42.

### E074 — Fase B em torno de ae_p48_h256_e200 (seeds 42/43/53[/44], γ3)
2 camadas 56,88; ruído 0,05 55,12; dropout 0,1 56,16; lr 3e-4 56,94; latent 40 53,51; latent 56 54,43 (médias de 3 seeds) — todas abaixo da base nas mesmas seeds (61,49). Com a seed 44 (4 seeds): base 61,98; lr 3e-4 56,91; ruído 56,37; 2 camadas 56,23; dropout 56,06; latent 56 55,02; latent 40 53,04. Nenhuma variação adotada.

### E072 — Hold-out fora do corte dos finalistas
Regeneração (LB reproduzido exatamente) + `E072/holdout_score.py` (cópia do E064, 3 folds de ≤3.000 células E10.5 fora do alvo do LB). Primeira execução falhou (conflito de variável `F` no script; nada gerado), corrigida e reexecutada.
| Finalista | LB | Hold-out (média 3 folds) | DE/Dir/MMD/Vario (LB) |
|---|---|---|---|
| ae_p48_h256_e200 s53 γ3 | **64,94** | **63,85** | 52,9/63,8/75,7/65,3 |
| ae_p48_h256_e200 s53 γ2,5 | 64,56 | 63,77 | 52,6/64,6/74,7/64,4 |
| ae_p48_h512_e200 s42 γ3 | 62,99 | 62,82 | 50,4/60,7/69,5/71,8 |
| ae_p48_h256_e200 s42 γ3 | 62,46 | 62,08 | 52,0/58,6/71,8/66,4 |
| Nyström g256_p48 s42 γ3 | 60,83 | 60,64 | 53,4/56,8/67,1/65,7 |
| Nyström g512_p32 s43 γ2 | 57,84 | 57,34 | 50,4/57,3/65,6/56,1 |
| ae_p48_h256_e200 s43 γ3 | 57,07 | 56,74 | 48,0/55,2/63,4/61,3 |
Referência (E064 hold-out): E060 oficial 57,63. O hold-out acompanha o LB (diferença ≤ 1,1), logo o ganho não é sobreajuste às 1.249 células do alvo.

**Conclusão:** trocar o encoder Nyström-RBF (512/32) por um autoencoder (512 genes, latente 48, hidden 256, 200 épocas) e subir γ global de 2 para 3 (β = 0) eleva a média por seed de 55,85 para 60,28 e o melhor modelo para 64,94 (hold-out 63,85), sem mudar a estratégia. Meta > 61 atingida (6 de 11 seeds). **Limitações:** seleção de seed feita no LB local (hold-out é da mesma amostra E10.5); variância entre seeds continua alta (54,8–64,9). **Decisão:** candidato a submissão = ae_p48_h256_e200 s53 γ3 (aguarda aval do responsável).

## E075 — Estratégia 1: treino com E8.5→E9.5 e E9.5→E10.5 e rollout autorregressivo até E12.5 (2026-11-10)

**Decisão do responsável (não alterar):** usar exatamente a melhor configuração do LB local E10.5 (ae_p48_h256_e200 s53 γ3, 64,94; E073/E072), retreinada com as duas transições reais, e prever E12.5 em dois passos (E10.5 real → E11.5 previsto → E12.5 previsto). O responsável submete; nada foi submetido.

**Hipótese:** com E10.5 como alvo de treino, o mesmo Transformer de grupos aprende uma transição média de 1 dia que, aplicada duas vezes a partir do E10.5 real, gera uma população E12.5 plausível. Não há como medir E12.5 localmente.

**Estado do código:** branch `togs`, base `c9f5f11` com as alterações não commitadas do E066–E074; novo script `src/scripts/run_e075_rollout_e125.py` (não commitado). Reusa `read_partition`/`seed_all`/`ARCHITECTURES` (E028), `group_state`/`state_loss`/`generate_zero_weighted` (E029), `scale_prediction` (γ, E031/E040), `normalize_log1p_cp10k`, `build_encoder("autoencoder")` e `validate_task1_output`. A única lógica nova é `fit_multi`: cópia do `fit_model` do E029 (mesmo modelo, AdamW 1e-3/wd 1e-4, dropout 0,05, 250 épocas, paciência 25, `torch.manual_seed(model_seed)`) com loss = média da `state_loss` das duas transições e validação = média das duas.

**Configuração:** encoder autoencoder, 512 genes de entrada (maior variância), latente 48, hidden 256, 1 camada, 200 épocas, ruído 0, lr 1e-3; decoder ridge 0,01; K-means K=32; Transformer small (64/4/2); `--seed 42` (dados, encoder, K-means, geração), `--model-seed 53`; γ=3 e β=0 **em cada passo** (in-sample, passo 1 e passo 2); 1.500 células na saída.

**Dados e partições:** E8.5 e E9.5 com os mesmos sorteios do original (`read_partition` seeds 42 e 43, 1.024 treino / 256 validação); E10.5 (`data/E105.h5ad`) seed 44, 1.024 / 256. Seleção de genes, padronização, encoder, decoder ridge e K-means ajustados nas células de treino dos **três** estágios (antes: E8.5+E9.5; flag `--encoder-stages e85_e95` mantém a opção antiga, não usada). Pares de treino: estado E8.5→E9.5 e E9.5→E10.5 (células de treino); validação: os mesmos pares nas células de validação. Nenhum pareamento celular.

**Contexto do modelo (documentado a pedido):** o modelo da melhor configuração é o `GroupTransitionTransformer` (`nonlinear_pca.py`), markoviano: a entrada é só o estado de grupos do estágio de origem (proporção, 48 centros, 48 dispersões, flag de vazio por grupo), **sem codificação de tempo e sem estado anterior**. `token_features` de `temporal.py` ([primeiro, anterior] + tempos) pertence ao `PopulationTransformer` antigo (E018–E021) e não está nesse caminho. Logo não houve tempos a estender nem janela de contexto a deslocar: cada passo usa apenas o estado do estágio imediatamente anterior, e os passos têm 1 dia como no treino (8,5→9,5→10,5 e 10,5→11,5→12,5).

**Inferência:**
1. Sanidade in-sample: E9.5 (pool de 5.000, `read_partition` seed 1042, igual ao `--final-e10`) → E10.5, 1.500 células.
2. Passo 1: E10.5 real (pool de 16.667 células, seed 1042) → E11.5 previsto, 5.000 células. O pool foi aumentado para manter a razão pool/saída ≈ 3,3 do original (5.000→1.500), porque a amostragem de âncoras é sem reposição.
3. Passo 2: as 5.000 células E11.5 previstas (já em log1p(CP10k)) passam pelo mesmo pipeline de entrada das reais (genes selecionados → padronização do treino → encoder → K-means → `group_state`) → E12.5 previsto, 1.500 células (pool 5.000 → 1.500, como no original).
O suporte de grupo de `generate_zero_weighted` vem do estágio de origem (E9.5 treino; E10.5 treino; E11.5 previsto); com β=0 ele não tem efeito (zeros da âncora ficam zero).

**Formato E12.5:** `outputs/analysis/e105_local_lb/panels_index.json` (cópia do `index.json` oficial, 2026-10-27), painel `T1:test` "T1 · test (E12.5)": 638 ≤ células ≤ 5.118, 32.285 genes com `genes_sha256` `807549e15be01989` (mesma ordem do T1:val e de E8.5/E9.5/E10.5), sem `obs`/`obsm` obrigatórios. Saída `.h5ad` como nas submissões E10.5. 1.500 células está dentro do limite.

**Comandos:**
```
uv run --no-sync python -m src.scripts.run_e075_rollout_e125 --output-dir outputs/population_transformer/E075/smoke --epochs 3 --ae-epochs 2 --step1-pool-cells 2500 --e115-cells 1200 --n-cells 700 --final-source-pool-cells 1500   # smoke
uv run --no-sync python -m src.scripts.run_e075_rollout_e125 --output-dir outputs/population_transformer/E075/run   # padrões = configuração acima
uv run --no-sync python -m src.scripts.score_e105_local --out-dir outputs/population_transformer/E075/scores e075_insample_e105=outputs/population_transformer/E075/run/e10_5_insample_small_zero_0_1500.h5ad
```
(todos sob `systemd-run --user --scope -p MemoryMax=20G`; logs em `E075/logs/`; validação estrutural em `E075/validation.json`.) Execução completa em ~42 s. Rodada duas vezes: SHA-256 dos três `.h5ad` idênticos (determinístico).

**Treino:** melhor época 72 de 98 (parada por paciência); val loss média 0,3880 (E8.5→E9.5 0,1981; E9.5→E10.5 0,5780). Referência: checkpoint original E069 s53 (só E8.5→E9.5, encoder de 2 estágios) val 0,3836 — escalas não comparáveis exatamente porque o encoder mudou.

**Validação estrutural (relida do disco):** E12.5 `e12_5_rollout_small_zero_0_1500.h5ad`: 1.500 × 32.285, float32, finito, não negativo, ordem de genes igual à oficial (SHA `807549e15be01989`, igual ao T1:test), 1.500 perfis únicos, CP10k com erro máximo 0,0054, faixa 0–9,18 (E10.5 real: 0–7,78). SHA-256 do arquivo `2b73bedf1b57240ee611efbf66e9a78b3d00147b88d4387a4a2c54f9b9f551f4`. E11.5 `e11_5_pred_5000.h5ad`: 5.000 × 32.285, mesmas verificações OK, SHA `ed6ebbf6…`. In-sample `e10_5_insample_small_zero_0_1500.h5ad` SHA `db7b407d…`.

**Sanidade in-sample (NÃO é validação; E10.5 foi alvo de treino):** LB local T1:val = **73,92** (DE 65,89 / direção 73,66 / MMD 82,73 / variograma 71,05). Referências fora da amostra: mesma configuração sem E10.5 no treino 64,94; `copy_last` 50.

**Estatísticas de distribuição** (células E10.5 real = 5.000 aleatórias do pool; grupos = mesmo encoder + K-means):

| População | Média log1p | Fração de zeros | Genes detectados/célula | Mediana dos não zeros | Máx | Células com máx > 7,78 |
|---|---|---|---|---|---|---|
| E9.5 real (treino) | 0,119 | 0,880 | 3.891 | 0,83 | 6,81 | 0 |
| E10.5 real | 0,107 | 0,908 | 2.963 | 1,03 | 7,78 | 0 |
| E10.5 in-sample previsto | 0,111 | 0,881 | 3.830 | 0,80 | 8,79 | — |
| E11.5 previsto | 0,090 | 0,910 | 2.922 | 0,85 | 9,16 | 871 / 5.000 |
| E12.5 previsto | 0,057 | 0,904 | 3.103 | 0,42 | 9,18 | 737 / 1.500 |

Proporções por grupo (L1): E9.5→E10.5 real 1,27; E10.5 real→E11.5 previsto 0,95; E10.5 real→E12.5 previsto 1,17. Grupos dominantes: E10.5 real 11 (0,18), 5 (0,12), 29 (0,10); E11.5 previsto 11 (0,27), 0 (0,17), 10 (0,13); E12.5 previsto 24 (0,27), 13 (0,14), 17 (0,11). Tabela completa em `E075/run/report.json`.

**Achado (diagnóstico, não muda a estratégia):** com γ=3, `scale_prediction` (log-proporção com piso 1e-8) põe ~100% da massa prevista em grupos vazios ou quase vazios na origem (in-sample: 13/28/14, todos vazios; passo 1: grupo 16 = 0,92 com 2 células na origem; passo 2: 22/30 = 0,90, vazios). `generate_zero_weighted` zera grupos sem células e renormaliza, então a composição realizada vem do resto minúsculo da distribuição. Conferido no checkpoint original do 64,94 (`run_e031 --predict-only`, `E075/diag_e073/`): mesmo comportamento (19/30 = 1,0, vazios). É propriedade da configuração escolhida, não do rollout.

**Limitações:** (1) o erro se acumula no rollout: o passo 2 parte de células previstas, e nenhum passo E11.5/E12.5 pode ser medido; (2) a degradação já é visível: a mediana dos não zeros cai 1,03 → 0,85 → 0,42 e ~49% das células E12.5 têm um gene acima do máximo real do E10.5 (perfis dominados por um gene após CP10k), indício de que a mudança decodificada aplicada duas vezes com γ=3 desloca a forma da distribuição; (3) com β=0 os zeros das âncoras nunca são ativados, logo a esparsidade não pode cair abaixo da das âncoras; (4) uma seed (53), escolhida no LB do E10.5, com alta variância entre seeds (E073: 54,8–64,9); (5) o encoder agora inclui E10.5, então o checkpoint não é o mesmo do 64,94 nem tem o score fora da amostra dele; (6) o uso de E10.5 no treino depende do opt-in P3 na plataforma (ver `DATA_POLICY.md`, D013).

**Artefatos (git-ignored):** `outputs/population_transformer/E075/run/` (`e12_5_rollout_small_zero_0_1500.h5ad`, `e11_5_pred_5000.h5ad`, `e10_5_insample_small_zero_0_1500.h5ad`, `small_checkpoint.pt`, `small_history.json`, `config.json`, `report.json`), `E075/scores/e075_insample_e105.json`, `E075/validation.json`, `E075/logs/`, `E075/smoke/`, `E075/diag_e073/`.

**Conclusão/decisão:** arquivo E12.5 gerado e estruturalmente válido para o painel T1:test; pronto para o responsável decidir a submissão. Não há métrica para E12.5; os indícios de degradação no passo 2 (mediana dos não zeros, perfis dominados por um gene) devem pesar na escolha entre as 2 submissões finais.

## E076 — γ por passo num rollout de 2 passos com verdade conhecida (2026-11-10, só inferência)

**Motivação:** no E075, γ=3 nos dois passos degradou o E12.5 (células com gene acima do máximo real 5% → 17% → 49%; fração mediana do gene dominante 2,2% → 6,3% → 23,5%). γ=3 foi ajustado para um passo só. Aprovado pelo responsável; nenhum retreino.

**Hipótese:** num proxy com alvo real (E8.5 → E9.5 previsto → E10.5 previsto), γ=3 em ambos os passos é pior que um γ menor no segundo passo (ou em ambos).

**Desenho:** checkpoint original do 64,94 (`E069/train/ae_p48_h256_e200_s53`, treinado só em E8.5→E9.5); encoder/K-means reconstruídos como no `run_e031` (E8.5+E9.5, seed 42). Passo idêntico ao E075 (`rollout_step`, fatorado de `run_e075_rollout_e125.py` sem mudar o comportamento: os 3 `.h5ad` do E075 foram regenerados com SHA-256 idêntico). Pool E8.5 real de 16.667 células (seed 1042) → 5.000 E9.5 previstas → 1.500 E10.5; células previstas passam por genes → padronização do treino → encoder → K-means → `group_state`. β=0, `--seed 42`, device auto (CUDA). Grade γ (passo 1/passo 2): 3/3, 3/2, 3/1, 2/2, 2/1, 1,5/1,5, 1/1. Referência: passo único E9.5 real → E10.5, γ=3. Avaliação: `score_e105_local` (LB T1:val) e hold-out fora do corte do E072 (3 folds de ≤3.000 células).

**Sanidade:** a referência é **bit a bit idêntica** ao arquivo regenerado do 64,94 (`E072/gen/ae256_s53_mg3`) e dá LB 64,94 / hold-out 63,85 (iguais ao E072). **Falha registrada:** a primeira execução forçou CPU e a referência deu 64,41 (arquivo diferente): o original roda o Transformer em CUDA, e com γ=3 a composição realizada depende de restos minúsculos de proporção (ver achado do E075), então diferenças numéricas CPU/GPU mudam a amostragem. Corrigido para `--device auto`; saídas da tentativa em CPU guardadas em `E076/cpu_attempt/`.

**Resultados** (LB local; DE/Dir/MMD/Vario na escala LB; diagnósticos no E10.5 previsto; "> máx" = % de células com algum gene acima do máximo do E10.5 real, 7,84; fração do gene dominante = max/soma de expm1 por célula):

| γ passo1/passo2 | LB | DE/Dir/MMD/Vario | Hold-out (média 3) | > máx | Fração dominante mediana / p90 | Mediana dos não zeros |
|---|---|---|---|---|---|---|
| ref. 1 passo γ3 | **64,94** | 52,9/63,8/75,7/65,3 | 63,85 | 5,1% | 2,2% / 14,9% | 0,741 |
| 3/3 | 54,23 | 50,1/56,5/54,7/55,8 | 54,11 | 14,3% | 4,6% / 32,1% | 0,582 |
| 3/2 | 59,01 | 48,9/57,0/66,6/62,9 | 58,99 | 4,7% | 3,1% / 15,4% | 0,693 |
| 3/1 | 58,11 | 47,6/56,3/66,6/60,9 | 58,44 | 1,0% | 2,0% / 8,7% | 0,766 |
| 2/2 | **59,25** | 47,8/57,3/67,2/64,1 | **59,47** | 4,3% | 2,3% / 11,9% | 0,725 |
| 2/1 | 56,40 | 47,2/56,7/62,8/57,9 | 56,81 | 0,5% | 1,7% / 6,3% | 0,789 |
| 1,5/1,5 | 58,37 | 48,7/58,4/65,8/59,4 | 58,61 | 1,5% | 1,8% / 7,9% | 0,761 |
| 1/1 | 53,53 | 46,8/56,0/57,2/53,3 | 53,79 | 0,3% | 1,5% / 4,4% | 0,800 |

E9.5 intermediário previsto (limiar = máximo do E9.5 real, 6,90): γ1=3: 1,9% > máx, fração dominante 1,7%/5,5%, mediana dos não zeros 0,816; γ1=2: 0,7%, 1,5%/3,8%, 0,817; γ1=1,5: 0,4%, 1,5%/3,1%, 0,809; γ1=1: 0,1%, 1,4%/2,6%, 0,820.

Mesmos diagnósticos (limiar 7,84): E10.5 real (5.000 células) 0,0%, 1,8%/7,6%, 1,037; E075 in-sample E10.5 3,1%, 2,4%/4,4%, 0,795; **E075 E11.5 previsto 16,2%, 6,3%/34,3%, 0,850; E075 E12.5 previsto 46,3%, 23,5%/79,5%, 0,417.**

**Leitura:** no proxy, γ=3/3 perde ~10,7 pontos frente ao passo único e é a pior combinação junto com 1/1. O MMD é o componente que mais cai (75,7 → 54,7), acompanhado pela inflação do gene dominante. As melhores combinações de 2 passos ficam empatadas dentro de ~0,5 ponto no LB e no hold-out: 2/2 (59,25 / 59,47), 3/2 (59,01 / 58,99), 1,5/1,5, 3/1. O LB e o hold-out concordam na ordem do topo. γ total "efetivo" ≈ 4–5 sobre dois passos parece melhor que 6 (3+3) ou 2 (1+1).

**Limitações:** proxy com um único checkpoint e uma seed; o deslocamento E8.5→E10.5 não é o mesmo que E10.5→E12.5; o proxy usa o checkpoint treinado numa transição, enquanto o E075 usa um checkpoint treinado em duas; a diferença entre 2/2, 3/2 e 1,5/1,5 (≤0,9) está na ordem do ruído de subamostragem visto no E064 (±0,3–0,5); escolher γ por este proxy ainda é seleção no alvo E10.5 (LB), atenuada pelo hold-out concordante.

**Comandos** (sob `systemd-run --user --scope -q -p MemoryMax=20G`):
```
uv run --no-sync python -m src.scripts.run_e075_rollout_e125 --output-dir outputs/population_transformer/E076/e075_refactor_check   # SHA idêntico ao E075, depois apagado
uv run --no-sync python -m src.scripts.run_e076_gamma_rollout_proxy --output-dir outputs/population_transformer/E076/run
uv run --no-sync python -m src.scripts.score_e105_local --out-dir outputs/population_transformer/E076/scores <nome>=<E076/run/*.h5ad> ...
HOLDOUT_OUT=outputs/population_transformer/E076/holdout PYTHONPATH=src/scripts:src:. uv run --no-sync python outputs/population_transformer/E072/holdout_score.py <nome>=<arquivo> ...
```

**Artefatos (git-ignored):** `outputs/population_transformer/E076/run/` (8 `.h5ad` de 1.500 células, `report.json`, `config.json`), `E076/scores/`, `E076/holdout/`, `E076/logs/`, `E076/cpu_attempt/`. Código: `src/scripts/run_e076_gamma_rollout_proxy.py` (novo); `run_e075_rollout_e125.py` com `group_support_of`/`rollout_step` fatorados em nível de módulo (comportamento idêntico).

**Decisão:** nenhuma ainda; o γ para o E12.5 é decidido pelo responsável. O arquivo E12.5 do E075 (γ 3/3) não foi regenerado.

## E077 — E12.5 com γ 3/2, 3/1 e 2/2 a partir do checkpoint do E075 + comparação visual (2026-11-10, só inferência)

**Motivação:** o E076 mostrou, no proxy, γ 3/3 em 2 passos ≈ 54 e 3/2, 2/2, 3/1 ≈ 58–59. Aprovado pelo responsável: regerar o E12.5 com essas três combinações e comparar diagnósticos e projeções. Nada retreinado, submetido ou commitado; o E12.5 3/3 do E075 ficou intacto e serve de 4ª referência.

**Código:** `run_e075_rollout_e125.py` ganhou `--load-checkpoint` (carrega o `small_checkpoint.pt` em vez de treinar; encoder/K-means são reconstruídos de forma determinística) e `--step-gammas G1 G2`. O padrão não muda: sem a flag, `step_gammas` não entra no `uns`. Sanidade: com `--load-checkpoint` e sem `--step-gammas`, os 3 `.h5ad` do E075 saíram com SHA-256 idêntico. Novo `src/scripts/analyze_e077_rollout_umap.py` (validação, tabela, UMAP/PCA). Usa `umap-learn` 0.5.12 e `matplotlib` 3.11.1, já instalados (sem `uv add`).

**Execução:** checkpoint `E075/run/small_checkpoint.pt` (SHA-256 `82ec899e…`; cópia `E077/e075_small_checkpoint_used.pt`). `--device auto` (CUDA), `--seed 42`, pool E10.5 de 16.667 → 5.000 E11.5 → 1.500 E12.5, β=0. O E11.5 com γ1=3 (3/2 e 3/1) tem matriz idêntica à do E075 (o arquivo difere só no `uns`). Os `.h5ad` in-sample das pastas E077 foram apagados porque são iguais ao do E075.

**Validação E12.5 (painel T1:test):** os três novos arquivos têm 1.500 × 32.285, float32, finito, não negativo e ordem de genes oficial.

| γ | Arquivo | SHA-256 |
|---|---|---|
| 3/3 (E075) | `outputs/population_transformer/E075/run/e12_5_rollout_small_zero_0_1500.h5ad` | `2b73bedf1b57240ee611efbf66e9a78b3d00147b88d4387a4a2c54f9b9f551f4` |
| 3/2 | `outputs/population_transformer/E077/g3_g2/e12_5_rollout_small_zero_0_1500.h5ad` | `16813590c0f6c7aa245230c551592996eaa1da8c61b5b10f6febd92404e68a8b` |
| 3/1 | `outputs/population_transformer/E077/g3_g1/e12_5_rollout_small_zero_0_1500.h5ad` | `8adf8217e44c25a2a2f47d89870d08af74efd7f2ebd1e7edfc919d3d669df5f4` |
| 2/2 | `outputs/population_transformer/E077/g2_g2/e12_5_rollout_small_zero_0_1500.h5ad` | `b39f37d3ebd99640094a56a99c1689b712d92aaf3c243e89b54b2a86249de6f8` |

**Diagnósticos** (reais = 5.000 aleatórias por estágio, seed 2077; limiar = máximo do E10.5 real, 7,84):

| Métrica | E8.5 | E9.5 | E10.5 | E11.5 γ1=3 | E12.5 3/3 | E12.5 3/2 | E12.5 3/1 | E11.5 γ1=2 | E12.5 2/2 |
|---|---|---|---|---|---|---|---|---|---|
| % células com gene > máx E10.5 | 0,0 | 0,0 | 0,0 | 16,2 | 46,3 | 34,0 | 29,3 | 2,9 | 33,8 |
| % zeros (matriz) | 87,9 | 87,8 | 90,9 | 91,0 | 90,4 | 90,5 | 90,7 | 90,3 | 90,2 |
| % zeros por célula (mediana) | 88,1 | 88,0 | 91,1 | 91,1 | 90,5 | 90,7 | 90,8 | 90,2 | 90,1 |
| Fração do gene dominante, mediana % | 1,42 | 1,34 | 1,79 | 6,29 | 23,50 | 14,40 | 8,51 | 3,17 | 12,54 |
| Fração do gene dominante, p90 % | 2,29 | 2,17 | 7,22 | 34,28 | 79,46 | 66,27 | 63,15 | 12,38 | 67,31 |
| Mediana dos não zeros | 0,81 | 0,82 | 1,04 | 0,85 | 0,42 | 0,56 | 0,70 | 0,89 | 0,60 |
| Genes detectados/célula | 3.914 | 3.945 | 2.932 | 2.922 | 3.103 | 3.070 | 3.006 | 3.147 | 3.164 |

(O E11.5 de 3/3, 3/2 e 3/1 é a mesma matriz.)

**Projeções:** PCA(50) e UMAP (n_neighbors 15, min_dist 0,1, random_state 0) ajustados só em 3.000 células reais por estágio (512 genes e padronização do E075); as células previstas (1.500 por população) entram por `transform()`. Figuras: `outputs/population_transformer/E077/e077_umap_grid.png`, `e077_umap_real_only.png`, `e077_pca_grid.png`, `e077_pca_real_only.png`. Centroides em `E077/report.json`.

**O que as figuras mostram:**
- PCA: E8.5 e E9.5 reais se sobrepõem; o E10.5 real se desloca para PC1 negativo e PC2 positivo, inclusive num braço superior esquerdo. As previsões continuam nessa direção. Distância do centroide 2D ao centroide do E10.5 real: E11.5 γ1=3 ≈ 3,6 e γ1=2 ≈ 1,5; E12.5 3/3 ≈ 8,0, 2/2 ≈ 6,2, 3/2 ≈ 6,1, 3/1 ≈ 5,0. Em todas as combinações, parte das células previstas (E11.5 e E12.5) cai numa região sem células reais (PC1 ≈ 0–20, PC2 ≈ 10–18); no 3/3 o E12.5 forma também uma ponta compacta além do extremo do braço superior.
- UMAP: as células previstas caem sobre as ilhas ocupadas pelo E10.5 real (as âncoras são células E10.5), com poucos pontos isolados entre ilhas. O E12.5 3/3 desloca peso para a ilha inferior e a ilha esquerda (centroide y 2,8 vs 4,5 do E10.5); o 3/1 fica mais perto do centroide do E10.5. O UMAP com `transform()` projeta células fora da distribuição na ilha mais próxima, então não mostra a região vazia que o PCA revela.

**Leitura:** reduzir o γ do passo 2 diminui a inflação do gene dominante (mediana 23,5% → 14,4% → 8,5% para γ2 = 3/2/1) e o deslocamento no PCA. Ainda assim, todas as combinações ficam muito acima do E10.5 real (1,8% / p90 7,2%) e com ≥29% das células acima do máximo real. O 2/2 tem o E11.5 mais limpo (2,9%), mas o passo 2 o leva a 33,8%, praticamente igual ao 3/2.

**Limitações:** comparação descritiva, sem métrica com verdade para E12.5; a ordem do E076 (proxy) é a única evidência quantitativa; UMAP `transform()` é enganoso para células fora da distribuição (por isso o PCA); os limiares usam o E10.5, não um E12.5 real.

**Comandos** (sob `systemd-run --user --scope -q -p MemoryMax=20G`):
```
uv run --no-sync python -m src.scripts.run_e075_rollout_e125 --output-dir outputs/population_transformer/E077/check_g3_g3_default --load-checkpoint outputs/population_transformer/E077/e075_small_checkpoint_used.pt   # SHA = E075; .h5ad apagados
uv run --no-sync python -m src.scripts.run_e075_rollout_e125 --output-dir outputs/population_transformer/E077/g3_g2 --load-checkpoint outputs/population_transformer/E077/e075_small_checkpoint_used.pt --step-gammas 3 2   # idem 3 1 → g3_g1, 2 2 → g2_g2
uv run --no-sync python -m src.scripts.analyze_e077_rollout_umap
```

**Artefatos (git-ignored):** `outputs/population_transformer/E077/` (`g3_g2/`, `g3_g1/`, `g2_g2/` com E11.5 e E12.5; PNGs; `table.md`; `report.json`; `logs/`).

**Decisão:** nenhuma; a escolha do E12.5 a submeter é do responsável.

## E078 — Correções da inflação de globinas: A (clip por gene) e B (γ=1 em grupos eritroides) (2026-11-10, só inferência)

**Motivação:** no E077, a inflação do gene dominante no E12.5 é quase toda Hbb-y/Hba-x: no 3/2, 356 das ~430 células com fração dominante >30% têm Hbb-y no topo, e nenhuma célula E10.5 real passa de 30%. Aprovado pelo responsável; sem retreino, submissão ou commit.

**Correções** (em `src/scripts/e078_fixes.py`):
- **A:** limita cada gene ao seu máximo no último estágio real do rollout (E9.5 no proxy, E10.5 na produção; `gene_max_from_h5ad` lê o CSC sem densificar) e renormaliza cada célula para CP10k + log1p. A renormalização reescala os outros genes para cima, então o processo é iterado (até 50 vezes) até nenhum valor passar do teto + 1e-4. Aplicado só na matriz final (E10.5 no proxy, E12.5 na produção), não no intermediário.
- **B:** γ por grupo (vetor do E054 em `scale_prediction`). Grupo eritroide = grupo K-means da origem do passo cuja mediana por célula da fração de contagens de globinas (Hbb-y, Hba-x, Hbb-bh1, Hba-a1, Hbb-bs, Hbb-bt, Hba-a2) é ≥5%. Esses grupos recebem γ=1; os demais, o γ do passo. Variante `B` aplica a regra às células de origem de cada passo (no passo 2, às previstas). Variante `B_ids` reaproveita no passo 2 as flags do passo 1.

**Código:**
- `rollout_step` ganhou `group_gamma_fn=None`.
- `run_e075_rollout_e125.py` ganhou `--clip-gene-max`, `--erythroid-gamma {none,per_step,step1_ids}`, `--erythroid-threshold`, `--erythroid-step-gamma`. O padrão segue bit a bit: os 3 `.h5ad` do E075 foram regenerados com SHA idêntico.
- `run_e076_gamma_rollout_proxy.py`: montagem do encoder/modelo fatorada em `build_original_pipeline`, sem mudança de saída.
- Novos: `run_e078_globin_proxy.py` e `analyze_e078_production.py`.

### Proxy (checkpoint do 64,94; E8.5 real → E9.5 previsto → E10.5 previsto; CUDA, seeds/pools do E076)

**Sanidade:** todos os braços `none` (passo único γ3, 3/2, 2/2, 3/1) dão matriz **idêntica** à do E076 e o mesmo score (64,94 / 59,01 / 59,25 / 58,11).

Fração eritroide = % de células com fração de globinas ≥5%; no E10.5 real (5.000 células) é 14,7%, com 14,4% das células tendo uma globina como gene de topo. A coluna "Clip %" é o % de valores cortados na 1ª passada.

| Run | LB | DE/Dir/MMD/Vario | Hold-out | > máx | Dominante med/p90 % | % topo globina | % eritroide | Clip % |
|---|---|---|---|---|---|---|---|---|
| 1 passo γ3 none | 64,94 | 52,9/63,8/75,7/65,3 | 63,85 | 5,1 | 2,2/14,9 | 2,6 | 3,2 | — |
| 1 passo γ3 A | 62,26 | 51,5/62,0/73,8/58,7 | 61,12 | 0,0 | 1,6/3,9 | 2,8 | 3,3 | 0,020 |
| 1 passo γ3 B | 63,95 | 51,5/63,3/74,1/65,1 | 63,06 | 3,3 | 2,1/12,5 | 1,9 | 2,3 | — |
| 1 passo γ3 A+B | 61,92 | 50,8/61,9/72,6/59,8 | 60,91 | 0,0 | 1,6/3,9 | 2,1 | 2,3 | 0,019 |
| 3/2 none | 59,01 | 48,9/57,0/66,6/62,9 | 58,99 | 4,7 | 3,1/15,4 | 2,5 | 5,4 | — |
| 3/2 A | 58,32 | 48,2/55,9/68,2/59,3 | 57,96 | 0,0 | 1,8/3,9 | 4,1 | 6,3 | 0,031 |
| 3/2 B | **60,28** | 49,8/57,6/68,2/64,8 | **60,26** | 5,3 | 3,2/15,8 | 2,4 | 5,4 | — |
| 3/2 A+B | 59,49 | 48,8/56,9/69,7/60,8 | 59,05 | 0,0 | 1,8/3,9 | 4,3 | 6,2 | 0,031 |
| 3/2 B_ids | 60,02 | 49,7/57,6/67,6/64,6 | 59,99 | 5,6 | 3,0/16,3 | 2,5 | 5,5 | — |
| 3/2 A+B_ids | 59,20 | 48,3/56,8/69,3/60,7 | 58,90 | 0,0 | 1,7/3,9 | 4,0 | 6,5 | 0,031 |
| 2/2 none | 59,25 | 47,8/57,3/67,2/64,1 | 59,47 | 4,3 | 2,3/11,9 | 2,2 | 4,3 | — |
| 2/2 A | 57,61 | 47,1/56,5/65,9/59,8 | 57,66 | 0,0 | 1,7/3,9 | 3,1 | 4,6 | 0,024 |
| 2/2 B | 59,95 | 48,2/58,2/68,0/64,9 | **60,29** | 4,6 | 2,3/11,9 | 1,6 | 3,5 | — |
| 2/2 A+B | 58,17 | 47,0/57,4/66,5/60,6 | 58,33 | 0,0 | 1,7/3,9 | 2,3 | 3,7 | 0,024 |
| 2/2 B_ids (= none) | 59,25 | 47,8/57,3/67,2/64,1 | 59,47 | 4,3 | 2,3/11,9 | 2,2 | 4,3 | — |
| 2/2 A+B_ids (= A) | 57,61 | 47,1/56,5/65,9/59,8 | 57,66 | 0,0 | 1,7/3,9 | 3,1 | 4,6 | 0,024 |
| 3/1 none = B = B_ids | 58,11 | 47,6/56,3/66,6/60,9 | 58,44 | 1,0 | 2,0/8,7 | 1,9 | 4,8 | — |
| 3/1 A = A+B = A+B_ids | 57,35 | 47,8/55,8/65,7/58,8 | 57,44 | 0,0 | 1,6/3,9 | 3,5 | 5,5 | 0,020 |

**Grupos eritroides no proxy:**
- O E8.5 real (origem do passo 1) não tem nenhum grupo eritroide, então B no passo 1 = none e B_ids = none.
- No passo 2, B marca só o grupo 16 do E9.5 previsto (269 células com γ1=3, mediana 7,1%; 244 com γ1=2, 6,3%).
- No passo único, o E9.5 real tem o grupo 16 eritroide (58 células, mediana 5,8%).
- Com γ2=1, B no passo 2 não muda nada (3/1).

**Leitura do proxy:**
- A piora o LB em todos os braços (−0,7 a −2,7; sobretudo o variograma) e o passo único (64,94 → 62,26).
- O teto do E9.5 corta o p90 da fração dominante para 3,9%, abaixo do E10.5 real (7,2%): no proxy, A corta demais, porque o máximo do E9.5 é menor que o do E10.5.
- B ajuda pouco: 3/2 +1,27 no LB e +1,27 no hold-out; 2/2 +0,70 e +0,82. No passo único, B piora 0,99.
- **Limitação central:** o proxy **não reproduz a patologia da produção**. Ele subestima eritroides (3–6% contra 14,7% real), e as globinas quase nunca são o gene de topo (2–4%). Logo o proxy mede o custo das correções, não o seu benefício contra a inflação de globinas.

### Produção E12.5 (checkpoint do E075 via `--load-checkpoint`, `--step-gammas`, clip ao máximo do E10.5 real)

**Validação:** os 15 arquivos têm 1.500 × 32.285, float32, finitos, não negativos, ordem de genes oficial e contagem dentro do T1:test.

O limiar "> máx" = máximo global do E10.5 real (7,84 = Hbb-y). Nos braços com A, os 0,4–5,7% são células exatamente no teto do Hbb-y (diferença < 1e-3 por arredondamento); com tolerância de 1e-3, todos ficam em 0. A coluna "% células em grupos marcados (passo 2)" é o % de células de saída em grupos que a regra B marcou no passo 2. Referência E10.5 real: dominante 1,8/7,2, topo globina 14,4%, eritroide 14,7%.

| Run | > máx | Dominante med/p90 % | % topo globina | % eritroide | % células em grupos marcados (passo 2) | Clip % | SHA-256 |
|---|---|---|---|---|---|---|---|
| 3/3 none (E075) | 46,3 | 23,5/79,5 | 57,1 | 68,1 | — | — | `2b73bedf…` |
| 3/2 none (E077) | 34,0 | 14,4/66,3 | 56,6 | 64,3 | — | — | `16813590…` |
| 3/2 A | 2,1* | 8,6/25,3 | 70,0 | 67,1 | — | 0,018 | `d864ef68ad8d80ba1ebb9fd4cdd38385bf7aa6b91e8e2c75668b822bf5302c71` |
| 3/2 B | 33,3 | 12,2/68,0 | 57,4 | 63,1 | 53,7 | — | `fda3351dd40aba54322d0284deb6bee05933c7a7d5844384c4eca3abc5b34c27` |
| 3/2 A+B | 2,4* | 8,3/25,3 | 69,3 | 66,9 | 53,7 | 0,015 | `3a09a7aee5cb7d035faf4388b3df4e82b4a51a2bbfda061f4c4702d5cdd2a9df` |
| 3/2 B_ids | 39,5 | 14,9/80,3 | 55,7 | 62,0 | 13,9 | — | `58d566f737a53d76bd00317cded1e1410d02332cc6843ec9a1f7d146aac2fbe8` |
| 3/2 A+B_ids | 5,7* | 9,0/25,3 | 68,5 | 66,5 | 13,9 | 0,017 | `3d93c2cf361af4291f8504a15713e6eaba94c34e726a50952396cc88d40d4b3e` |
| 2/2 none (E077) | 33,8 | 12,5/67,3 | 61,8 | 63,8 | — | — | `b39f37d3…` |
| 2/2 A | 2,3* | 9,5/25,3 | 70,0 | 66,0 | — | 0,012 | `9e20bf0fa3cda51d11406b211994cadb43902f1dd174f7c4fd21f043fed3672a` |
| 2/2 B | 24,8 | 9,7/48,3 | 60,7 | 63,3 | 39,5 | — | `bfeb1cf0f9897e5c46d50a99fd5f3082f7fad6bcbdc68822b25ba2580a2f1e8a` |
| 2/2 A+B | 3,1* | 7,6/25,3 | 67,3 | 64,3 | 39,5 | 0,011 | `fcc35a44054327041e04a0a8ca455dd5a81031621e5f0bb4b756b6a592bdbf37` |
| 2/2 B_ids | 36,5 | 12,1/73,4 | 60,6 | 63,7 | 8,3 | — | `a83b628564dd4667cf507d7d60863ab889b386c554125d4d54cf965a69dd2bd8` |
| 2/2 A+B_ids | 3,6* | 9,0/25,3 | 68,7 | 64,9 | 8,3 | 0,012 | `c7f99d286af92b5845ea3a823d00234cebd909d1695125d08e0eda32e17bebcd` |
| 3/1 none (E077) | 29,3 | 8,5/63,2 | 58,7 | 62,6 | — | — | `8adf8217…` |
| 3/1 A | 0,4* | 6,4/25,3 | 67,6 | 63,9 | — | 0,011 | `6098e63207b5f9a8b6cba415b06ae31e709c8e11295b0037a6e7db491baf4424` |
| 3/1 B | 30,8 | 9,0/70,1 | 59,8 | 60,6 | 54,1 | — | `bac52f16df9cf88c290d6ca7c473881d9a0020308eb15c08b9b17e8104fdeb75` |
| 3/1 A+B | 3,7* | 6,9/25,3 | 65,7 | 61,9 | 54,1 | 0,011 | `d2ca5a928ea0ea2b1d77276bc5020b8ed87f5f1259864bd011b7d27fda944ed8` |
| 3/1 B_ids | 30,8 | 9,0/70,1 | 59,8 | 60,6 | 10,3 | — | `7ebff11682e31193d648488c23136d97630b34f5f62ecefc7d4a23fedfd41bc4` |
| 3/1 A+B_ids | 3,7* | 6,9/25,3 | 65,7 | 61,9 | 10,3 | 0,011 | `53604317563cabac1535ba97f2b45754853d1e5de69f5aed030c9bd8fe1afe4f` |

\* No teto do Hbb-y; 0 com tolerância 1e-3. O braço 2/2 A atingiu 50 iterações com 0,003% dos valores ainda acima do teto + 1e-4. Em 3/1, B e B_ids têm matriz igual (γ2=1); os SHA diferem só pelo `uns`. Caminhos: `outputs/population_transformer/E078/<combo>_<fix>/e12_5_rollout_small_zero_0_1500.h5ad` (com o `e11_5_pred_5000.h5ad` ao lado).

**Grupos eritroides na produção:**
- Origem do passo 1 (E10.5 real, pool de 16.667 células): grupos 3 (851 células, mediana 14,9%) e 24 (1.783, 18,6%), ou seja, 15,8% do pool.
- Passo 2, regra nas células E11.5 previstas: com γ1=3, 13 grupos (24: 637 células, mediana 63,4%; 11: 1.243, 16,6%; 14: 202, 31,1%; 10: 593, 6,2%; …), cobrindo ~3.200 das 5.000 células; com γ1=2, 9 grupos (24: 335, 91,5%; 11: 1.179, 5,7%; …).
- B_ids mantém só os grupos 3 e 24 no passo 2.

**Leitura da produção:**
- **A** resolve a magnitude: nenhum valor acima do máximo real, e o p90 da fração dominante cai de 63–80% para 25,3% (= teto do Hbb-y no E10.5 real). Mas a fração de células com uma globina no topo **sobe** (57–62% → 66–70%), porque o Hbb-y cortado ainda é o maior gene da célula depois da renormalização. A fração eritroide fica igual (~64–67%).
- **B** quase não muda nada: dominante mediano −0,6 a −2,8 pontos, % eritroide −0,5 a −2. B_ids chega a piorar a cauda em 3/2 e 2/2.
- **B aumenta os eritroides no E11.5:** γ3 sem B 56,8%, com B 59,4%; γ2 sem B 35,0%, com B 38,0%. Ou seja, a amplificação de γ sobre os grupos eritroides **não** é a fonte da inflação eritroide. Ela já aparece no passo 1 (E10.5 real 14,7% → E11.5 35–57%), por um mecanismo ainda não identificado. Hipóteses não testadas: a massa de proporção nos grupos vazios (achado do E075) e a mudança decodificada que soma globina às âncoras.
- **Nenhuma combinação corrige a composição:** ~61–68% das células E12.5 previstas são eritroides, contra 14,7% no E10.5 real.

**Limitações:**
- O proxy não exibe a patologia, então não valida o benefício de A ou B.
- Os tetos usam o E9.5 (proxy) ou o E10.5 (produção); se o E12.5 real tiver globinas mais altas, A corta demais.
- A ataca só o sintoma de magnitude.
- O limiar de 5% e o γ=1 do B são escolhas a priori, sem ajuste.

**Comandos** (sob `systemd-run --user --scope -q -p MemoryMax=20G`):
```
uv run --no-sync python -m src.scripts.run_e075_rollout_e125 --output-dir outputs/population_transformer/E078/check_e075_default --load-checkpoint outputs/population_transformer/E077/e075_small_checkpoint_used.pt   # SHA = E075; .h5ad apagados
uv run --no-sync python -m src.scripts.run_e078_globin_proxy --output-dir outputs/population_transformer/E078/proxy
uv run --no-sync python -m src.scripts.score_e105_local --out-dir outputs/population_transformer/E078/scores <run>=outputs/population_transformer/E078/proxy/<run>.h5ad ...
HOLDOUT_OUT=outputs/population_transformer/E078/holdout PYTHONPATH=src/scripts:src:. uv run --no-sync python outputs/population_transformer/E072/holdout_score.py <run>=<arquivo> ...
uv run --no-sync python -m src.scripts.run_e075_rollout_e125 --output-dir outputs/population_transformer/E078/g3_g2_AB --load-checkpoint outputs/population_transformer/E077/e075_small_checkpoint_used.pt --step-gammas 3 2 --clip-gene-max data/E105.h5ad --erythroid-gamma per_step   # e análogos: A = só --clip-gene-max; B = só --erythroid-gamma per_step; *_ids = step1_ids
uv run --no-sync python -m src.scripts.analyze_e078_production
```

**Artefatos (git-ignored):** `outputs/population_transformer/E078/` (`proxy/` com 22 `.h5ad` e `report.json`; `scores/`; `holdout/`; 15 pastas `<combo>_<fix>/`; `production_report.json`; `proxy_table.txt`; `production_table.txt`; `logs/`).

**Decisão:** nenhuma; escolha do responsável. A inflação eritroide vem do passo 1 e não do γ dos grupos eritroides, e nenhuma das duas correções a resolve.

## E079 — γ separado em centros/proporções (γ_center × γ_prop) e teto de proporção por grupo (2026-11-10, só inferência)

**Motivação:** `scale_prediction` aplica o mesmo γ aos centros (`latent_mean`) e às log-proporções (nova = origem·(prev/origem)^γ, renormalizada). Com γ>1, grupos sem células de origem (proporção de origem no piso 1e-8) recebem quase toda a massa; o gerador os zera e renormaliza, então a composição usada sai de um resíduo elevado a γ. Aprovado pelo responsável. Sem retreino, submissão ou commit.

**Hipótese:** o γ ajuda pelos centros e é destrutivo nas proporções. Logo, γ_prop=1 e/ou um teto de 0,15–0,20 por grupo (prior do responsável: nenhum grupo real passa de ~15–20%) reduziriam a inflação de sangue do rollout.

**Adendo do responsável (durante a execução):** no E12.5, o critério é a plausibilidade biológica das células, o mais perto possível da estratégia atual. O score do proxy E10.5 é secundário, só como referência de custo. O **scoring do proxy (LB e hold-out) foi cancelado a pedido do responsável** no meio da execução: há LB para 6 dos 16 braços distintos e nenhum hold-out.

**Código (padrão inalterado):**
- Novo `src/scripts/e079_composition.py`:
  - `split_scale_prediction(pred, src, γ_center, γ_prop)`: com γ_prop=None, chama `scale_prediction` (bit a bit); senão, centros com γ_center e proporções com γ_prop.
  - `supported_composition`: zera grupos sem origem e renormaliza, como no gerador; devolve também a massa perdida.
  - `cap_water_fill`: teto c; o excesso vai proporcionalmente para os grupos não limitados, em iterações. Se (#grupos com massa)·c < 1, é inviável: a função marca `feasible=False` e usa a uniforme.
  - `top_groups`.
- `rollout_step` (em `run_e075_rollout_e125.py`) ganhou `prop_gamma=None`, `prop_cap=None` e `composition_diag=False`. O teto é aplicado à composição já zerada e renormalizada, isto é, à que vai para o amostrador.
- `run_e075_rollout_e125.py` ganhou `--prop-gammas P1 P2`, `--prop-cap C` e `--composition-diag`. O último só acrescenta campos ao `report.json`. O passo in-sample não é afetado.
- Novos: `run_e079_prop_proxy.py` e `analyze_e079_production.py`.

**Sanidade (SHA-256):**
- `run_e075_rollout_e125 --load-checkpoint` sem as flags novas: os 3 `.h5ad` são idênticos ao E075 (`db7b407d…`, `ed6ebbf6…`, `2b73bedf…`).
- `run_e076_gamma_rollout_proxy` padrão: os 8 `.h5ad` são idênticos ao E076.
- No proxy, os braços same/none dão matriz idêntica ao E076 (passo único, 3/2 e 2/2). Os LB medidos antes do cancelamento: 64,94 (passo único) e 59,01 (3/2); o 2/2 não foi pontuado, mas a matriz é idêntica, logo é 59,25.
- Na produção, 3/2 same/none e 2/2 same/none (com `--composition-diag`) têm E11.5 e E12.5 com SHA idêntico ao E077 (`16813590…` e `b39f37d3…`).

**Configuração:** `--seed 42`, β=0, `--device auto` (CUDA), pools e seeds do E076/E077. Proxy: checkpoint do 64,94 (`E069/train/ae_p48_h256_e200_s53`). Produção: `E077/e075_small_checkpoint_used.pt` com `--load-checkpoint`, E10.5 real (pool de 16.667) → 5.000 E11.5 → 1.500 E12.5. Grade: γ_prop ∈ {same, 1, 2} × teto ∈ {none, 0,20, 0,15}, aplicada nos dois passos do rollout.

**Composição real (K-means de cada pipeline):**
- K-means do proxy (E8.5+E9.5):
  - E8.5: máx 0,094 (treino 1.024) e 0,090 (pool 16.667);
  - E9.5: máx 0,080 (treino) e 0,074 (pool 5.000);
  - E10.5 (5.000, seed 2077): máx 0,161; top-3 0,161/0,119/0,115; 1 grupo >0,15 e nenhum >0,20.
- K-means do E075 (E8.5+E9.5+E10.5):
  - E8.5 treino: máx 0,178 (top-3 0,178/0,114/0,096);
  - E9.5 treino: 0,118;
  - E10.5 (5.000): 0,177 (0,177/0,118/0,102).
- Grupos com >1% das células / entropia de Shannon: E8.5 19/2,75; E9.5 18/2,95; E10.5 20/2,82.
- Um teto de 0,20 é compatível com todos os estágios reais. Um teto de 0,15 fica abaixo do maior grupo real do E10.5 em ambos os K-means e do E8.5 no K-means do E075.

**Achado estrutural: o teto quase não morde na composição realizada.** O amostrador (`weighted_population_without_replacement`, `choice` sem reposição) esgota as âncoras de um grupo quando o alvo excede as células disponíveis. Por isso, mesmo com alvo máximo de 0,29–0,92, a fração realizada do maior grupo de âncoras fica em 0,06–0,15 em todos os braços, com ou sem teto. Ao reclassificar as células geradas no K-means, o maior grupo fica em 0,17–0,27 com ou sem teto, porque as células se deslocam no latente. A "massa em grupos sem origem" varia entre 0 e 100% de um braço a outro. Ela vem do piso 1e-8: qualquer grupo vazio na origem com proporção prevista não desprezível absorve toda a massa quando γ_prop>1. Com γ_prop=1, ela fica em 2–15%. Nenhum braço foi inviável para o teto (30–32 grupos com suporte).

### Proxy (checkpoint do 64,94; diagnósticos no E10.5 previsto; sangue = % de células com fração de globinas ≥5% / ≥20% das contagens expm1)

E10.5 real (5.000, seed 2077): sangue 14,7% / 5,2%, dominante 1,8% / 7,2%, 0% acima do máximo (7,84). "Alvo máx" = maior proporção da composição com suporte, antes → depois do teto (último passo). "Âncoras máx" = fração realizada do maior grupo de origem. "Reclass. máx" = maior grupo ao reclassificar as células geradas. "Massa sem origem" = % da massa prevista em grupos sem células de origem (passo 1 / passo 2).

| Braço | Sangue ≥5 / ≥20 % | Alvo máx | Âncoras máx | Reclass. máx | Massa sem origem % | > máx % | Dominante med / p90 % | SHA (8) |
|---|---|---|---|---|---|---|---|---|
| single_g3_same_none | 3,2 / 0,9 | 0,29 → 0,29 | 0,080 | 0,087 | 100 | 5,1 | 2,2 / 14,9 | `640c3582` |
| single_g3_same_c20 | 3,2 / 0,9 | 0,29 → 0,20 | 0,077 | 0,085 | 100 | 4,8 | 2,1 / 13,9 | `8c0f0b45` |
| single_g3_same_c15 | 3,2 / 0,9 | 0,29 → 0,15 | 0,078 | 0,088 | 100 | 4,4 | 2,1 / 13,9 | `463d1293` |
| single_g3_p1_none | 2,1 / 0,6 | 0,05 → 0,05 | 0,065 | 0,100 | 4 | 3,3 | 2,1 / 13,9 | `c6a2930b` |
| single_g3_p1_c20 | 2,1 / 0,6 | 0,05 → 0,05 | 0,065 | 0,100 | 4 | 3,3 | 2,1 / 13,9 | `c6a2930b` |
| single_g3_p1_c15 | 2,1 / 0,6 | 0,05 → 0,05 | 0,065 | 0,100 | 4 | 3,3 | 2,1 / 13,9 | `c6a2930b` |
| single_g3_p2_none | 3,1 / 0,9 | 0,13 → 0,13 | 0,065 | 0,085 | 100 | 4,9 | 2,1 / 16,7 | `b0c3f095` |
| single_g3_p2_c20 | 3,1 / 0,9 | 0,13 → 0,13 | 0,065 | 0,085 | 100 | 4,9 | 2,1 / 16,7 | `b0c3f095` |
| single_g3_p2_c15 | 3,1 / 0,9 | 0,13 → 0,13 | 0,065 | 0,085 | 100 | 4,9 | 2,1 / 16,7 | `b0c3f095` |
| roll_g3_g2_same_none | 5,4 / 0,5 | 0,53 → 0,53 | 0,069 | 0,088 | 0 / 0 | 4,7 | 3,1 / 15,4 | `f94e50bb` |
| roll_g3_g2_same_c20 | 5,9 / 1,1 | 0,67 → 0,20 | 0,074 | 0,093 | 0 / 0 | 4,8 | 2,9 / 15,8 | `d0750849` |
| roll_g3_g2_same_c15 | 6,0 / 1,1 | 0,50 → 0,15 | 0,069 | 0,083 | 0 / 0 | 3,9 | 2,9 / 13,2 | `3ce8cecf` |
| roll_g3_g2_p1_none | 4,5 / 1,5 | 0,05 → 0,05 | 0,066 | 0,082 | 0 / 2 | 3,8 | 2,7 / 14,4 | `0f1f2ddc` |
| roll_g3_g2_p1_c20 | 4,5 / 1,5 | 0,05 → 0,05 | 0,066 | 0,082 | 0 / 2 | 3,8 | 2,7 / 14,4 | `0f1f2ddc` |
| roll_g3_g2_p1_c15 | 4,5 / 1,5 | 0,05 → 0,05 | 0,066 | 0,082 | 0 / 2 | 3,8 | 2,7 / 14,4 | `0f1f2ddc` |
| roll_g3_g2_p2_none | 5,9 / 1,1 | 0,37 → 0,37 | 0,069 | 0,076 | 0 / 100 | 4,0 | 2,9 / 14,8 | `eb1a94b1` |
| roll_g3_g2_p2_c20 | 4,7 / 0,5 | 0,82 → 0,20 | 0,067 | 0,087 | 0 / 100 | 4,2 | 2,8 / 15,9 | `945e9d1a` |
| roll_g3_g2_p2_c15 | 6,4 / 1,5 | 0,64 → 0,15 | 0,072 | 0,081 | 0 / 100 | 4,6 | 2,8 / 15,8 | `ab914dc9` |
| roll_g2_g2_same_none | 4,3 / 0,5 | 0,39 → 0,39 | 0,064 | 0,090 | 0 / 0 | 4,3 | 2,3 / 11,9 | `d7f69516` |
| roll_g2_g2_same_c20 | 3,8 / 0,9 | 0,41 → 0,20 | 0,068 | 0,093 | 0 / 0 | 4,1 | 2,3 / 13,0 | `f7fd66e9` |
| roll_g2_g2_same_c15 | 4,3 / 1,0 | 0,09 → 0,09 | 0,063 | 0,085 | 0 / 100 | 4,1 | 2,3 / 12,3 | `b36e8949` |
| roll_g2_g2_p1_none | 3,7 / 0,9 | 0,05 → 0,05 | 0,062 | 0,093 | 0 / 2 | 3,1 | 2,1 / 10,9 | `96feff00` |
| roll_g2_g2_p1_c20 | 3,7 / 0,9 | 0,05 → 0,05 | 0,062 | 0,093 | 0 / 2 | 3,1 | 2,1 / 10,9 | `96feff00` |
| roll_g2_g2_p1_c15 | 3,7 / 0,9 | 0,05 → 0,05 | 0,062 | 0,093 | 0 / 2 | 3,1 | 2,1 / 10,9 | `96feff00` |
| roll_g2_g2_p2_none | 4,3 / 0,5 | 0,39 → 0,39 | 0,064 | 0,090 | 0 / 0 | 4,3 | 2,3 / 11,9 | `d7f69516` |
| roll_g2_g2_p2_c20 | 3,8 / 0,9 | 0,41 → 0,20 | 0,068 | 0,093 | 0 / 0 | 4,1 | 2,3 / 13,0 | `f7fd66e9` |
| roll_g2_g2_p2_c15 | 4,3 / 1,0 | 0,09 → 0,09 | 0,063 | 0,085 | 0 / 100 | 4,1 | 2,3 / 12,3 | `b36e8949` |

LB parcial, antes do cancelamento (DE/Dir/MMD/Vario; sem hold-out): passo único same/none **64,94** (52,9/63,8/75,7/65,3); same/c20 64,78 (52,0/63,6/75,5/66,1); same/c15 64,27 (52,0/63,7/74,1/65,7); γ_prop=1 62,62 (51,4/60,9/72,4/64,2); γ_prop=2 64,71 (52,2/63,2/74,3/67,9); 3/2 same/none **59,01** (48,9/57,0/66,6/62,9). Os demais braços não foram pontuados. Braços com o mesmo SHA são idênticos: com γ_prop=1 o teto não atua (alvo máx ≤0,06), e em 2/2 γ_prop=2 = same.

**Leitura do proxy:** γ_prop=1 custa 2,3 pontos no passo único, quase todo o custo em DE direction e MMD. O teto custa 0,2–0,7. No proxy, o sangue continua subestimado (2–6% contra 14,7% real) em todos os braços.

### Produção E12.5 (checkpoint do E075; E10.5 real → E11.5 → E12.5)

**Validação:** os 18 E12.5 têm 1.500 × 32.285, float32, finitos, não negativos, ordem de genes oficial e contagem dentro do T1:test (638–5.118). Os E11.5 têm 5.000 células. Os SHA-256 dos E11.5 estão em `E079/production_report.json`.

Referências (5.000 células, seed 2077): sangue ≥5% / ≥20% no E8.5 = 0,7 / 0,0; no E9.5 = 0,9 / 0,02; no E10.5 = 14,7 / 5,2. "> máx" = % de células com algum gene acima de 7,84. "Alvo máx" = passo 2. "K-means reclass." = maior grupo das células geradas no K-means do E075 (E10.5 real 0,177). "L1 linhagens" = distância L1 (em pontos percentuais) do vetor de linhagens ao E10.5 real; só descreve a mudança, **não é alvo**.

| Braço | E11.5 sangue ≥5/≥20 % | E12.5 sangue ≥5/≥20 % | E12.5 dominante med/p90 % | E12.5 > máx % | Passo 2: alvo máx antes→depois do teto | Âncoras máx (realizado) | K-means reclass. máx E11.5/E12.5 | Grupos >1% / entropia E12.5 | L1 linhagens E11.5/E12.5 | SHA-256 E12.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| g2_g2_p1_c15 | 38,3/12,0 | 63,7/41,4 | 12,5/64,3 | 33,1 | 0.06→0.06 | 0.097 | 0.243/0.216 | 16 / 2.63 | 37,9/77,0 | `bcbf947db2b0df798ba3e0a020e470a3d008aee1a3517e6e85c7ff19f182011c` |
| g2_g2_p1_c20 | 38,3/12,0 | 63,7/41,4 | 12,5/64,3 | 33,1 | 0.06→0.06 | 0.097 | 0.243/0.216 | 16 / 2.63 | 37,9/77,0 | `dc7301ca54a9342d5b342fea2fec70279c862b4c59bb9f9944370172ce33f15c` |
| g2_g2_p1_none | 38,3/12,0 | 63,7/41,4 | 12,5/64,3 | 33,1 | 0.06→0.06 | 0.097 | 0.243/0.216 | 16 / 2.63 | 37,9/77,0 | `15dbdfc5507cb5fcdd32c4b124554b199d97d743da8b23d12b96852ee46e5c28` |
| g2_g2_p2_c15 | 34,9/7,6 | 64,1/40,7 | 11,3/64,2 | 32,5 | 0.35→0.15 | 0.089 | 0.243/0.213 | 17 / 2.70 | 36,1/75,6 | `a28d571b0f546cf6064f4671e729461b7930887a8626393aa811af3110ddc03c` |
| g2_g2_p2_c20 | 35,7/7,8 | 66,2/42,5 | 12,4/64,8 | 33,1 | 0.21→0.20 | 0.097 | 0.245/0.229 | 17 / 2.65 | 36,2/79,0 | `9ed7ccc9d52a9287e1fb8b506fc9583c2e181dfc80615f1d80e4e8494b97d3d6` |
| g2_g2_p2_none | 35,0/7,9 | 63,8/42,9 | 12,5/67,3 | 33,8 | 0.35→0.35 | 0.094 | 0.243/0.235 | 16 / 2.64 | 34,9/79,7 | `90ee0d9707fe41718425780a4a852f4145a4c1cd21244117d28846f6564cc3b6` |
| g2_g2_same_c15 | 34,9/7,6 | 64,1/40,7 | 11,3/64,2 | 32,5 | 0.35→0.15 | 0.089 | 0.243/0.213 | 17 / 2.70 | 36,1/75,6 | `7ec31cc5ecb687ebda59543f8ff15d497469ca13413820936365956da40b7eaa` |
| g2_g2_same_c20 | 35,7/7,8 | 66,2/42,5 | 12,4/64,8 | 33,1 | 0.21→0.20 | 0.097 | 0.245/0.229 | 17 / 2.65 | 36,2/79,0 | `4503b3ba2f1172ea8014b4520b76af83e10169382ddb819a6c66d0bead831d6d` |
| g2_g2_same_none | 35,0/7,9 | 63,8/42,9 | 12,5/67,3 | 33,8 | 0.35→0.35 | 0.094 | 0.243/0.235 | 16 / 2.64 | 34,9/79,7 | `b39f37d3ebd99640094a56a99c1689b712d92aaf3c243e89b54b2a86249de6f8` |
| g3_g2_p1_c15 | 57,4/32,9 | 63,4/38,4 | 15,5/62,9 | 36,9 | 0.08→0.08 | 0.125 | 0.256/0.189 | 15 / 2.58 | 68,6/84,9 | `67dd44444124879e1f71daae92bc1a26bdf156b0068d6c18c6dd6d7b49c36c28` |
| g3_g2_p1_c20 | 57,4/32,9 | 63,4/38,4 | 15,5/62,9 | 36,9 | 0.08→0.08 | 0.125 | 0.256/0.189 | 15 / 2.58 | 68,6/84,9 | `3e43f6775a5e63b9dac5e05f2ecc78d69b4eef58c79dabf2b8b7a26c4c40cb5f` |
| g3_g2_p1_none | 57,4/32,9 | 63,4/38,4 | 15,5/62,9 | 36,9 | 0.08→0.08 | 0.125 | 0.256/0.189 | 15 / 2.58 | 68,6/84,9 | `56d366fe77dd81a405949be6b5401b0f2974f898c9d976b563178e59deb88bcd` |
| g3_g2_p2_c15 | 56,5/28,0 | 61,0/37,5 | 14,4/65,1 | 34,3 | 0.35→0.15 | 0.139 | 0.265/0.206 | 16 / 2.60 | 62,7/82,1 | `08facdba6d1bac116e940a3efe8db28515396dab187753398d8c53f06bb3cff0` |
| g3_g2_p2_c20 | 57,7/30,2 | 57,1/34,9 | 14,0/64,9 | 30,9 | 0.33→0.20 | 0.145 | 0.257/0.171 | 15 / 2.63 | 65,8/80,9 | `83828053385e2a37df807bbaf5ba0b9aabe96c29fdd343670666165578ebe5d2` |
| g3_g2_p2_none | 56,8/28,5 | 56,9/35,6 | 15,2/58,0 | 34,1 | 0.33→0.33 | 0.147 | 0.264/0.187 | 15 / 2.58 | 62,0/84,4 | `74d604afdc64e9af5003f74958d04176fe54f314417a09a275920ed3b9a407a8` |
| g3_g2_same_c15 | 57,2/29,5 | 61,5/38,3 | 15,5/66,2 | 33,2 | 0.35→0.15 | 0.133 | 0.266/0.191 | 15 / 2.61 | 63,9/77,7 | `0b3c744c2b55db7a7904c211aaa1a6567aeb6968b10ab67c1eb26fcbbb4ba648` |
| g3_g2_same_c20 | 57,9/30,6 | 59,3/37,5 | 15,0/67,2 | 35,3 | 0.26→0.20 | 0.131 | 0.262/0.197 | 15 / 2.64 | 65,8/79,2 | `e9ce9efc1c78987f6abd6286e84b5ea823f4dc29a502dc77b1c44809bc53197f` |
| g3_g2_same_none | 56,8/28,5 | 64,3/39,1 | 14,4/66,3 | 34,0 | 0.34→0.34 | 0.133 | 0.269/0.211 | 15 / 2.61 | 61,9/78,9 | `16813590c0f6c7aa245230c551592996eaa1da8c61b5b10f6febd92404e68a8b` |

**Composição por marcadores (adendo do responsável).** Para cada linhagem, o limiar é fixo: o p90 da fração de contagens expm1 dos marcadores no E10.5 real (5.000 células, seed 2077), definido antes de olhar as previsões. A tabela mostra o % de células com fração **acima** do limiar. Todos os marcadores pedidos existem no painel. Para endoderme/fígado, o p90 é 0 (mais de 90% das células reais têm zero), então o critério vira "fração > 0" e o E10.5 real dá 5,5%, não 10%. Os limiares neural, epitélio e endotélio são muito baixos (≈1e-4 a 1e-3), então esses % medem presença mais que alta expressão. L1 ao E10.5 real: E8.5 60,9; E9.5 58,6.

| Linhagem (limiar p90 E10.5) | E8.5 | E9.5 | E10.5 | E11.5 3/2 same | E12.5 3/2 same | E11.5 2/2 same | E12.5 2/2 same | E12.5 3/2 p1 | E12.5 2/2 p1 |
|---|---|---|---|---|---|---|---|---|---|
| blood (0.14828) | 0,0 | 0,1 | 10,0 | 34,7 | 44,4 | 12,3 | 47,4 | 43,1 | 45,5 |
| neural (0.00014) | 10,4 | 7,0 | 10,0 | 9,7 | 11,5 | 11,3 | 11,3 | 5,1 | 7,3 |
| mesenchyme (0.00202) | 2,5 | 3,1 | 10,0 | 27,9 | 37,5 | 26,3 | 30,9 | 42,6 | 34,8 |
| cardiac_muscle (0.00799) | 20,3 | 23,8 | 10,0 | 18,4 | 9,3 | 18,9 | 15,1 | 9,8 | 12,4 |
| endoderm_liver (0.00000) | 9,0 | 16,4 | 5,5 | 7,6 | 10,2 | 6,6 | 7,2 | 7,1 | 6,4 |
| endothelium (0.00107) | 5,7 | 6,5 | 10,0 | 11,2 | 10,3 | 11,6 | 5,7 | 7,1 | 8,4 |
| epithelium_ectoderm (0.00053) | 34,9 | 20,6 | 10,0 | 2,7 | 0,3 | 6,7 | 1,0 | 0,3 | 0,9 |

**Leitura da produção:**
- **A hipótese não se confirma para o sangue.** γ_prop e o teto quase não mudam o sangue no E12.5: 57–66% (≥5%) e 35–43% (≥20%) em todos os braços, contra 14,7% / 5,2% no E10.5 real.
- γ_prop=1 **não reduz** o sangue no E11.5: 57,4 contra 56,8 em 3/2, e 38,3 contra 35,0 em 2/2. Com γ_center=3 e γ_prop=1, o ≥20% sobe de 28,5 para 32,9.
- O teto no alvo (0,92 → 0,15) não muda a composição realizada (âncoras máx 0,09–0,15), pelo esgotamento de âncoras descrito acima.
- No K-means do E075, a composição das células geradas é razoavelmente equilibrada: maior grupo 0,17–0,24 no E12.5 e 0,24–0,27 no E11.5, contra 0,18 no E10.5 real. A diversidade cai pouco: 15–17 grupos >1% e entropia 2,58–2,70 no E12.5, contra 20 e 2,82 no real.
- **Achado-chave (medido pelo coordenador):** o sinal de sangue vem de um aumento amplo de globinas em **todas** as células, via deslocamento dos centros, e não da composição de grupos. Mediana por célula da fração de globinas: E9.5 real 0,007%; E10.5 real 0,30%; E10.5 previsto (64,94) 0,005%; E11.5 previsto (2/2, γ_prop 1) 2,9%; E12.5 previsto 10,9%.
- O E10.5 real já tem uma elevação ampla e baixa de globinas: 95% das células têm globina > 0, provavelmente RNA de hemoglobina ambiente. O modelo aprende "todo grupo ganha globina" na transição E9.5→E10.5 e a composta no rollout.
- Composição por marcadores no E12.5: excesso de sangue (≈43–47% acima do p90 contra 10%) e de mesênquima (≈31–45% contra 10%); epitélio/ectoderme quase some (0,3–1,8% contra 10%; E8.5/E9.5 têm 35%/21%). L1 ao E10.5 real: 76–85 no E12.5 e 35–69 no E11.5, maior que a distância E8.5/E9.5 → E10.5 (≈59–61). Os braços diferem pouco entre si.

**Limitações:**
- Proxy com um checkpoint e uma seed. O scoring foi cancelado: 6 de 16 braços com LB e nenhum hold-out.
- Os limiares p90 por linhagem fazem o E10.5 real valer 10% por construção. Limiares ≈1e-4 medem presença.
- Os achados sobre a mediana de globinas foram medidos pelo coordenador, não por este script.
- Não há verdade para E11.5/E12.5.

**Comandos** (sob `systemd-run --user --scope -q -p MemoryMax=20G`):
```
uv run --no-sync python -m src.scripts.run_e075_rollout_e125 --output-dir outputs/population_transformer/E079/check_e075_default --load-checkpoint outputs/population_transformer/E077/e075_small_checkpoint_used.pt   # SHA = E075; .h5ad apagados
uv run --no-sync python -m src.scripts.run_e076_gamma_rollout_proxy --output-dir outputs/population_transformer/E079/check_e076_default   # SHA = E076; .h5ad apagados
uv run --no-sync python -m src.scripts.run_e079_prop_proxy --output-dir outputs/population_transformer/E079/proxy
uv run --no-sync python -m src.scripts.score_e105_local --out-dir outputs/population_transformer/E079/scores <braço>=outputs/population_transformer/E079/proxy/<braço>.h5ad ...   # interrompido a pedido (6/16)
uv run --no-sync python -m src.scripts.run_e075_rollout_e125 --output-dir outputs/population_transformer/E079/prod_g3_g2_p1_c20 --load-checkpoint outputs/population_transformer/E077/e075_small_checkpoint_used.pt --step-gammas 3 2 --device auto --composition-diag --prop-gammas 1 1 --prop-cap 0.20   # análogos para os 18 braços; same = sem --prop-gammas; none = sem --prop-cap
uv run --no-sync python -m src.scripts.analyze_e079_production
```

**Artefatos (git-ignored):** `outputs/population_transformer/E079/`:
- `proxy/`: 27 `.h5ad`, `report.json` e `config.json`;
- `scores/`: 6 JSON (parcial);
- `prod_g{3,2}_g2_{same,p1,p2}_{none,c20,c15}/`: E11.5 e E12.5, `report.json`, `config.json` (in-sample apagado);
- `production_report.json`;
- `check_e075_default/`, `check_e076_default/` (só JSON);
- `logs/`.

**Decisão:** nenhuma; a escolha é do responsável. γ_prop e o teto não corrigem a inflação de sangue, porque ela vem dos centros e não da composição.

## E080 — γ_center=1 com γ_prop=1,5 no rollout E12.5 (2026-11-10, só inferência)

**Hipótese:** γ_center=1 remove a deriva cumulativa de globinas/mesênquima causada pela amplificação do deslocamento dos centros, e γ_prop=1,5 preserva parte do ganho de composição.

**Critérios declarados antes de rodar:** sangue no E12.5 mais perto de uma faixa plausível (E10.5 real: 14,7% com globina ≥5%, 5,2% ≥20%); grupo máximo ≤~0,20; diversidade perto de 20 grupos >1% (E10.5 real: 20 grupos, máx. 0,177, entropia 2,82). Sem score E10.5, sem treino e sem submissão.

**Código/estado:** branch `togs` sobre `c9f5f11`, com mudanças não commitadas. `analyze_e079_production.py` foi estendido de forma retrocompatível. Agora aceita um diretório de experimento e braços extras como argumentos, e registra `median_cell_globin_share_pct`. O padrão sem argumentos é o E079.

**Configuração:** checkpoint `outputs/population_transformer/E077/e075_small_checkpoint_used.pt`; `--device auto` (CUDA); seeds padrão (seed 42, model_seed 53, iguais ao E079); `--composition-diag`; sem teto.
Braços: `prod_g1_g1_p15_none` (principal, γ_center 1/1, γ_prop 1,5/1,5); `prod_g15_g15_p15_none` (1,5/1,5 nos dois); `prod_g1_g1_p1_none` (1/1 nos dois); referência `E079/prod_g3_g2_same_none` (3/2, reaproveitada sem regenerar).

**Resultados** (`outputs/population_transformer/E080/comparison.md`; linhagens = % de células acima do p90 do E10.5 real, em que o E10.5 real dá ≈10% por construção):

| braço | estágio | sangue≥5% | sangue≥20% | mediana glob% | máx grupo | grupos>1% | entropia | top gene mediana% | %>max real | blood | neural | mesenchyme | cardiac_muscle | endoderm_liver | endothelium | epithelium_ectoderm | L1 vs E10.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prod_g15_g15_p15_none | E11.5 | 20.4 | 4.5 | 1.61 | 0.203 | 21 | 2.89 | 2.50 | 3.3 | 6.0 | 11.7 | 25.3 | 16.7 | 6.6 | 11.9 | 8.0 | 32.7 |
| prod_g15_g15_p15_none | E12.5 | 54.2 | 30.1 | 6.31 | 0.160 | 19 | 2.82 | 6.05 | 20.7 | 34.5 | 10.5 | 31.9 | 15.7 | 8.7 | 10.3 | 3.1 | 63.0 |
| prod_g1_g1_p15_none | E11.5 | 9.1 | 3.5 | 0.91 | 0.165 | 25 | 3.03 | 2.10 | 2.4 | 3.8 | 11.6 | 21.1 | 17.1 | 6.7 | 12.2 | 9.4 | 30.0 |
| prod_g1_g1_p15_none | E12.5 | 35.6 | 10.1 | 2.63 | 0.201 | 22 | 2.98 | 3.22 | 5.3 | 13.7 | 11.8 | 26.0 | 15.5 | 7.5 | 8.9 | 5.3 | 34.9 |
| prod_g1_g1_p1_none | E11.5 | 11.3 | 6.3 | 0.96 | 0.175 | 25 | 2.98 | 2.12 | 5.0 | 6.6 | 10.8 | 22.5 | 15.6 | 6.2 | 11.3 | 9.1 | 25.3 |
| prod_g1_g1_p1_none | E12.5 | 35.6 | 9.9 | 2.64 | 0.191 | 23 | 2.95 | 3.18 | 5.6 | 13.9 | 11.0 | 30.5 | 14.5 | 6.4 | 10.1 | 6.4 | 34.5 |
| prod_g3_g2_same_none | E11.5 | 56.8 | 28.5 | 6.91 | 0.269 | 17 | 2.41 | 6.29 | 16.2 | 34.7 | 9.7 | 27.9 | 18.4 | 7.6 | 11.2 | 2.7 | 61.9 |
| prod_g3_g2_same_none | E12.5 | 64.3 | 39.1 | 10.83 | 0.211 | 15 | 2.61 | 14.40 | 34.0 | 44.4 | 11.5 | 37.5 | 9.3 | 10.2 | 10.3 | 0.3 | 78.9 |

**Validação estrutural do E12.5:** os 4 arquivos têm 1500×32285, float32, valores finitos e não negativos, e a ordem oficial de genes.
SHA-256:
- principal: `282384fc63a99cad0d2c89a9dd06a1c821c6b1aad87c5ae6cfc3d548d99cd0a6`;
- 1,5/1,5: `91bd85d5a7f45efdaeeccbe593528b1a4f0516971104aec0a9204e40d1ae9e5e`;
- 1/1: `01cf6d9905685b41c55e0b169a099f6aaf2b0e19f726ac36fd0533cafeade8fb`;
- referência 3/2: `16813590c0f6c7aa245230c551592996eaa1da8c61b5b10f6febd92404e68a8b`.

**Leitura em relação aos critérios:**
- **Sangue:** γ_center=1 reduz o sangue no E12.5 de 64%/39% (≥5%/≥20%, braço 3/2) para 36%/10%. A faixa de linhagem "blood" cai de 44% para 14%. Ainda fica acima do E10.5 real, como seria de esperar no E12.5, mas muito mais perto. O braço 1,5/1,5 fica no meio (54%/30%).
- **Grupo máximo:** 0,201 (principal), 0,191 (1/1), 0,160 (1,5/1,5) e 0,211 (3/2). Os três novos braços ficam no limite ≤~0,20 ou abaixo dele.
- **Diversidade:** 22, 23 e 19 grupos contra 15 na referência.
- **Gene dominante e genes acima do máximo real:** a mediana do gene dominante cai de 14,4% para cerca de 3,2%, e as células com algum gene acima do máximo real caem de 34% para cerca de 5%.
- **γ_prop:** entre 1,5 e 1 com γ_center=1, as diferenças são pequenas (máx. 0,201 vs 0,191; mesênquima 26% vs 30,5%). O ganho de composição de γ_prop=1,5 é marginal nessas métricas.

**Comandos:**
```
uv run --no-sync python -m src.scripts.run_e075_rollout_e125 --output-dir outputs/population_transformer/E080/prod_g1_g1_p15_none --load-checkpoint outputs/population_transformer/E077/e075_small_checkpoint_used.pt --device auto --composition-diag --step-gammas 1 1 --prop-gammas 1.5 1.5   # análogos: g15_g15_p15 (--step-gammas 1.5 1.5 --prop-gammas 1.5 1.5), g1_g1_p1 (--step-gammas 1 1 --prop-gammas 1 1)
uv run --no-sync python -m src.scripts.analyze_e079_production E080 E079/prod_g3_g2_same_none
```

**Artefatos (git-ignored):** `outputs/population_transformer/E080/`:
- `prod_*/`: E11.5, E12.5, `report.json` e `config.json`;
- `production_report.json`;
- `comparison.md`;
- `logs/`.

**Incidente:** uma chamada `analyze_e079_production.py --help` (antes da extensão) executou a análise padrão e regravou `E079/production_report.json`. A análise é determinística sobre os mesmos arquivos, então o conteúdo deve ser equivalente.

**Decisão:** nenhuma; a escolha da submissão é do responsável.

**Submissão oficial E12.5 (1ª de 2; informada pelo responsável em 2026-11-10):** arquivo `outputs/population_transformer/E080/prod_g1_g1_p15_none/e12_5_rollout_small_zero_0_1500.h5ad` (braço principal, γ_center 1/1, γ_prop 1,5/1,5; SHA-256 `282384fc…d0a6`, conferido no disco). **LB T1:test: 68,93** — DE 65,8 / direção 73,5 / MMD 68,0 / variograma 68,5 (soma ponderada 0,25/0,25/0,30/0,20 = 68,925). Para referência, o melhor E10.5 local (passo único, γ3) é 64,94 = 52,9/63,8/75,7/65,3; os componentes **não são diretamente comparáveis** entre painéis, porque o skill usa âncoras próprias de cada painel. Não há outro braço E12.5 submetido, então o efeito de γ no E12.5 não é identificável a partir deste resultado. Resta **1 submissão oficial**.

## E081 — Proxy de 2 passos no regime de produção em 11 seeds de modelo (2026-11-10, só inferência)

**Motivação:** as comparações de γ e a escolha da seed 53 vinham de uma seed só e do passo único com γ3, que não é o regime em que o E12.5 é gerado. Aprovado pelo responsável ("pode tentar").

**Hipóteses (declaradas antes de rodar):** (1) γ move sobretudo MMD/variograma e pouco DE/direção; (2) a ordem das seeds no passo único pode não se manter em 2 passos; (3) medir o ruído de seed por componente no regime de produção, para servir de limiar às próximas candidatas.

**Regra de decisão para candidatas futuras (pareada por seed contra `prod`):** DE + direção sobem mais que 2 erros-padrão da diferença pareada; MMD não cai mais que 2 pontos (limite sugerido pelo agente, não fixado pelo responsável); sangue/maior grupo/gene dominante não pioram; sinal repetido no hold-out.

**Estado do código:** branch `togs` sobre `c9f5f11`, com mudanças não commitadas; novos `src/scripts/run_e081_seed_proxy.py` e `src/scripts/analyze_e081_seed_proxy.py` (reusam `build_original_pipeline` do E076, `rollout_step` do E075, diagnósticos do E078/E079).

**Configuração:** checkpoints `ae_p48_h256_e200_s{42,43,53}` (E069) e `s{44–51}` (E073), todos treinados só em E8.5→E9.5 com `--seed 42` (encoder/K-means idênticos; só `--model-seed` muda). `--seed 42`, β=0, CUDA, 1.500 células. Braços por seed: `prod` (E8.5 real → E9.5 previsto 5.000 → E10.5; γ_center 1/1, γ_prop 1,5/1,5, regime do arquivo submetido no E080); `g2` (rollout γ 2/2); `single` (E9.5 real → E10.5, γ3). Avaliação: `score_e105_local` e hold-out do E072 (3 folds).

**Sanidade:** na seed 53, `single` e `g2` são bit a bit idênticos a `E076/run/ref_single_g3` e `roll_g2_g2` (64,94 e 59,25 reproduzidos). Os 33 arquivos passam `validate_task1_output`.

**Resultados** (`outputs/population_transformer/E081/summary.md`; média ± dp entre 11 seeds, LB local; hold-out entre parênteses no total):

| braço | DE | Dir | MMD | Vario | Total |
|---|---|---|---|---|---|
| single | 49,57 ± 2,44 | 58,64 ± 3,11 | 68,85 ± 5,11 | 63,87 ± 3,34 | 60,48 ± 3,45 (60,03) |
| g2 | 48,09 ± 1,85 | 54,68 ± 1,76 | 64,65 ± 3,37 | 60,86 ± 2,04 | 57,26 ± 2,12 (57,43) |
| prod | 45,77 ± 1,94 | 53,45 ± 1,91 | 54,81 ± 2,16 | 51,65 ± 1,87 | 51,58 ± 1,90 (51,91) |

Diferença pareada `prod − g2` (média ± erro-padrão): DE −2,32 ± 0,42; direção −1,23 ± 0,30; MMD −9,85 ± 0,61; variograma −9,21 ± 0,38; total −5,68 ± 0,34 (hold-out −5,52). Spearman entre seeds, passo único × `prod`: total 0,98; DE 0,96; direção 0,98; MMD 0,96; variograma 0,65. Spearman LB × hold-out (total, `prod`): 1,00. Seed 53 é a melhor nos braços `single` (64,94) e `prod` (55,14); em `g2` a melhor é a 47 (60,96). Sangue ≥5% no E10.5 previsto: 0,4–4,3% em todos os braços (E10.5 real 14,7%), ou seja, o proxy segue sem exibir a inflação de sangue.

**Conclusão:** (1) confirmada com n=11: baixar γ de 2/2 para o regime de produção custa ~10 pontos de MMD e ~9 de variograma e só ~1–2 de DE/direção, e **não** eleva DE/direção; o ganho de DE/direção visto no E12.5 oficial não é explicado por γ. (2) refutada: a ordem das seeds do passo único se mantém em 2 passos; a escolha da seed 53 continua válida. (3) ruído de seed no regime de produção ≈ 1,9 ponto (dp) em cada componente e no total; erro-padrão de diferenças pareadas ≈ 0,3–0,6.

**Limitações:** o nível absoluto do proxy em `prod` (51,6, perto do copy_last = 50) não prevê o nível do E12.5 oficial (68,93 com a mesma receita): os painéis têm âncoras próprias e o modelo de produção viu duas transições. O proxy não reproduz a inflação de sangue, que foi o motivo de baixar γ_center. Seleção ainda sobre o E10.5.

**Comandos** (sob `systemd-run --user --scope -q -p MemoryMax=20G`):
```
uv run --no-sync python -m src.scripts.run_e081_seed_proxy --output-dir outputs/population_transformer/E081/run
uv run --no-sync python -m src.scripts.score_e105_local --out-dir outputs/population_transformer/E081/scores <nome>=<E081/run/*.h5ad> ...
HOLDOUT_OUT=outputs/population_transformer/E081/holdout PYTHONPATH=src/scripts:src:. uv run --no-sync python outputs/population_transformer/E072/holdout_score.py <nome>=<arquivo> ...
uv run --no-sync python -m src.scripts.analyze_e081_seed_proxy
```

**Artefatos (git-ignored):** `outputs/population_transformer/E081/` (`run/` com 33 `.h5ad`, `report.json`, `config.json`; `scores/`; `holdout/`; `summary.md`; `logs/`).

**Decisão:** nenhuma submissão. A bancada (`prod` em 11 seeds) fica como referência pareada para as próximas candidatas; próximos passos dependem do responsável.

## E082 — Ensemble de seeds de modelo na bancada do E081 (2026-11-10, só inferência)

**Hipótese:** a média das saídas de vários Transformers (mesma configuração, seeds diferentes) cancela ruído de sinal e eleva DE/direção no regime de produção, com custo de MMD ≤ 2 pontos (regra do E081). Aprovado pelo responsável.

**Estado do código:** branch `togs` sobre `c9f5f11`, mudanças não commitadas; novo `src/scripts/run_e082_ensemble_proxy.py` (classe `Ensemble`: média aritmética de proporção, centros e dispersões antes de γ; `rollout_step` inalterado).

**Configuração:** checkpoints, pipeline, seeds e braços do E081 (`prod`, `g2`, `single`). Conjuntos: `all` (11 seeds); `top5` (53, 47, 44, 48, 42 = 5 melhores no passo único do E081, **seleção no alvo E10.5**); `rest6` (43, 45, 46, 49, 50, 51). `--seed 42`, β=0, CUDA.

**Sanidade:** conjunto de 1 seed (53) reproduz os três arquivos do E081 bit a bit.

**Resultados** (LB local; DE/Dir/MMD/Vario/total; hold-out do total):

| conjunto | single | g2 | prod |
|---|---|---|---|
| média das 11 seeds isoladas (E081) | 49,6/58,6/68,9/63,9 = 60,48 | 48,1/54,7/64,7/60,9 = 57,26 | 45,8/53,5/54,8/51,7 = 51,58 |
| seed 53 isolada (E081) | 52,9/63,8/75,7/65,3 = 64,94 | 47,8/57,3/67,2/64,1 = 59,25 | 48,8/57,0/59,1/54,7 = 55,14 |
| all | 50,6/61,2/73,2/66,3 = 63,17 (62,56) | 47,0/54,8/63,5/60,1 = 56,50 (56,77) | 45,4/53,2/54,9/51,6 = 51,44 (51,78) |
| top5 | 52,9/63,5/76,9/67,5 = 65,66 (64,93) | 49,0/56,8/67,9/62,7 = 59,38 (59,60) | 47,1/54,0/54,4/51,9 = 51,98 (52,22) |
| rest6 | 47,6/56,0/66,5/62,5 = 58,33 (58,19) | 47,5/53,5/63,1/60,0 = 56,17 (56,39) | 44,1/51,7/52,7/49,8 = 49,71 (49,99) |

Deslocamento médio dos centros no último passo (latente): seed 53 3,49 / 7,22 / 10,43 (prod/g2/single); `all` 3,03 / 5,92 / 8,95: a média encolhe o deslocamento em ~14–18%.

**Conclusão: NEGATIVO no regime de produção.** No passo único o ensemble de 11 vale +2,7 sobre a média das seeds isoladas (63,17 vs 60,48), mas fica abaixo da seed 53 (64,94); `top5` supera a seed 53 por 0,7 (65,66), com seleção no alvo. Em 2 passos o ganho some: `all` empata com a média das seeds em `prod` (51,44 vs 51,58; DE 45,4 vs 45,8; direção 53,2 vs 53,5) e perde em `g2`; `top5` em `prod` (51,98) fica 3,2 abaixo da seed 53 isolada (55,14). O critério do E081 (DE + direção acima de 2 erros-padrão) não é atendido.

**Limitações:** checkpoints treinados em uma transição; média aritmética apenas (não testada média em log-proporção nem pesos); uma seed de geração.

**Comandos:** `uv run --no-sync python -m src.scripts.run_e082_ensemble_proxy --output-dir outputs/population_transformer/E082/run`; pontuação e hold-out como no E081.

**Artefatos (git-ignored):** `outputs/population_transformer/E082/` (`run/` com 12 `.h5ad` e `report.json`; `scores/`; `holdout/`; `logs/`).

**Decisão:** ensemble não adotado para o rollout; não retreinar o E075 em outras seeds por este motivo.

## E083 — Origem da inflação de sangue e de outras linhagens no rollout E12.5 (2026-11-10, só inferência)

**Pergunta (pedido do responsável):** de onde vem o excesso de células de sangue no rollout, e o mesmo ocorre com outros tipos? Hipóteses herdadas do E078: (a) massa de proporção em grupos vazios/composição; (b) decoder somando globina às âncoras; acrescentada (c) reancoragem: a célula copiada é o vizinho mais próximo do latente previsto, não a célula sorteada.

**Método:** `src/scripts/analyze_e083_blood_origin.py` refaz o pipeline do E075 (checkpoint `E077/e075_small_checkpoint_used.pt`, seed 42) e mede, em cada passo, a fração de cada linhagem (marcadores do E079; limiar = p90 no pool E10.5 real; sangue também por globina ≥5%) em: pool de origem → células sorteadas pela composição prevista → âncoras (vizinho mais próximo) → saída. Braços: submetido (γ_center 1/1, γ_prop 1,5/1,5) e 3/2. A saída de cada passo vem do `rollout_step` inalterado e é **bit a bit idêntica** aos arquivos do E080/E079.

**Resultados, braço submetido** (% de células):

| passo | população | sangue ≥5% | blood | neural | mesênquima | cardíaco | endoderma | endotélio | epitélio |
|---|---|---|---|---|---|---|---|---|---|
| 1 | pool E10.5 real | 15,2 | 10,0 | 10,0 | 10,0 | 10,0 | 5,7 | 10,0 | 10,0 |
| 1 | sorteio | 3,4 | 2,1 | 11,0 | 9,3 | 17,2 | 6,7 | 12,2 | 12,6 |
| 1 | âncora | 3,4 | 2,1 | 11,0 | 9,3 | 17,2 | 6,6 | 12,2 | 12,6 |
| 1 | saída E11.5 | 9,1 | 3,8 | 11,3 | 21,2 | 16,8 | 6,7 | 12,2 | 10,1 |
| 2 | sorteio | 8,8 | 3,7 | 11,7 | 19,1 | 16,0 | 7,4 | 9,7 | 9,3 |
| 2 | âncora | 8,8 | 3,7 | 11,7 | 19,1 | 16,0 | 7,4 | 9,7 | 9,2 |
| 2 | saída E12.5 | 35,6 | 13,5 | 11,3 | 26,3 | 14,9 | 7,5 | 8,9 | 6,2 |

Braço 3/2: passo 1 sorteio 0,7% → âncora 3,0% → saída 56,8% de sangue; mesênquima 7,5 → 10,2 → 28,1; epitélio 14,1 → 10,7 → 3,2 (0,3 no E12.5); cardíaco sobe no sorteio (10 → 23,4).
Outras medidas: mudança decodificada média nas globinas (log) em âncoras **não** sanguíneas +0,75 por passo no braço submetido (+2,04 no passo 1 do 3/2); em âncoras sanguíneas +1,5 a +2,0. Células de saída com sangue ≥5% cuja âncora não era sangue: 5,7% (passo 1) e 26,8% (passo 2) no submetido; 54,3% no passo 1 do 3/2. Âncora ≠ célula sorteada: 0,5% / 2,3% no submetido; 44% no 3/2 (grupo diferente em 20% / 7%), com até 105 reutilizações da mesma âncora. Marcadores presentes nos 512 genes de entrada: globinas 6/7, cardíaco 4/4, epitélio 3/3, mesênquima 2/4, neural 0/5, endoderma 0/4, endotélio 0/3.

**Conclusão:**
- **(b) confirmada: a inflação de sangue vem do decoder.** A mudança decodificada soma ~+0,75 log (×2,1 em contagens) por passo às globinas de qualquer célula que já tenha alguma leitura de globina, inclusive células não sanguíneas; isso as leva acima do limiar. Com γ=3 o acréscimo é +2,0 log (×7,7).
- **(a) refutada:** a composição prevista **reduz** o sangue (15,2% → 3,4% no sorteio do passo 1).
- **(c) irrelevante no braço submetido** (âncora = sorteada em >97%); relevante só com γ alto, onde 44% das células trocam de âncora, mas a troca explica só +2 pontos de sangue.
- **Outras linhagens:** o mesênquima infla pelo mesmo mecanismo (9,3% → 21,2% → 26,3%, sem mudança de composição). O epitélio é esvaziado pelo decoder (12,6 → 10,1; 9,3 → 6,2). O cardíaco sobe pela composição (10 → 17,2%), não pelo decoder. Neural, endoderma e endotélio ficam estáveis (nenhum marcador deles está nos 512 genes de entrada).

**Limitações:** o contrafactual `sem_troca` e a reimplementação da decodificação no script não são bit a bit iguais à saída do passo (perfis diferem ≤0,1 ponto no braço submetido); as conclusões usam a saída real. Linhagens definidas por poucos marcadores e limiar p90. Por que o decoder linear soma globina de forma global não foi testado (interpretação do agente: a direção "tempo" no latente é correlacionada com globina nos três estágios de treino). Não se sabe a fração real de cada linhagem no E12.5.

**Comando:** `uv run --no-sync python -m src.scripts.analyze_e083_blood_origin` (sob `systemd-run ... MemoryMax=22G`). **Artefatos (git-ignored):** `outputs/population_transformer/E083/report.json`, `run.log`.

**Decisão:** nenhuma; correções a propor ao responsável (restringir a mudança decodificada de genes marcadores às células da própria linhagem).

## E084 — Gate de linhagem na mudança decodificada: proxy E10.5 e produção E12.5 (2026-11-10, só inferência)

**Hipótese (do E083; aprovada pelo responsável):** aplicar a mudança decodificada dos genes marcadores só às células da própria linhagem remove a inflação de sangue/mesênquima e permite subir γ (alavanca de MMD/variograma) sem quebrar a biologia. Proporções dos grupos continuam vindo do modelo.

**Critérios declarados antes de rodar:** proxy: custo no LB local por braço de γ (regra do E081); produção: sangue, linhagens, maior grupo, diversidade, gene dominante, zeros, comparados ao E10.5 real e ao arquivo submetido.

**Código (autoria: o módulo do gate, o parâmetro `change_gate` e a flag do E075 foram escritos pelo agente principal; `run_e084_gate_proxy.py` e o teste, por um agente Sonnet; tudo revisado pelo agente principal):** `src/scripts/e084_lineage_gate.py` (`make_gate`), parâmetro `change_gate=None` em `decode_zero_weighted_change`, `generate_zero_weighted` e `rollout_step` (padrão inalterado), flag `--lineage-gate {none,blood,all}` em `run_e075_rollout_e125.py`, `src/scripts/run_e084_gate_proxy.py`, `tests/test_e084_lineage_gate.py` (23 testes passam com `test_encoders.py`). Branch `togs` sobre `c9f5f11`, não commitado.

**Gate:** para cada célula gerada, linhagem decidida pela âncora (fração das contagens nos marcadores): sangue = globinas ≥5%; mesênquima (Prrx1, Col1a1, Col3a1, Twist1) e epitélio (Krt8, Krt18, Epcam) = acima do p90 da população real de partida. A mudança decodificada dos marcadores da linhagem L é zerada nas células fora de L; demais genes intocados. `blood` = só globinas; `all` = as três. Mesmo gate nos dois passos.

**Sanidade:** sem gate, `s53_prod`, `s53_g2` e `s53_single` são bit a bit iguais ao E081.

**Proxy (seed 53; E8.5 real → E9.5 previsto → E10.5; LB local total, DE/Dir/MMD/Vario):**

| braço γ | sem gate | gate blood | gate all |
|---|---|---|---|
| single (γ3, 1 passo) | 64,94 (52,9/63,8/75,7/65,3) | 64,95 | 64,90 |
| prod (1/1, prop 1,5) | 55,14 (48,8/57,0/59,1/54,7) | 53,83 (47,0/56,5/57,4/53,6) | 53,62 |
| 1,5/1,5 | 58,37 (48,7/58,4/65,8/59,4) | 57,92 | 57,44 |
| 2/2 | 59,25 (47,8/57,3/67,2/64,1) | 59,46 (47,9/57,6/67,8/63,7) | 59,41 |
| 3/2 | 59,01 (48,9/57,0/66,6/62,9) | 59,28 (49,2/57,1/66,4/63,9) | 58,48 |

Diagnósticos do proxy: sangue ≥5% previsto 1,1–5,4% em todos os braços (E10.5 real 14,7%); zeros 0,880–0,887 e 3.650–3.870 genes detectados por célula nas previsões, contra 0,909 e 2.932 no E10.5 real (as previsões herdam a profundidade do E8.5/E9.5: 0,879/0,878 de zeros, 3.895/3.942 genes).

**Sangue real por estágio (globina ≥5% / ≥20%):** E8.5 0,8% / 0,0%; E9.5 0,7% / 0,0%; E10.5 15,3% / 5,3%.

**Produção E12.5 (checkpoint do E075; % de células; linhagens = acima do p90 do E10.5 real, que vale 10% por construção):**

| braço | sangue ≥5% | mesênquima | cardíaco | epitélio | neural | maior grupo | grupos >1% | dominante med/p90 | > máx real | zeros |
|---|---|---|---|---|---|---|---|---|---|---|
| 1/1 p1,5 sem gate (**submetido, 68,93**) | 35,6 | 26,0 | 15,5 | 5,3 | 11,8 | 0,201 | 22 | 3,2/14,2 | 5,3 | 0,901 |
| 1/1 p1,5 blood | 4,1 | 28,0 | 15,3 | 6,7 | 10,7 | 0,179 | 25 | 2,5/5,0 | 3,7 | 0,903 |
| 1/1 p1,5 all | 4,1 | 10,6 | 16,3 | 7,3 | 11,7 | 0,163 | 26 | 2,6/5,0 | 3,8 | — |
| 1,5/1,5 sem gate | 54,2 | 31,9 | 15,7 | 3,1 | 10,5 | 0,160 | 19 | 6,1/43,0 | 20,7 | — |
| 1,5/1,5 blood | 3,6 | 34,3 | 15,7 | 5,7 | 11,1 | 0,173 | 20 | 3,3/8,0 | 3,7 | 0,902 |
| 1,5/1,5 all | 3,5 | 10,3 | 15,0 | 4,8 | 12,8 | 0,159 | 22 | 3,3/8,3 | 3,6 | — |
| 2/2 sem gate | 63,8 | 30,9 | 15,1 | 1,0 | 11,3 | 0,235 | 16 | 12,5/67,3 | 33,8 | — |
| 2/2 blood | 4,9 | 39,5 | 15,0 | 3,9 | 12,5 | 0,141 | 19 | 4,2/17,3 | 3,9 | 0,903 |
| 2/2 all | 5,2 | 11,1 | 16,7 | 3,8 | 12,5 | 0,128 | 19 | 4,2/17,7 | 4,0 | 0,902 |
| 3/2 sem gate | 64,3 | 37,5 | 9,3 | 0,3 | 11,5 | 0,211 | 15 | 14,4/66,3 | 34,0 | — |
| 3/2 blood | 2,8 | 41,4 | 12,3 | 3,7 | 15,1 | 0,107 | 19 | 5,2/23,9 | 8,3 | 0,908 |
| 3/2 all | 2,8 | 8,3 | 11,7 | 3,8 | 14,4 | 0,108 | 19 | 5,0/24,5 | 9,4 | — |

**Conclusão: PARCIAL.**
- O gate elimina o mecanismo do E083: sem ele o sangue vai a 36–64%; com ele fica em 3–5% em qualquer γ, e as células com gene acima do máximo real caem de até 34% para ~4% (8–9% em 3/2).
- **Mas corrige demais:** 3–5% de sangue no E12.5 é menos que os 15,3% do E10.5 real de partida. A composição prevista pelo modelo encolhe os grupos de sangue; o aumento de sangue que o modelo "sabia" fazer vinha justamente da mudança decodificada. Nos dados reais o sangue saltou de 0,7% (E9.5) para 15,3% (E10.5), logo não há base para afirmar que 36% (arquivo que pontuou 68,93) está errado nem que 4% está certo.
- No proxy o gate é neutro no LB com γ ≥ 1,5 (±0,5) e custa 1,3 no regime de produção; **não eleva o variograma**. O variograma segue dependendo de γ (54,7 em `prod` → 64,1 em 2/2).
- O proxy não julga o sangue: prevê 1–5% com ou sem gate contra 14,7% reais.
- O gate `all` segura o mesênquima em ~10% (por construção do critério p90) e não recupera o epitélio.

**Limitações:** proxy em uma seed (53); gate definido por poucos marcadores e limiares a priori; para mesênquima/epitélio o diagnóstico usa o mesmo limiar do gate (circular); fração real de cada linhagem no E12.5 desconhecida.

**Comandos:** `uv run --no-sync python -m src.scripts.run_e084_gate_proxy --output-dir <dir> --model-seeds 53`; `score_e105_local` como no E081; produção: `run_e075_rollout_e125 --load-checkpoint outputs/population_transformer/E077/e075_small_checkpoint_used.pt --device auto --composition-diag --step-gammas G1 G2 [--prop-gammas 1.5 1.5] --lineage-gate {blood,all}`; `analyze_e079_production E084 <braços de referência>`.

**Artefatos (git-ignored):** `outputs/population_transformer/E084/` (`run_s53/` com 15 `.h5ad` e `report.json`, gerados pelo agente Sonnet numa pasta temporária e movidos; `scores/`; 8 pastas `prod_*`; `production_report.json`; `logs/`).

**Decisão:** nenhuma; nenhum arquivo do E084 é recomendado como segunda submissão no estado atual.

## E085 — Gate de linhagem parcial (fator 0,25 / 0,5 fora da linhagem) (2026-11-10, só inferência)

**Hipótese (proposta do responsável):** zerar a mudança dos marcadores fora da linhagem (E084) é rígido demais, porque globinas também aparecem em outras células e células em transição ficam presas. Multiplicar essa mudança por um fator parcial permite subir γ sem a explosão de sangue, com sangue intermediário. Fator escolhido a priori (0,25 e 0,5). Fator × γ = γ efetivo das globinas nas células não sanguíneas.

**Código (agente Sonnet, revisado pelo agente principal):** `make_gate(..., factor=0.0)` em `e084_lineage_gate.py` (`= 0` original mantido para fator 0; senão `*= factor`); flag `--lineage-gate-factor` em `run_e075_rollout_e125.py`; `--arms/--gates/--gate-factor` em `run_e084_gate_proxy.py`; novo teste (4 testes do E084 passam; 24 com `test_encoders.py`). Padrão bit a bit: `--lineage-gate blood` γ 2/2 com fator 0 reproduz `E084/prod_g2_g2_blood`.

**Produção E12.5** (checkpoint do E075; % de células):

| braço | sangue ≥5% (E11.5 → E12.5) | sangue ≥20% | mesênquima | cardíaco | epitélio | maior grupo | grupos >1% | dominante med/p90 | > máx real |
|---|---|---|---|---|---|---|---|---|---|
| **submetido** (γ 1/1, prop 1,5, sem gate; 68,93) | 9,1 → 35,6 | 10,1 | 26,0 | 15,5 | 5,3 | 0,201 | 22 | 3,2/14,2 | 5,3 |
| 1,5 blood f0,25 | 3,9 → 5,4 | 3,5 | 34,1 | 16,8 | 5,7 | 0,169 | 22 | 3,3/7,9 | 3,6 |
| 1,5 blood f0,5 | 5,6 → 19,7 | 5,2 | 34,5 | 17,0 | 4,7 | 0,170 | 20 | 3,5/9,8 | 4,9 |
| 1,5 all f0,25 | 3,9 → 5,1 | 3,7 | 15,0 | 14,9 | 5,5 | 0,175 | 21 | 3,3/7,9 | 3,9 |
| 1,5 all f0,5 | 5,6 → 19,9 | 5,6 | 22,1 | 15,3 | 5,6 | 0,179 | 21 | 3,5/9,5 | 5,4 |
| 2 blood f0,25 | 2,6 → 8,9 | 4,9 | 38,7 | 16,1 | 4,1 | 0,139 | 19 | 4,2/16,8 | 3,9 |
| 2 blood f0,5 | 6,9 → 33,5 | 11,4 | 38,1 | 16,3 | 3,1 | 0,127 | 19 | 5,2/24,7 | 8,2 |
| 2 all f0,25 | 2,6 → 8,7 | 5,7 | 15,3 | 15,7 | 3,5 | 0,139 | 19 | 4,2/17,0 | 4,3 |
| 2 all f0,5 | 6,9 → 33,4 | 11,5 | 25,1 | 17,2 | 2,8 | 0,117 | 19 | 5,0/24,6 | 7,7 |
| 2/2 sem gate (E079) | 35,0 → 63,8 | 42,9 | 30,9 | 15,1 | 1,0 | 0,235 | 16 | 12,5/67,3 | 33,8 |

**Proxy E10.5 (seed 53; total, DE/Dir/MMD/Vario):** referências E084 sem gate: 1,5/1,5 = 58,37 (48,7/58,4/65,8/59,4); 2/2 = 59,25 (47,8/57,3/67,2/64,1); regime de produção = 55,14 (48,8/57,0/59,1/54,7).

| braço | f0,25 | f0,5 |
|---|---|---|
| 1,5 blood | 58,85 (49,2/58,5/66,1/60,5) | 57,51 (48,0/57,6/64,0/59,6) |
| 1,5 all | 57,71 (48,5/58,1/64,0/59,4) | 58,48 (48,6/58,3/65,8/60,1) |
| 2 blood | 59,00 (47,6/57,6/66,6/63,6) | 59,12 (47,7/57,5/66,8/63,9) |
| 2 all | 60,14 (48,2/58,3/68,4/65,0) | 59,04 (47,4/57,3/67,1/63,6) |

**Leitura:**
- O fator controla o sangue de forma graduada: no E12.5, f0 → f0,25 → f0,5 dá ~4% → 5–9% → 20% (γ 1,5) ou 33% (γ 2). Com γ 2 e f0,5 o sangue fica igual ao do arquivo submetido (33% vs 36%), com γ efetivo 1 nas globinas fora do sangue, como previsto.
- No proxy, os 8 braços ficam entre 57,5 e 60,1, todos dentro de ~1 ponto da referência sem gate do mesmo γ (uma seed; ruído pareado ~0,3–0,6 no E081). O fator não muda a nota no E10.5; o variograma acompanha o γ (≈60 com 1,5, ≈64 com 2) e fica 5–10 pontos acima do regime de produção (54,7).
- Custos no E12.5 com γ 2: epitélio 2,8–4,1% (submetido 5,3%), cauda do gene dominante p90 17–25% (submetido 14%), células acima do máximo real até 8%. O gate `all` contém o mesênquima (15–25% vs 34–39% com só `blood`).

**Limitações:** uma seed no proxy; o proxy não reproduz o sangue (1,6–3,6% em todos os braços); fator escolhido a priori; a fração real de sangue/mesênquima no E12.5 é desconhecida.

**Artefatos (git-ignored):** `outputs/population_transformer/E085/` (8 pastas `prod_g{γ}_{gate}_f{F}`, `production_report.json`, `proxy/` com 8 `.h5ad` e `report_f0.25.json`/`report.json` (f0,5), `scores/`, `logs/`). Falha registrada: as duas execuções do proxy usaram o mesmo diretório e o `report.json`/`config.json` de f0,25 foi sobrescrito; o `report.json` foi copiado antes, o `config.json` não.

**Decisão:** nenhuma; escolha da segunda submissão é do responsável.

## E086 — Tipos celulares oficiais nas previsões e filtro de dissecção do E12.5 (2026-11-10, só inferência)

**Motivação:** a página de protocolo da competição (verificada) diz que E8.5–E10.5 foram coletados com tecido ao redor e o E12.5 com "most of the surrounding tissue removed". Hipótese: as previsões E12.5 carregam tecido não cardíaco que o alvo não tem; removê-lo por reamostragem aproxima a composição. Desenho aprovado pelo responsável (classificador com os três estágios, sugestão dele).

**Decisões declaradas antes de rodar:** mapa de rótulos oficiais (`obs['celltype']`) → classes: cardiac (todos os `-CM`, endocárdios, Epicardium, Proepicardium, Early VIC, JCF); blood; surrounding (Foregut, Gut Endoderm, Hepatocyte, Surface Ectoderm, Epithelium, Paraxial Mesoderm, Neural Tube, EXEM, ST, pPHM, aPHM); ambiguous (pSHF, aSHF, Pericardium, NCC, NCC-derived, BEC, Macrophage, Endothelium). Gate: acurácia de classe ≥ 0,80 em teste. Pesos dos braços: control 1/1/1/1; partial surrounding 0,25; strong surrounding 0 e ambiguous 0,5 (cardiac e blood sempre 1).

**Código (agente Sonnet, revisado pelo agente principal):** `src/scripts/e086_celltype_knn.py` (2.000 genes de maior variância nos 3 estágios, padronização, PCA 50, kNN k=15 ponderado por distância, rótulo fino), `src/scripts/run_e086_dissection_filter.py`, `tests/test_e086_celltype_knn.py` (3 passam). Rótulos usados só para decidir o sorteio; não aparecem nos arquivos (`obs` só com `group_id`).

**Classificador:** 5.000 células por estágio (seed 42), 80/20 estratificado. Acurácia em teste (fino / classe): E8.5 0,866/0,946; E9.5 0,830/0,938; E10.5 0,839/0,905; global 0,845/**0,930** (gate atendido). Confusão principal: ambiguous ↔ surrounding (66 e 49 de ~1.600). Classificador final treinado com 100% das células; a linha "E10.5 com rótulos previstos" é trivialmente igual à verdadeira (células do treino) e não é evidência.

**Composição por classe (%):**

| população | cardiac | blood (rótulo) | surrounding | ambiguous | sangue por globina ≥5% |
|---|---|---|---|---|---|
| E10.5 real | 48,2 | 15,0 | 21,9 | 14,9 | 15,3 |
| 1ª submissão E12.5 (68,93) | 46,0 | 4,1 | 29,2 | 20,7 | 35,6 |
| 2ª submissão E12.5 (escolhida) | 47,8 | 4,5 | 26,8 | 20,9 | 19,9 |
| gen5000 (receita da 2ª, 5.000 células) | 50,8 | 4,2 | 28,8 | 16,2 | 21,0 |
| control | 49,9 | 3,9 | 29,8 | 16,3 | 20,3 |
| partial | 64,5 | 4,4 | 11,3 | 19,8 | 15,3 |
| strong | 79,3 | 6,6 | 0,0 | 14,1 | 13,7 |

Rótulos finos principais (strong): Endocardium-2 13,1; Epicardium 9,8; RV-CM 9,5; LV-CM 9,3; Endocardium-1 8,3; OFT-CM 7,7; Early VIC 7,4; pSHF 7,4; Blood 6,6. Na 2ª submissão: pSHF 8,6; Surface Ectoderm 8,2; pPHM 6,9; aPHM 6,3; ST/Hepatocyte presentes.

Diagnósticos dos braços (zeros / genes por célula mediana / gene dominante med e p90): control 0,902/3.220/3,6%/9,1%; partial 0,897/3.421/3,5%/8,9%; strong 0,894/3.566/3,6%/9,9%; 2ª submissão 0,902/3.194/3,5%/9,5%. Linhagem por marcadores (strong vs 2ª submissão): cardíaco 23,6 vs 13,6; epitélio/ectoderma 1,7 vs 6,2; mesênquima 28,5 vs 22,1.

**Achados:**
1. O modelo **aumenta** o tecido ao redor (21,9% no E10.5 real → 27–30% nas previsões E12.5), na direção oposta à do protocolo do E12.5.
2. O sangue das previsões é quase todo **globina em células de outros tipos**: o classificador vê 4–5% de células de sangue, mas 20–36% têm globina ≥5%. No E10.5 real as duas medidas coincidem (15,0 vs 15,3). A composição prevista encolhe o sangue verdadeiro (como no E083); o "sangue" restante é contaminação vinda do decoder, mesmo com o gate parcial.
3. Os braços partial/strong elevam o cardíaco para 65/79% sem degradar zeros, gene dominante ou diversidade de forma relevante.

**Validação:** os 3 braços: 1.500 × 32.285, float32, finitos, não negativos, ordem de genes igual, `validate_task1_output` com limites do T1:test. SHA-256: control `38ad579f…abfd8`; partial `64b07f35…a73c3`; strong `f5275513…3f24b`.

**Limitações:** classificador treinado em E8.5–E10.5 aplicado a células previstas (mudança de distribuição); alguns rótulos "ao redor" podem contribuir ao coração mais tarde (aPHM/pPHM → polo arterial); pesos não calibrados; sorteio sem reposição do numpy não é exatamente ∝ peso; nenhuma métrica local mede E12.5.

**Artefatos (git-ignored):** `outputs/population_transformer/E086/` (`gen5000/`, `arms/{control,partial,strong}/`, `report.json`, `summary.md`, `phase1.joblib`, `logs/`).

**Decisão:** nenhuma; o responsável decide se troca a 2ª submissão.

### E086b — Braço intermediário do filtro (tecido ao redor com peso 0,15) (2026-11-10)
Pedido do responsável. Mira a extrapolação linear da fração de tecido ao redor nos rótulos oficiais (38% → 30% → 22% em E8.5/E9.5/E10.5; ≈ 6% em E12.5). Script `src/scripts/run_e086b_mid_arm.py` (classificador em cache do E086, mesmas 5.000 células de `gen5000`, `draw_arm` seed 42; demais braços intocados). Pesos: surrounding 0,15; ambiguous, cardiac e blood 1.
Resultado `arms/mid15/e12_5_dissection_mid15_1500.h5ad`: coração 66,0%, sangue (rótulo) 5,5%, ao redor 6,5%, ambíguos 22,1%; globina ≥5% 16,1% (≥20%: 6,2%); 18 tipos >1%; zeros 0,897; genes detectados (mediana) 3.377; gene dominante mediana 3,6% e p90 10,0%. Válido para T1:test (1.500 × 32.285, float32, finito, não negativo, ordem de genes igual, `obs` só `group_id`). SHA-256 `0adf78f66be292cfb90e48064a5216b6fed3324519d0763ec3cb5deb5f717257`. Relatório: `outputs/population_transformer/E086/report_mid15.json`.

## E087 — Ensaio de dissecção: 3 γ × 4 filtros × 4 gabaritos E10.5 (2026-11-11, só inferência)
**Hipótese:** sem saber o nível de dissecção do E12.5, medir qual filtro de previsão é mais seguro contra gabaritos E10.5 com 4 níveis de tecido ao redor (orig 20,7%, 15%, 5%, 0%).
**Configuração:** `src/scripts/run_e087_dissection_assay.py --phase all`; proxy 2 passos E8.5→E9.5→E10.5, modelo seed 53, gate `all` f0,5, γ ∈ {1; 1,5; 2}, 5.000 células geradas por γ; cota exata de ao redor por sorteio (seed 42) com classificador kNN do E086; gabaritos = 1.249 células do placar T1:val com remoção aninhada de ao redor (seed 0).
**Validação:** geração γ1,5 de 1.500 células bit-idêntica ao arquivo do E085; esse arquivo pontua 58,48 no gabarito orig (igual ao E085).
**Resultados (total, linhas = previsão, colunas = gabarito orig/s15/s05/s00):** g1 50,1–51,9; g1,5 54,1–56,0; g2 orig 58,73/58,39/57,33/56,81; g2 s05 58,58/58,43/58,17/57,97 (melhor pior-caso).
**Achados:** γ domina (~3 pontos por degrau); filtro vale ≤ ~1,5 ponto e fica dentro do ruído do sorteio (1.500 de 5.000 vs 1.500 gerados diretamente: 55,79 vs 58,48); o filtro sobe MMD e baixa variograma.
**Artefatos (git-ignored):** `outputs/population_transformer/E087/`.
**Decisão do responsável:** manter a candidata mid15 (E086b) para a 2ª submissão; atacar o variograma pelo modelo (E088).

## E088 — Diagnóstico do variograma no proxy E10.5 (2026-11-11, só inferência)
**Hipótese:** descobrir o que no variograma vale atacar: estrutura conjunta gene-gene, fração de zeros ou intensidade.
**Configuração:** `src/scripts/run_e088_variogram_diag.py` (seed 88 nas cirurgias; variograma em 20 seeds de pares). Previsões do E087; gabarito principal = metade A do placar com 5% de ao redor (1.043 células); teto = metade B (mesmo filtro, seed 1); piso = E9.5 do placar. Reprodução do E087: 0,003633 = 0,003633.
**Resultados (variograma em escala LB, seed 0 / média de 20 seeds de pares ± dp):**
| comparação | LB s0 | média ± dp |
|---|---|---|
| teto: metade B vs A (s05) | 99,4 | 99,4 ± 0,1 |
| teto com genes embaralhados independentemente | 97,7 | 97,7 ± 0,1 |
| piso: E9.5 | 50,8 | 50,2 ± 0,6 |
| g1 orig / g1,5 orig / g2 orig / g2 s05 | 51,7 / 56,3 / 60,7 / 59,3 | ±0,6–0,8 |
| g2 s05 com marginais trocadas pelas do gabarito (quantile map) | 100 | 100 |
| idem, depois embaralhada | 100 | 100 |
| g2 s05 só com fração de detecção por gene corrigida | 90,5 | 89,9 ± 0,4 |
| g2 s05 só com intensidade (média dos não-zeros) corrigida | 45,7 | 45,5 ± 0,4 |
**Achados:**
1. O variograma, nesta escala, mede quase só as marginais por gene: embaralhar cada gene entre células (destrói toda coexpressão) custa 1,7 ponto no teto, e marginais corretas sobre a ordem das células prevista dão 100.
2. O erro é a **fração de detecção**: a previsão detecta cada gene em ~26% mais células (mediana, genes >1%) e tem 3.867 genes por célula vs 3.169 no gabarito; a intensidade dos não-zeros fica 23% abaixo. Corrigir só os zeros leva a ~90; corrigir só a intensidade piora.
3. 98% do erro vem de pares com algum gene detectado em >5% das células; viés positivo (previsão com |x_i − x_j| maior). Pares com gene que mais mudou E9.5→E10.5 (6% dos pares) carregam 41% do erro (teto: 14%).
4. A detecção vem do estágio de partida: E8.5 3.847, E9.5 3.906, E10.5 2.803 genes/célula (mediana, 1.500 células por arquivo). A queda no E10.5 é um salto técnico (profundidade/lote), não uma tendência; um modelo treinado em E8.5–E9.5 não tem como prevê-la. O piso E9.5 já tem a mesma detecção da previsão.
5. Filtro: o s05 detecta um pouco mais (3.867 vs 3.807 genes/célula, razão 1,264 vs 1,229), o que explica a perda de ~1 ponto de variograma.
6. Candidata mid15 (E12.5): 3.377 genes/célula, acima dos 2.803 do E10.5 de partida. O E12.5 é de núcleos (protocolo diferente); a detecção dele é desconhecida.
**Limitações:** cirurgias usam o gabarito (contrafactuais, não candidatos); um único modelo (seed 53) e uma γ por linha.
**Artefatos (git-ignored):** `outputs/population_transformer/E088/results.json`, `logs/diag.log`.
**Decisão:** pendente do responsável (ver STATUS).

## E089 — Filtro de valores pequenos (x < t → 0) na previsão de passo único 64,94 (2026-11-11, só inferência)
**Hipótese (do responsável):** zerar valores pequenos da previsão (resíduo do decoder) melhora o variograma sem custo nos outros componentes.
**Configuração:** `src/scripts/run_e089_threshold.py`; previsão `E072/gen/ae256_s53_mg3/e10_5_small_zero_0_1500.h5ad`; gabarito = placar T1:val (1.249); t ∈ {0; 0,05; 0,1; 0,2; 0,3; 0,4; 0,5; 0,64; 0,8}, com e sem renormalização; variograma também em 10 seeds de pares.
**Fato dos dados reais:** os valores são log(1 + 10⁴·k/N) com k inteiro; zeros = 88–91% das entradas. O menor valor não-zero por célula tem mediana 0,65 (E8.5/E9.5) e 0,93 (E10.5); <0,3 em só 0,5–2,5% das células. A previsão tem valores mínimos ~0,005 (fora da grade de contagens).
**Resultados (total / variograma / genes por célula mediana; sem renormalização):** t0 64,94 / 65,3 / 3.918; t0,1 65,11 / 66,3 / 3.832; t0,2 65,38 / 67,5 / 3.771; **t0,3 65,64 / 69,2 / 3.585**; t0,4 65,48 / 70,1 / 3.370; t0,5 64,14 / 67,5 / 3.032; t0,64 59,21 / 54,1 / 2.451; t0,8 51,33 / 35,9 / 1.845. DE, direção e MMD ficam estáveis até 0,3–0,4 e caem a partir de 0,5. Renormalizar não muda nada relevante.
**Conclusão:** ganho real porém pequeno (+0,7 no total, +4 no variograma em 0,3); acima de ~0,4 o corte apaga genes de verdade. Um corte duro tira os mesmos valores de todas as células, enquanto os zeros reais dependem da profundidade de cada célula, por isso fica longe do oráculo do E088 (~90).
**Artefatos:** `outputs/population_transformer/E089/results.json`.
**Decisão:** pendente do responsável (aplicar t≈0,2–0,3 na candidata E12.5).

## E090 — Arredondar a previsão para contagens inteiras (2026-11-11, só inferência)
**Hipótese (do responsável):** arredondar cada célula prevista para a grade de contagens (k inteiro, N por célula) melhora mais que o corte do E089.
**Configuração:** `src/scripts/run_e090_count_rounding.py`; previsão 64,94 (E072 ae256_s53_mg3); c = round(expm1(x)·N/1e4), x' = log1p(1e4·c/Σc). N real por célula = 1e4/expm1(menor não-zero): E9.5 mediana 10.837 (p10 6.043, p90 20.929); E10.5 metade B 6.607 (2.578–14.850). Gabarito = metade A do placar (2.947 genes/célula mediana).
**Resultados (total / variograma s0 / variograma 10 seeds / genes por célula):** controle 64,94 / 65,3 / 64,7 / 3.918; corte 0,3 65,64 / 69,2 / 68,4 / 3.585; a) N fixo E9.5 65,86 / 70,1 / 69,2 / 3.416; b) N sorteado E9.5 (3 seeds) 65,79–65,91 / 70,7–70,8 / 69,8–69,9 / 3.220–3.270; c) oráculo N E10.5 (3 seeds) 61,59–62,02 / 57,8–59,1 / 57,1–58,4 / 2.420–2.490.
**Achados:** arredondar ganha só ~0,2 do corte 0,3 (empate prático). Com o N verdadeiro do alvo piora 3 pontos: o arredondamento determinístico zera todo gene abaixo de meia molécula, enquanto a amostragem real dá 1 molécula a parte deles, e a detecção cai abaixo da real (2.450 vs 2.947).
**Decisão:** pela regra declarada, empate → corte simples. Aplicado na mid15 (E090b).

### E090b — Corte na candidata mid15 (2026-11-11)
`src/scripts/run_e090b_mid15_cut.py`; mid15 original intacta. Genes/célula 3.377 → 3.333 (t0,2) / 3.270 (t0,3); zeros 0,897 → 0,902 / 0,906; massa removida mediana 4,6 / 18,5 de 10.000. Arquivos válidos (1.500 × 32.285, float32, não negativos, `validate_task1_output`): `outputs/population_transformer/E090/mid15_cut/e12_5_mid15_cut02_1500.h5ad` (SHA-256 `65217fd1…3ec5`), `…cut03_1500.h5ad` (`f928cb7c…4b78`). Efeito na mid15 bem menor que no proxy (−107 vs −333 genes/célula em 0,3): a mid15 tem pouco resíduo abaixo de 0,3. Decisão do responsável pendente.

## E091 — Diagnóstico do variograma após o corte 0,3 (passo único 64,94) (2026-11-11, só inferência)
**Configuração:** `src/scripts/run_e091_variogram_diag_cut.py` (funções do E088; seed 91); previsão E072 ae256_s53_mg3 com x<0,3→0; gabarito = metade A do placar (1.249, orig); variograma em 20 seeds de pares.
**Variograma (LB média):** controle 64,6; corte 68,2; corte + zeros por gene corrigidos 91,2; corte + intensidade 64,7; corte + zeros + intensidade 100; teto 100; piso 49,7.
**Achados:**
1. Ainda é a detecção gene a gene: entre genes >5%, 41% são detectados >1,2× o real e 8% <0,8×; intensidade dos não-zeros 17% abaixo (só importa depois de acertar os zeros).
2. Genes que mais mudaram E9.5→E10.5 (5% maiores |Δmédia|; 6% dos pares) carregam 40% do erro (teto 15%). Dos 1.067: 192 sobem, 875 descem. A previsão percorre **23%** do caminho nos que sobem e **80%** nos que descem (mediana); 9% andam na direção errada. O modelo desliga bem e liga mal.
3. Maiores contribuições: globinas embrionárias (Hbb-bh1, Hbb-y, Hba-x, Hba-a1/a2: detecção real 48–82% vs prevista 9–29%; salto do sangue no E10.5), genes de cardiomiócito altos demais (Myl4, Ttn, Actc1, Acta2: ~2× a detecção real; queda de CM no E10.5), Xist/Uty (proporção de sexo da amostra, não previsível). O erro é espalhado: 1.000 genes = 37%.
4. Limitação: atribuição por gene divide o erro do par entre os dois genes, então genes nunca expressos aparecem no topo por tabela (Gm*, Cd70); ignorar.
**Leitura:** o erro restante é composição/programas novos do E10.5 (sangue que surge, CM que cai) e a incapacidade de ligar genes. Hipótese mecânica a testar: as células previstas herdam os zeros da célula âncora real, então um gene ausente nas âncoras não consegue ligar.
**Artefatos:** `outputs/population_transformer/E091/results.json`. **Decisão:** pendente do responsável.

## E092 — γ por grupo × gene (top 20% por grupo) no proxy de 2 passos (2026-11-11, só inferência)
**Hipótese (do responsável):** em cada grupo K-means, γ maior nos top 20% genes e menor no resto melhora o proxy, sobretudo o variograma.
**Código:** gancho opcional `group_hook(anchor, change, groups) -> (change, allow)` em `decode_zero_weighted_change` (`nonlinear_pca.py`), repassado por `generate_zero_weighted` e `rollout_step`; None = inalterado (controle s42 bit-idêntico ao arquivo do E085). Script `src/scripts/run_e092_group_gene_weights.py`.
**Configuração:** proxy 2 passos E8.5→E10.5, modelo seed 53, γ latente 1,5, gate all f0,5; pesos na mudança decodificada w = γ_alvo/1,5, aplicados depois do gate, por grupo da âncora. Top = 20% dos genes detectados em ≥1% das âncoras do grupo (~2.600 genes), ranqueados por |mudança média| ("mud") ou expressão média ("exp"). "lig" = genes top podem ligar a partir de zero na âncora (com β=0 é impossível: achado no código). Corte 0,3 em todas as saídas. Gerações seeds 42/43/44. Gabarito = metade A do placar (orig).
**Resultados (média de 3 seeds):**
| braço | total ± dp | DE | dir | MMD | vario | genes/cél | caminho sobem | caminho descem | dominante p90 |
|---|---|---|---|---|---|---|---|---|---|
| ctl γ1,5 | 58,96 ± 0,50 | 48,1 | 58,1 | 65,8 | 63,4 | 3.665 | 0,03 | 0,45 | 0,078 |
| ctl γ2 | 59,30 ± 0,27 | 47,2 | 57,5 | 66,1 | 66,5 | 3.500 | −0,03 | 0,64 | 0,131 |
| mud top1,5 resto0,75 / 1 | 58,40 / 58,50 | | | | | | | | |
| **mud top2 resto0,75** | **60,38 ± 0,12** | 48,6 | 58,5 | 67,6 | 66,7 | 3.550 | 0,00 | 0,61 | 0,121 |
| **mud top2 resto1** | **60,56 ± 0,68** | 48,6 | 58,6 | 67,9 | 67,0 | 3.528 | 0,00 | 0,63 | 0,125 |
| exp top1,5 resto0,75 / 1 | 58,21 / 58,31 | | | | | | | | |
| exp top2 resto0,75 / 1 | 59,92 / 59,86 | 47,8 | 58,3 | 67,5 | 65,8 | ~3.560 | −0,01 | 0,60 | 0,124 |
| mud top2 resto0,75 +lig | 59,73 ± 0,43 | 48,4 | 59,4 | 68,9 | 60,5 | 3.800 | **0,14** | 0,64 | 0,125 |
| mud top2 resto1 +lig | 59,65 ± 0,37 | 48,4 | 59,1 | 68,8 | 60,6 | 3.778 | **0,14** | 0,64 | 0,128 |
Referência dominante p90: E10.5 real 0,074; E9.5 0,022.
**Achados:**
1. γ2 só nos top genes por mudança, γ ≤1 no resto, supera γ2 em tudo (+1,1 a +1,3) e γ1,5 (+1,4 a +1,6), acima do ruído entre seeds. Ranquear por mudança > por expressão (+0,5).
2. Reduzir só o resto (top 1,5) piora levemente: o ganho vem do γ2 nos top.
3. Nenhum braço sem "lig" faz os genes que sobem andarem (caminho ≈ 0); o ganho vem dos genes que descem (0,45 → 0,63) e de MMD/variograma.
4. "lig" é o único que liga genes (caminho dos que sobem 0,03 → 0,14) e sobe direção e MMD, mas acende detecção (3.800 genes/cél) e derruba o variograma em ~6.
5. γ2 nos top infla o gene dominante (p90 0,12–0,13 vs 0,074 real), como no E076.
**Regra declarada:** vencer γ1,5 além do ruído **e** fazer os genes que sobem andarem. mud top2 cumpre só a primeira; +lig cumpre só a segunda (+0,8 no total, ~2 dp). Nenhum braço cumpre as duas.
**Artefatos:** `outputs/population_transformer/E092/` (`config.json`, `results.json`, `run.log`). **Decisão:** pendente do responsável.

## E093 — Top 10% vs 20%, ligar subconjunto dos top, γ1,75 e β>0 (2026-11-11, só inferência)
**Configuração:** `src/scripts/run_e093_top10_activation.py`; igual ao E092 (proxy 2 passos, seed 53, γ latente 1,5, gate all f0,5, corte 0,3, seeds 42/43/44). Top por |mudança média| no grupo; "lig X" = só os top X% podem ligar a partir de zero; β = ativação global existente. Controles reproduzem o E092 exatamente.
**Resultados (média de 3 seeds):**
| braço | total ± dp | dir | MMD | vario | genes/cél | caminho sobem | det. sobem | dominante p90 |
|---|---|---|---|---|---|---|---|---|
| ctl γ1,5 | 58,96 ± 0,50 | 58,1 | 65,8 | 63,4 | 3.665 | 0,03 | 0,356 | 0,078 |
| top20 γ2/1 | 60,56 ± 0,68 | 58,6 | 67,9 | 67,0 | 3.528 | 0,00 | 0,346 | 0,125 |
| top10 γ2/1 | 60,17 ± 0,18 | 58,5 | 67,4 | 66,0 | 3.593 | 0,00 | 0,349 | 0,123 |
| top10 γ1,75/1 | 59,68 ± 0,65 | 58,4 | 66,8 | 64,8 | 3.634 | 0,00 | 0,353 | 0,101 |
| top10 γ2/1 lig10 | 59,82 ± 1,24 | 59,0 | 68,7 | 61,2 | 3.758 | 0,13 | 0,441 | 0,128 |
| top20 γ2/1 lig10 | 59,94 ± 0,54 | 59,2 | 69,0 | 61,5 | 3.725 | 0,14 | 0,439 | 0,124 |
| **top20 γ2/1 lig5** | **60,66 ± 0,46** | 59,4 | 69,8 | 63,4 | 3.640 | **0,13** | 0,419 | 0,125 |
| top20 γ2/1 β0,5 | 60,36 ± 0,57 | 59,0 | 68,5 | 64,4 | 3.644 | 0,09 | 0,413 | 0,120 |
| top20 γ2/1 β1 | 59,92 ± 0,17 | 59,1 | 69,2 | 61,5 | 3.749 | 0,11 | 0,443 | 0,127 |
Referências: detecção média dos genes que sobem, E10.5 real 0,461 e E9.5 0,387. Dominante p90 real 0,074.
**Achados:**
1. Top 10% ≈ top 20% (dentro do ruído); 20% fica.
2. γ1,75 nos top segura o gene dominante (0,101) mas perde ~0,9 no total.
3. **top20 γ2/1 lig5 cumpre a regra do E092**: +1,7 sobre γ1,5 (acima do ruído) e os genes que sobem andam (0,03 → 0,13). É o melhor total, empatado com top20 sem ligar.
4. Ligar ajuda direção e MMD, mas custa variograma (ativação liga em células demais ou com valores pequenos); quanto mais genes ligam, maior o custo. β global é pior que ligar só os top.
5. O gene dominante continua inflado (~0,125) em todos os braços γ2.
**Artefatos:** `outputs/population_transformer/E093/`. **Decisão:** pendente; próximo passo proposto = ativação probabilística (E094).

## E094 — Classificador kNN retreinado com todas as células (2026-11-11)
**Configuração:** `src/scripts/run_e094_knn_full.py`; mesmo método do E086 (2.000 genes de maior variância do E086, padronização, PCA 50, kNN k=15 por distância, seed 42), só muda o nº de células de referência: 58.823 (E8.5 16.787, E9.5 17.057, E10.5 24.979; leitura só das 2.000 colunas).
**Validação** (teste comum = 20% de todas as células, estratificado por rótulo, 11.766 células): (a) treino 4.000/estágio (≈ E086): fino 0,838, classe 0,924 (coração 0,958, sangue 0,998, ao redor 0,905, ambíguos 0,857); (b) treino com todo o restante (47 mil): **fino 0,881, classe 0,944** (0,966 / 0,997 / 0,938 / 0,894). Mais células melhora sobretudo ao redor e ambíguos.
**Modelo final:** 100% das células; salvo em `outputs/population_transformer/E094/knn_full.joblib` (`{"classifier", "genes_oficiais", "n_treino", "seed"}`).
**Reclassificação das 5.000 E12.5 da mid15 (gen5000):** 6,9% mudam de classe, quase tudo entre ao redor e ambíguos (119 ao redor → ambíguos, 84 ambíguos → ao redor); composição praticamente igual (coração 50,8 → 50,9; sangue 4,2 → 3,9; ao redor 28,8 → 28,1; ambíguos 16,2 → 17,2).
**Nova candidata** (regra declarada: ≥3% de mudança → refazer sorteio): pesos e seed do E086b + corte 0,3 → `outputs/population_transformer/E094/e12_5_mid15_knnfull_cut03_1500.h5ad` (válida; SHA-256 `8b7fb9ff…7f3b`). Composição coração 64,8 / sangue 5,2 / ao redor 7,1 / ambíguos 22,9 (mid15: 66,0 / 5,5 / 6,5 / 22,1). Só 583 das 1.500 células coincidem com a mid15: a pequena mudança de classes reembaralha o sorteio.
**Limitação:** as duas candidatas são sorteios equivalentes das mesmas 5.000 células; a diferença entre elas é sobretudo ruído de sorteio (no E087, ~2,7 pontos no proxy), não qualidade do classificador.
**Decisão:** pendente do responsável (mid15 + corte ou nova candidata).


## E096 — Dinâmicas simples (sem Transformer) no proxy E10.5 de passo único (2026-11-11, só inferência)
**Hipótese:** se dinâmicas simples empatarem (≤ ~2 pontos) com o Transformer de grupos (64,94), é alerta sobre o Transformer. Critério declarado antes de rodar.
**Código:** `src/scripts/run_e096_simple_baselines.py` (escrito por subagente Sonnet, revisado pelo agente principal); teste `tests/test_e096_simple_baselines.py` (4 passam). Comando: `uv run --no-sync python -m src.scripts.run_e096_simple_baselines` (~4 min).
**Desenho:** mesmo encoder AE 512/48/256, K-means 32 e decoder de `build_original_pipeline` (E076; ajuste só em E8.5+E9.5, seed 42); troca só a dinâmica no latente: A copy-last (E9.5 real); B deslocamento médio E8.5→E9.5; C deslocamento por grupo (KMeans K=32, seed 42); D OT entrópico (Sinkhorn numpy, ε=0,05×custo médio, 300 it., 3.000 células/estágio) + média dos 10 vizinhos E8.5. Posição = z + γ·deslocamento, `decode_zero_weighted_change` β=0, γ ∈ {3, 1}. Âncoras: 1.500 de um pool E9.5 de 5.000 (seed de dados 1042), seeds de âncora 42/43/44. E10.5 só no score (`score_local`); referência reproduzida: 64,9413.
**Resultados** (escala LB, média ± dp em 3 seeds de âncora):

| braço | DE | direção | MMD | variograma | total |
|---|---|---|---|---|---|
| Transformer (ref., 1 seed) | 52,93 | 63,79 | 75,66 | 65,32 | 64,94 |
| A copy-last | 38,26 | 51,85 | 48,97 | 49,30 | 47,08 ± 0,38 |
| B γ3 | 45,59 | 54,20 | 52,19 | 49,56 | 50,52 ± 0,42 |
| B γ1 | 44,11 | 53,53 | 50,85 | 49,22 | 49,51 ± 0,43 |
| C γ3 | 45,91 | 53,97 | 57,44 | 52,44 | **52,69 ± 0,44** |
| C γ1 | 43,74 | 53,19 | 51,31 | 49,22 | 49,47 ± 0,50 |
| D γ3 | 46,19 | 54,41 | 49,96 | 44,76 | 49,09 ± 0,58 |
| D γ1 | 45,51 | 54,22 | 50,44 | 49,23 | 49,91 ± 0,56 |

**Conclusão:** nenhuma dinâmica simples chega perto: melhor (C γ3) 52,69, 12,3 pontos abaixo; o Transformer ganha 17,9 sobre copy-last, os simples 2–5,6. A maior diferença é MMD (75,7 vs ≤57) e variograma.
**Limitações:** os baselines não mudam proporções de grupo nem dispersão (o Transformer muda), então parte da diferença é estrutural; uma seed de encoder; ε/iterações do OT e γ não varridos; só passo único (o salto de 2 dias não foi testado).
**Decisão:** alerta não disparado; Transformer mantido.

## E097 — Diagnóstico da queda de ribossomais na candidata E12.5 (2026-11-11, só leitura)
**Pergunta:** a % de Rpl/Rps na candidata (6,9–7,0%) vs real (12,9 / 12,9 / 10,8% em E8.5/E9.5/E10.5) é tendência real seguida pelo modelo ou artefato de um passo? Critérios declarados antes: (a) tendência = proxy de passo único dentro de ±1 de 10,9 e queda por passo na produção ≈ real (~2/dia); (b) artefato = proxy < 9,9 ou queda concentrada num passo/filtro.
**Código:** `src/scripts/run_e097_ribo_diag.py` (Sonnet, revisado; conferência independente na candidata E094: ribo 7,02%, mt 8,15%); teste `tests/test_e097_ribo_diag.py` (3 passam). Comando `uv run --no-sync python -m src.scripts.run_e097_ribo_diag` (40 s). Genes: prefixo `^Rp[ls]` = 101 (reproduz o levantamento; versão estrita de 84 muda ≤0,2), mt- = 13. Real: 3.000 células/estágio, seed 0; classes do real = rótulos oficiais, do previsto = kNN do E094. Saídas `outputs/population_transformer/E097/`.
**Resultados (mediana % ribo / genes por célula):** real E8.5 12,9 / 3.842; E9.5 12,9 / 3.876; E10.5 10,8 / 2.898. Proxy 1 passo 11,2. Proxy 2 passos 13,2–14,5 (γ 1,5/1,5, 2/2, prod). Produção: E10.5 in-sample 11,8 → E11.5 9,6 → E12.5 7,2 → mid15 6,9 → corte 6,9 → E094 7,0. mt- fica 8,7–8,9 na produção (real E10.5 7,6).
**Decomposição (média):** real E9.5→E10.5 −2,32 (composição −0,70, dentro da classe −1,62); E10.5→E11.5 previsto −2,14 (−0,23 / −1,91); E11.5→E12.5 −2,27 (+0,04 / −2,31); filtro mid15 −0,46; corte e kNN ≈ 0.
**Por classe:** queda dentro de todas as classes (coração 12,5 → 9,4 → 7,2). Sangue previsto no E12.5 tem ribo 0,0 (células dominadas por globina; real E10.5 9,2), mas é 5% das células.
**Conclusão:** critério (a), formalmente: a queda é ~2,1–2,3 pontos por passo, distribuída nos dois passos e dentro das classes, igual à queda real E9.5→E10.5; filtro e corte quase não contribuem. **Ressalva do agente principal:** a queda real E9.5→E10.5 coincide com o salto técnico de detecção (3.876 → 2.898 genes/célula, E088) e é sobretudo dentro da classe; se for técnica (lote/profundidade do E10.5), o modelo a extrapola duas vezes e o E12.5 real pode ficar mais perto de 11–13% do que de 7%. Não há como medir localmente. O proxy de 2 passos, ao contrário, sobe ribo (13–14,5), sinal de que o passo intermediário não reproduz a queda.
**Decisão (responsável, 2026-11-11):** manter a candidata sem ajuste de ribossomais.

## E098 — γ por grupo × gene escolhido por acerto calibrado, não por tamanho da mudança (2026-11-12, só inferência)
**Hipótese (do responsável):** dar γ 2 aos genes que o modelo **acertou** e γ 1 ao resto ("reforçar o que sabemos que está certo, reduzir o incerto") melhora o total e sobretudo a *direction*, e o ranking por acerto supera o ranking por |mudança| do E092/E093.
**Código/estado:** `src/scripts/run_e098_acc_weights.py` (agente principal), branch `togs` sobre `c9f5f11`, não commitado. Reaproveita `make_hook` do E093 (braço mud) e o `group_hook` do decoder; nenhuma mudança no pipeline.
**Configuração:** bancada idêntica ao E093 (proxy 2 passos E8.5→E9.5 prev→E10.5 prev, modelo seed 53, γ 1,5, gate all f0,5, corte 0,3, sorteios 42/43/44, gabarito = metade A do placar, seed 42). **Calibração sem E10.5:** passo único E8.5 real → E9.5 previsto (5.000 células, sorteio 7, γ 1,5, gate, sem gancho) vs E9.5 real (subamostra do placar). Por grupo K-means k (clusterer fixo, rótulo da âncora): dp_k = média prevista − média da origem; dt_k = média das células E9.5 reais atribuídas a k − média da origem. C_k (acertou) = mesmo sinal e |dt_k| ≥ p80 entre genes detectados (≥1% na origem ou no alvo); W_k (errou) = sinal oposto, mesmo critério. Grupos com <30 células em origem/previsão/alvo usam o conjunto global (19 de 32 grupos com conjunto próprio). Pesos aplicados depois do gate, w = γ/1,5.
**Braços:** ctl_g15 (receita da candidata); mud_top20_t2_r1 (E093); **acc_grp_t2_r1 (principal)**: γ2 em C_k, γ1 resto; acc_glob_t2_r1: C global; acc_grp_t2_r1_w05: + γ0,5 em W_k; rand_grp_t2_r1: genes aleatórios em mesmo número que C_k (seed 0).
**Critérios declarados antes de rodar (braço principal):** (a) total > ctl + 1; (b) direction ≥ ctl + 1; (c) total ≥ mud_top20; (d) total > rand + 1.
**Calibração:** global 2.743 acertos / 275 erros (90,9% de sinal certo nos genes que mudam muito); por grupo mediana 2.258 / 748 (75,4%).
**Resultados (média de 3 sorteios; LB local):**
| braço | total ± dp | DE | direction | MMD | variograma | genes/cél |
|---|---|---|---|---|---|---|
| ctl_g15 | 58,96 ± 0,50 | 48,1 | 58,1 | 65,8 | 63,4 | ~3.660 |
| mud_top20_t2_r1 | **60,56 ± 0,68** | 48,6 | 58,6 | 67,9 | 67,0 | ~3.530 |
| acc_grp_t2_r1 | 59,55 ± 0,10 | 48,6 | 58,1 | 66,5 | 64,6 | ~3.640 |
| acc_glob_t2_r1 | 59,90 ± 0,17 | 48,1 | 58,6 | 67,3 | 65,1 | ~3.630 |
| acc_grp_t2_r1_w05 | 58,95 ± 0,99 | 48,1 | 57,7 | 65,6 | 64,1 | ~3.640 |
| rand_grp_t2_r1 | 55,48 ± 0,64 | 48,1 | 56,9 | 59,4 | 57,1 | ~3.750 |
**Sanidade:** ctl e mud reproduzem o E093 exatamente (58,96 / 60,56).
**Critérios (braço principal):** (a) +0,59 — falha; (b) direction +0,0 — falha; (c) 59,55 < 60,56 — falha; (d) +4,07 sobre rand — passa. **Conclusão: NEGATIVO.**
**Leitura:**
1. A *direction* não se move em nenhum braço (57,7–58,6; ±0,5 do controle). Reescalar a mudança por gene com fatores positivos quase não altera os postos que a métrica (correlação parcial de Spearman do logFC do pseudobulk) usa.
2. O ranking por acerto calibrado na transição anterior fica **abaixo** do ranking por tamanho previsto na transição corrente. Interpretação provável: os genes que mudaram certo em E8.5→E9.5 não são os que mais mudam em E9.5→E10.5; o tamanho previsto na transição corrente carrega mais informação que o acerto na anterior.
3. Encolher os genes errados (w05) piora (−0,6 vs acc_grp; direction −0,4): o "incerto" também carrega sinal útil.
4. O ganho que existe vem de MMD/variograma, como no E092/E093, e não de DE/direction. A previsão do responsável de que DE/variograma cairiam não se confirma (variograma sobe com mais γ, DE estável).
5. O controle aleatório cai ~3,5 abaixo do ctl porque γ1 recai sobre a maioria dos genes que mudam (≈ γ1 global, cf. E087 g1 50–52): confirma que **onde** se aplica o γ importa, não só a média.
**Limitações:** uma seed de modelo; calibração in-sample (o modelo seed 53 foi treinado em E8.5→E9.5), mesma situação que na produção (E075 treinado em E9.5→E10.5); limiar p80 e γ 2/1 fixados a priori; 13 de 32 grupos com conjunto global.
**Artefatos (git-ignored):** `outputs/population_transformer/E098/` (`config.json`, `results.json`, `sets.npz` com C/W/R, `run.log`).
**Comando:** `uv run --no-sync python -m src.scripts.run_e098_acc_weights`
**Decisão:** nenhum arquivo E12.5 gerado; candidata da 2ª submissão inalterada. Reforça a decisão de parar de afinar no proxy E10.5.

## E099 — Freio menor (fator 0,2) e peso maior para sangue no sorteio da dissecção (2026-11-12)
**Hipótese (do responsável):** o E12.5 tem ~15–20% de sangue (E10.5 real 15,1%); a candidata E094 tem 5,3% de sangue (kNN) e ~12% de células de outros tipos "sujas" de hemoglobina. Fator 0,2 tira a sujeira; peso maior para sangue no sorteio repõe sangue verdadeiro.
**Código/estado:** `src/scripts/run_e099_blood_weight.py` (agente principal); `run_e075_rollout_e125.py` com mudança retrocompatível (limite máximo de células do save do E12.5 = max(5118, n_cells), pois o pool de 10k é intermediário; n ≤ 5118 = igual). Branch `togs` sobre `c9f5f11`, não commitado.
**Configuração:** modelo seed 53 (checkpoint E077), γ 1,5/1,5, gate all fator 0,5 ou 0,2, seed 42, pools de 10.000 células E12.5 (`--n-cells 10000 --e115-cells 10000 --final-source-pool-cells 10000`); kNN do E094; sorteio 1.500 (seed 42, tecido ao redor 0,15, peso do sangue por bisseção até o alvo 5%/15%/20%); corte 0,3; validação 638–5118. Proxy: E8.5 real → E9.5 → E10.5 (10k + 10k), sem filtro de dissecção, sangue natural vs 15%, sorteios 42/43/44, metade A do placar.
**Literatura (agente Sonnet):** nenhum número publicado de fração de sangue em coração E10.5–E13.5; eritrócitos primitivos nucleados até ~E12.5–E14.5 (só snippets). Feng 2022 (GSE193346) exigiria download → não usado (DATA_POLICY).
**Proxy (média de 3 sorteios):**
| braço | total ± dp | DE | direction | MMD | variograma |
|---|---|---|---|---|---|
| f0.5 sangue natural (2,6%) | 52,64 ± 0,42 | 45,5 | 53,6 | 55,9 | 55,4 |
| f0.5 sangue 15% | **59,61 ± 0,09** | 51,3 | 57,5 | 66,1 | 62,9 |
| f0.2 sangue natural | 52,67 ± 0,38 | 45,6 | 53,6 | 55,9 | 55,4 |
| f0.2 sangue 15% | 59,60 ± 0,12 | 51,4 | 57,5 | 66,0 | 62,8 |
Gabarito: sangue 15,1%, hemoglobina ≥5% 15,4%. No proxy fator 0,2 ≈ 0,5 (não há células sujas); sangue certo vale +7.
**Produção (E12.5, 1.500 células):**
| braço | peso sangue | sangue % | hemo ≥5% | sujas | dominante p90 |
|---|---|---|---|---|---|
| f0.5 natural | 1 | 9,0 | 17,3 | 8,5 | 0,145 |
| f0.5 15% | 1,97 | 14,9 | 23,1 | 8,3 | 0,646 |
| f0.5 20% | 3,0 | 20,0 | 27,5 | 7,7 | 0,671 |
| f0.2 natural | 1 | 7,9 | 8,3 | 0,6 | 0,113 |
| f0.2 15% | 2,18 | 15,1 | 15,3 | 0,5 | 0,628 |
| f0.2 20% | 3,08 | 20,0 | 20,1 | 0,3 | 0,659 |
Fator 0,2 elimina as células sujas (8,5 → 0,6%) sem perder sangue verdadeiro (pool 688 vs 664 células de sangue). Os 6 arquivos passam na validação.
**Achado crítico — sangue previsto degenerado:** hemoglobina mediana nas células de sangue: E10.5 real 0,17; E10.5 in-sample 0,56; E11.5 previsto 0,95; pool E12.5 0,996. Genes por célula de sangue (mediana): real 1.586; 1ª submissão 1.579; E11.5 1.485; pool E12.5 antes do corte 837; **depois do corte 0,3 ~20–26** (candidata E094: 26 genes, 85% do sangue com <200 genes). Causa: a inflação da hemoglobina passo a passo (γ sem freio dentro das próprias células de sangue) espreme os demais genes na normalização cp10k abaixo de 0,3, e o corte os zera. No proxy (1 passo de inflação a menos) o sangue continua realista (dominante p90 ~0,075), por isso o +7 **não se transfere** para a produção: subir o peso multiplicaria células degeneradas (dominante p90 0,63–0,67 vs real 0,074).
**Conclusão:** f0.2 é positivo (tira a sujeira, custo nulo no proxy). Peso maior de sangue: **inconclusivo/bloqueado** até corrigir o perfil do sangue. A candidata E094 também tem o sangue degenerado (5% das células).
**Artefatos (git-ignored):** `outputs/population_transformer/E099/` (`gen10k_f*/`, `arms/*/`, `prod_results.json`, `proxy_results.json`, `config.json`, `logs/`).
**Comandos:** geração `run_e075_rollout_e125 ... --lineage-gate-factor {0.5,0.2} --n-cells 10000 --e115-cells 10000 --final-source-pool-cells 10000`; `uv run --no-sync python -m src.scripts.run_e099_blood_weight --phase {prod,proxy}`.
**Decisão:** nenhum arquivo submetido; próximo passo proposto (aguardando OK): conter a hemoglobina dentro das células de sangue e/ou não cortar o sangue, e só então reavaliar o peso.

## E100 — γ=1 nos grupos de sangue (E078 B) + freio fator 0,2, para conter a hemoglobina no sangue (2026-11-12, só inferência)
**Hipótese:** a inflação de hemoglobina dentro das células de sangue (E099: 99,6%, ~20 genes após o corte) vem da amplificação γ 1,5; com γ=1 nos grupos eritroides o sangue fica plausível e o corte 0,3 pode ser mantido (decisão do responsável: manter o corte e analisar com γ=1).
**Critério declarado antes:** células de sangue depois do corte com genes/célula mediana > 1.000 e hemoglobina mediana ≤ 60%.
**Código/estado:** geração com flags existentes (`--erythroid-gamma per_step --erythroid-step-gamma 1`); análise `src/scripts/run_e100_blood_gamma1.py` (reusa `solve_blood_weight`/`stats` do E099). Branch `togs` sobre `c9f5f11`, não commitado.
**Configuração:** modelo seed 53, γ 1,5/1,5 (1 nos grupos com mediana de globina ≥5% na origem de cada passo), gate all fator 0,2, seed 42, pool 10k; sorteio igual ao E099 (kNN E094, ao redor 0,15, sangue natural/15%/20%, seed 42, corte 0,3). Referência: E10.5 real, 3.000 células (seed 0), rótulos oficiais.
**Perfil das células de sangue (mediana):**
| população | n sangue | hemoglobina | genes/célula | <200 genes |
|---|---|---|---|---|
| E10.5 real | 440 | 0,17 | 1.618 | 0% |
| E099 f0.2 E11.5 | 637 | 0,95 | 1.416 | 0% |
| E100 f0.2+γ1 E11.5 | 1.055 | 0,92 | 1.520 | 0% |
| E099 f0.2 pool E12.5 antes / depois do corte | 664 | 0,997 | 791 / 19 | 0 / 91% |
| E100 f0.2+γ1 pool E12.5 antes / depois do corte | 1.085 | 0,995 | 1.458 / 27 | 0 / 69% |
**Braços E100 (1.500 células, validados):** natural (peso 1): coração 67,1, sangue 12,7, ao redor 4,7, ambíguos 15,5, sujas 0,7, dominante p90 0,64, SHA 45fc322d…; 15% (peso 1,12): sangue 14,9, SHA 68a8200b…; 20% (peso 1,70): sangue 20,3, SHA 0b0d20b5…. Sangue nos três: hemoglobina 0,996–0,998, 25–31 genes, 67–74% com <200 genes.
**Conclusão: NEGATIVO** para o critério. γ=1 não contém a hemoglobina: já no passo 1 (sem amplificação) ela vai de 0,17 a 0,92; a inflação vem da mudança decodificada do próprio modelo (confirma o E078). γ=1 preserva mais genes antes do corte (1.458 vs 791), mas o corte continua apagando-os. Efeito colateral: γ=1 aumenta o sangue no pool (6,6 → 10,8%) e o braço natural chega a 12,7% sem reponderar (como no E078, B aumenta eritroides).
**Artefatos (git-ignored):** `outputs/population_transformer/E100/` (`gen10k_f0.2_ery1/`, `arms/*/`, `results.json`, `logs/`).
**Comandos:** `run_e075_rollout_e125 --output-dir outputs/population_transformer/E100/gen10k_f0.2_ery1 ... --lineage-gate all --lineage-gate-factor 0.2 --erythroid-gamma per_step --erythroid-step-gamma 1.0 --n-cells 10000 --e115-cells 10000 --final-source-pool-cells 10000`; `uv run --no-sync python -m src.scripts.run_e100_blood_gamma1`.
**Decisão:** nenhum arquivo submetido; próxima correção depende do responsável.

## E101 — Freio da hemoglobina também dentro das células de sangue (2026-11-12, só inferência)
**Hipótese:** como a inflação vem da mudança decodificada das globinas nas próprias células de sangue (E100), multiplicar essa mudança por um fator < 1 **dentro** do sangue (fora do sangue segue 0,2) traz o perfil do sangue para perto do real. Responsável sugeriu 0,75 ou 0,5 (acha 0,2 forte demais); 0,2 entrou como referência de dose.
**Critério declarado antes:** sangue depois do corte 0,3 com genes/célula mediana > 1.000 e hemoglobina mediana ≤ 60%; ensaio não pior que E099 f0.2 sangue 15% (59,60) − 0,5.
**Código/estado:** `make_gate(..., blood_inside_factor=1.0)` em `e084_lineage_gate.py` e flag `--blood-inside-factor` (padrão 1 = inalterado) em `run_e075_rollout_e125.py`; teste novo em `tests/test_e084_lineage_gate.py` (5 passam); análise e ensaio em `src/scripts/run_e101_blood_inside.py`. Branch `togs` sobre `c9f5f11`, não commitado.
**Configuração:** receita E099 f0.2 (modelo seed 53, γ 1,5/1,5, gate all 0,2, seed 42, pool 10k) + fator dentro 0,75/0,5/0,2; sorteio igual ao E099 (kNN E094, ao redor 0,15, sangue natural/15%/20%, seed 42, corte 0,3). Ensaio = proxy do E099 (f0.2, sangue 15%, sorteios 42/43/44).
**Perfil do sangue (mediana; real E10.5: hemoglobina 0,17, 1.618 genes):**
| fator dentro | E11.5 hemo | pool E12.5 hemo | genes antes do corte | genes depois do corte | <200 genes | ensaio total ± dp |
|---|---|---|---|---|---|---|
| 1 (E099) | 0,95 | 0,997 | 791 | 19 | 91% | 59,60 ± 0,12 |
| 0,75 | 0,85 | 0,985 | 860 | 40 | 87% | 59,59 ± 0,12 |
| 0,5 | 0,61 | 0,863 | 1.280 | 95 | 67% | 59,55 ± 0,14 |
| 0,2 | 0,27 | 0,171 | 1.064 | 394 | 17% | 59,51 ± 0,12 |
**Braços de produção (1.500 células, validados; sangue % / hemo mediana do sangue / genes / dominante p90 / SHA):** 0,75: nat 7,7 / 0,99 / 37 / 0,11 b75ce4d3; 15% 15,0 / 0,99 / 40 / 0,70 0f235289; 20% 20,1 / 0,99 / 41 / 0,74 a41681fc. 0,5: nat 7,9 / 0,85 / 118 / 0,11 c627075c; 15% 15,0 / 0,87 / 91 / 0,56 cb9a32d3; 20% 20,0 / 0,86 / 114 / 0,64 9b427ce0. 0,2: nat 7,3 / 0,17 / 498 / 0,10 23388ea0; 15% 15,1 / 0,17 / 388 / 0,23 eea2aa22; 20% 20,0 / 0,18 / 393 / 0,30 c7734f54. Composição dos demais tipos quase igual entre fatores (coração 62–72%, ao redor 4–5%).
**Leitura:**
1. Dose-resposta muito não linear: 0,75 quase não muda, 0,5 ainda deixa 86% de hemoglobina, 0,2 reproduz exatamente o nível do E10.5 (0,17).
2. Nenhum fator passa o critério de genes: mesmo com hemoglobina realista (0,2), o corte deixa ~400–500 genes nas células de sangue (real 1.618). Parte do problema de genes é independente da hemoglobina (valores pequenos decodificados nas âncoras de sangue).
3. Ensaio: custo desprezível (−0,09 no pior caso); o proxy não discrimina, porque nele o sangue previsto tem **pouca** hemoglobina (hemo ≥20% em 0,1–1,3% das células vs 5,8% no gabarito) — o oposto da produção. O proxy não serve para calibrar este fator.
**Conclusão:** critério não atingido por nenhum fator; 0,2 passa no critério de hemoglobina e é o único com sangue não degenerado na maioria das células (17% com <200 genes vs 67–91%). 0,5 e 0,75 mantêm o sangue degenerado.
**Artefatos (git-ignored):** `outputs/population_transformer/E101/` (`gen10k_f0.2_in*/`, `arms/*/`, `proxy_in*/`, `results.json`, `logs/`).
**Comandos:** `run_e075_rollout_e125 ... --lineage-gate all --lineage-gate-factor 0.2 --blood-inside-factor {0.75,0.5,0.2} --n-cells 10000 --e115-cells 10000 --final-source-pool-cells 10000`; `uv run --no-sync python -m src.scripts.run_e101_blood_inside`; `... run_e101_blood_inside --proxy {0.75,0.5,0.2}`.
**Decisão:** pendente do responsável (nenhum arquivo submetido).

### E101b — fator 0,3 dentro do sangue e corte 0,1 só nas células de sangue (2026-11-12)
**Pedido do responsável:** fator 0,3 dentro do sangue (alvo de hemoglobina 40–60%, refletindo maturação) e corte 0,1 (em vez de 0,3) só nas células classificadas como sangue pelo kNN, para não perder genes fracos.
**Código:** `run_e099_blood_weight.apply_cut` + `BLOOD_CUT` (padrão None = E099 inalterado); `run_e101_blood_inside.py --arms B [BLOOD_CUT]` e `--proxy B [BLOOD_CUT]`. Geração `--blood-inside-factor 0.3` (demais flags iguais).
**Perfil do sangue (mediana):**
| fator dentro / corte sangue | E11.5 hemo | pool hemo | genes antes | genes depois | <200 genes |
|---|---|---|---|---|---|
| 0,3 / 0,3 | 0,37 | 0,41 (p10–p90 0,24–0,56) | 1.170 | 266 | 32% |
| 0,3 / 0,1 | 0,37 | 0,41 | 1.170 | 761 (p10 398) | 0% |
| 0,2 / 0,1 | 0,27 | 0,17 | 1.064 | 833 | 0% |
| real E10.5 | — | 0,17 (0,10–0,25) | 1.618 | 1.618 (p10 824) | 0% |
**Braços 0,3 / corte sangue 0,1 (1.500 células, validados):** natural (sangue 8,1%, coração 73,0, ao redor 5,6, hemo 0,39, 830 genes, dominante p90 0,11, SHA 0e6a9ca1…); 15% (peso 2,49; coração 67,3, ao redor 4,1, hemo 0,41, 813 genes, p90 0,27, SHA da2e1e41…); 20% (peso 3,53; 0,40, 754 genes, p90 0,30, SHA 71b1f202…). Também gerados 0,3 / corte 0,3 (`*_bc0.3`) e 0,2 / corte 0,1.
**Ensaio (f0.2, sangue 15%, 3 sorteios):** 0,3 / corte sangue 0,1 = 59,39 ± 0,12 (DE 51,3, direction 57,5, MMD 65,9, variograma 62,2) vs E099 59,60: −0,21, dentro da tolerância de −0,5.
**Leitura:** hemoglobina 41% fica no alvo 40–60% e o corte 0,1 elimina as células de sangue degeneradas (0% com <200 genes). Genes por célula de sangue ~760–830: abaixo do critério de 1.000 e da mediana real (1.618), mas no p10 real (824). Ressalva: valores entre 0,1 e 0,3 correspondem a menos de uma molécula na escala de uma célula real (motivo do corte, E089/E090); o corte menor aceita esse resíduo só nas células de sangue (~15% das células).
**Conclusão:** melhor perfil de sangue até agora; critério de genes atingido parcialmente. Decisão pendente do responsável.

## E102 — EDA: grupos biológicos, conjuntos de marcadores e grupos K-means nas previsões E12.5 (2026-11-12, só leitura)
**Perguntas (do responsável):** (1) a composição por grupo biológico das previsões segue a tendência E8.5→E10.5? (2) onde os conjuntos de genes-marcadores crescem em lugares biologicamente estranhos? (3) grupos K-means mistos com muito sangue propagam a hemoglobina para células de outros tipos ("células sujas de sangue")?
**Hipóteses declaradas antes:** (3) se a hipótese vale, a mudança decodificada das globinas nas âncoras não sanguíneas cresce com a fração de sangue do grupo K-means (correlação positiva; maior em grupos com ≥20% de sangue).
**Código/estado (agente, branch `togs` sobre `c9f5f11`, não commitado):** `src/scripts/analyze_e102_eda.py`; mapas editáveis `src/scripts/e102_celltype_groups.csv` (36 rótulos → 11 grupos; coluna `ao_redor` = classe *surrounding* do E086, conferido em teste) e `src/scripts/e102_gene_sets.csv` (15 conjuntos com grupos donos; `^` = regex); `tests/test_e102_eda.py` (5 passam). Nenhum modelo/script existente alterado.
**Configuração:** reais 4.000 células/estágio (seed 0, rótulos oficiais); previstos até 5.000 células (seed 0) classificados pelo kNN do E094 (rótulo fino → grupo). Populações: E8.5, E9.5, E10.5 reais; E11.5 previsto (E101 `gen10k_f0.2_in0.3`); pool E12.5 do E101 antes do sorteio; 1ª submissão (E080, 68,93); candidata E101b (`f0.2_in0.3_sangue15_bc0.1`); E094. Medida por célula: cp10k do conjunto = Σ expm1(X) nos genes; heatmaps = média de log1p(cp10k do conjunto) e fração com algum gene > 0; células < 20 por (grupo, população) mascaradas. Vazamento: massa fora dos donos; razão média fora/dentro; fração do aumento positivo E10.5 real → previsto (Σ w_g·max(Δ_g,0)) fora dos donos. Parte 3: pipeline do E075 reconstruído (como no E083; checkpoint `E077/e075_small_checkpoint_used.pt`, seed 42) com a receita do E101 (γ 1,5/1,5, gate all 0,2, fator dentro do sangue 0,3); passo 1 sobre o pool E10.5 real de 16.667 células (rótulos oficiais), passo 2 sobre o E11.5 previsto (rótulos kNN). **Saídas refeitas bit a bit iguais aos arquivos do E101 nos dois passos.** Mudança decodificada por célula (sem gate e com gate), parte comum do grupo (decoder(centro previsto) − decoder(centro de origem)) e saída − âncora.
**Comando:** `uv run --no-sync python -m src.scripts.analyze_e102_eda` (≈2 min; pico 13,8 GB RAM; `--parts 1 2` dispensa o pipeline).

**Parte 1 — composição (% de células; todas / sem tecido ao redor):**
| grupo | E8.5 | E9.5 | E10.5 | E11.5 prev | pool E12.5 E101 | 1ª sub | cand E101b | E094 |
|---|---|---|---|---|---|---|---|---|
| cardiomiócitos | 22,7 / 36,9 | 30,0 / 42,9 | 13,7 / 17,3 | 19,7 / 25,5 | 19,3 / 25,5 | 21,9 / 30,4 | 21,5 / 22,5 | 28,4 / 30,7 |
| progenitores (SHF/JCF) | 24,4 / 39,7 | 13,7 / 19,6 | 5,8 / 7,3 | 6,0 / 7,8 | 5,6 / 7,4 | 8,8 / 12,2 | 6,0 / 6,3 | 11,1 / 12,0 |
| endocárdio/valvar | 0 / 0 | 9,0 / 12,9 | 23,0 / 29,1 | 26,7 / 34,6 | 27,8 / 36,8 | 18,2 / 25,2 | 34,0 / 35,6 | 28,9 / 31,2 |
| epicárdio/pericárdio | 4,4 / 7,2 | 10,7 / 15,2 | 15,1 / 19,1 | 11,4 / 14,9 | 10,7 / 14,1 | 7,7 / 10,7 | 12,5 / 13,1 | 8,3 / 9,0 |
| sangue | 1,6 / 2,6 | 1,4 / 1,9 | 14,8 / 18,8 | 6,4 / 8,3 | 6,6 / 8,8 | 3,6 / 5,0 | 15,0 / 15,7 | 5,3 / 5,7 |
| tecido ao redor (total) | 38,6 | 30,1 | 20,9 | 23,0 | 24,4 | 27,7 | 4,4 | 7,5 |
Demais grupos em `composicao_*.csv`. Leitura: tendências reais E8.5→E10.5 (sobe endocárdio/valvar e epicárdio; caem progenitores e endoderme) são seguidas no endocárdio e nos progenitores, mas o modelo **inverte** o epicárdio (15,1 → 10,7–11,4%), o sangue verdadeiro (14,8 → 6,4–6,6%) e o tecido ao redor (20,9 → 23–24%; ectoderme 5,9 → 8,7–9,1%, endoderme 1,2 → 1,7–3,9%), oposto ao protocolo do E12.5 (já visto no E086). Os cardiomiócitos sobem (13,7 → 19–20%), coerente com o coração. O filtro de dissecção (E094/E101b) remove o ao redor, mas não corrige epicárdio nem a queda do sangue (a E101b repõe sangue por peso).

**Parte 2 — conjuntos (média de cp10k do conjunto por grupo; `conjuntos_*.csv`, `fig_conjuntos_*.png`):**
- **Globinas fora do sangue são reais no E10.5:** em todos os grupos não sanguíneos o cp10k de globinas sobe de 1–4 (E8.5/E9.5) para 25–70 (E10.5), ~15–30× (provável RNA ambiente de 15% de sangue). As previsões extrapolam isso: pool E101 1,3–2,7× sobre o E10.5; candidata E101b 2–3× (cardiomiócitos 31 → 64; progenitores 37 → 116; crista neural 59 → 131); **1ª submissão 8–21×** (progenitores 37 → 801, ectoderme 70 → 1.398, mesoderme 51 → 948, cardiomiócitos 31 → 409); E094 5–16×. Globina ≥5% fora do rótulo sangue: real E10.5 0,25%; E101b 0,9%; E094 12,1%; 1ª sub 32,0%. Fração do aumento de globina fora do sangue: 1ª sub 0,68; E094 0,34; pool E101 0,22; E101b 0,08.
- **Sangue previsto com perfil estranho:** globina dentro do sangue 1.754 cp10k (17,5%) no real → ~3.990 (40%) no E101/E101b e ~8.700–9.400 (87–94%) na 1ª sub/E094; ribossomais no sangue 921 → 129–175 (E094 65) e mitocondriais 1.038 → 120–357; **ciclo celular no sangue 27 → 69 (E11.5) → 85–93 (pool/E101b)**, 3× o real, enquanto cai em quase todos os outros grupos.
- **Sarcômero nos cardiomiócitos:** estável nos reais (279 / 239 / 230) e 2,5× nas previsões E101/E101b/E094 (573–590); a 1ª sub fica em 281. Sem vazamento para outros grupos (massa fora ≤3%).
- **Colágenos/mesênquima** sobem 3× em progenitores (13 → 41–46), endocárdio/valvar (13 → 37–44) e epicárdio (11 → 36–54), extrapolando a tendência real E9.5→E10.5 (×2–3); dentro de grupos donos, mas magnitude grande para 2 dias.
- **Epicárdio (Wt1/Tbx18/Tcf21/Upk3b)** dentro do epicárdio 18,9 → 73–75 (4×), real 7,9 → 18,9. **Mitocondriais** sobem em crista neural (876 → 1.712), endotélio (839 → 1.456) e macrófagos; ribossomais caem em todos (como no E097).
- Marcadores de outros tecidos em lugares estranhos são pequenos: neural e foregut sobem em crista neural (Sox2/Shh/Tubb3; foregut 0,29 → 0,6–1,0 cp10k) e o conjunto SHF cai nos progenitores (1,28 → 0,7–0,8). Queratinas caem em endoderme/ectoderme (14 → 6).

**Parte 3 — grupos K-means (passo 1, E10.5 real; `kmeans_*.csv`, `fig_kmeans_*.png`):** pureza média ponderada 0,82; grupos mistos são sobretudo coração/progenitores/mesoderme faríngeo (k11: 2.927 células, 58% mesoderme não cardíaco, 21% progenitores) e endocárdio/endotélio. **O sangue fica quase todo em 2 grupos:** k24 (1.783 células, 99% sangue) e k3 (851, 85% sangue + 14% macrófagos); só 1,3% das células de sangue estão em grupos com pureza <0,8. Nenhum outro grupo tem ≥5% de sangue.
**Teste da hipótese:** mudança decodificada média das globinas (log, por gene, sem gate) nas âncoras não sanguíneas = +1,09 em grupos com <5% de sangue (9.327 células) vs +0,98 em grupos com ≥20% (43 células); correlação ponderada fração de sangue × mudança = 0,00 (passo 1) e 0,05 (passo 2). Massa do aumento de globina não sanguínea vinda de grupos com ≥20% de sangue: 0,5% (passo 1) / 1,2% (passo 2). A parte comum do grupo (centro) explica r² = 0,93 / 0,89 da mudança por célula, e é positiva em **todos** os grupos (+0,6 a +2,2 log; puros de cardiomiócitos +0,7 a +1,5; k24 sangue +5,2). Com o gate (fator 0,2) cai para +0,22 decodificado e +0,34 realizado (saída − âncora, log1p do cp10k) por passo; células sujas (globina ≥5%) em não sangue: 0,5% (passo 1) e 1,1% (passo 2) nos grupos sem sangue, 6,5% nos 43–89 não sanguíneos de k3.
**Conclusão:**
1. **Hipótese das células sujas por mistura de grupos: REFUTADA.** Os grupos K-means separam bem o sangue; a globina sobe por um deslocamento dos centros que o Transformer prevê para todos os grupos, coerente com o padrão real E9.5→E10.5 (globina ambiente ~20× em todos os tipos). É a "direção tempo" do E083, aplicada grupo a grupo, não contaminação dentro de grupos. A exceção pequena é k3 (sangue + macrófagos).
2. Incoerências biológicas que persistem na candidata E101b: (a) ciclo celular 3× no sangue; (b) sarcômero 2,5× nos cardiomiócitos, estável nos reais; (c) colágenos 3× e marcadores do epicárdio 4× em 2 dias; (d) globina ambiente 2–3× sobre o E10.5 em todos os tipos; (e) epicárdio e sangue verdadeiro encolhem na composição, oposto à tendência real. A 1ª submissão (68,93) tem globina ambiente 8–21× e 32% de células não sanguíneas com globina ≥5%.
3. Possíveis correções (não decididas; para o responsável): conter a mudança comum dos centros por gene (não só marcadores) com base na tendência real; limitar o crescimento de conjuntos sem tendência real (sarcômero, ciclo no sangue); tratar a globina ambiente como componente técnico separado (ambiente do E12.5 desconhecido, coração dissecado).
**Limitações:** rótulos dos previstos vêm do kNN treinado em E8.5–E10.5 (mudança de distribuição; células com perfil degenerado podem ser mal classificadas); a parte 3 no passo 2 usa esses rótulos; donos dos conjuntos e limiares escolhidos a priori (Sox17 é endotelial e Sox2 neural, por isso o conjunto foregut tem massa fora alta já nos reais); subamostras (4.000/5.000) com uma seed; mudanças medidas em média de log por gene; nada disso mede o E12.5 real.
**Artefatos (git-ignored):** `outputs/population_transformer/E102/` (`config.json`, `results.json`, `composicao_*.csv`, `conjuntos_*.csv`, `vazamento.csv`, `lugares_estranhos.csv`, `especificidade_reais_cp10k.csv`, `kmeans_*.csv(.gz)`, `celulas.csv.gz`, 7 figuras `fig_*.png`, `logs/`).
**Decisão:** nenhuma; achados para o responsável.

## E103 — Diagnóstico dos pontos suspeitos da candidata E101b (2026-11-12, só leitura)
**Pergunta:** de onde vêm as incoerências vistas no E102 (sarcômero 2,5×, ciclo celular 3× no sangue, colágeno/epicárdio 3–4×, epicárdio encolhendo) e quais são atacáveis.
**Código:** `src/scripts/analyze_e103_suspects.py` (Sonnet; revisado e números-chave conferidos pelo agente principal), painel `src/scripts/e103_gene_panel.csv` (63 gene × grupo), testes `tests/test_e103_suspects.py` (7 passam). Comando `uv run --no-sync python -m src.scripts.analyze_e103_suspects` (3,5 min na 1ª vez, pico 2,7 GB; depois 10 s com cache em `summaries/`). Reais 4.000 células/estágio, previstos ≤5.000 (seed 0); rótulos dos previstos = kNN do E094. Saídas `outputs/population_transformer/E103/` (CSVs p1–p6, 9 PNGs, `results.json`).
**Fatos de implementação encontrados:**
- `obs["group_id"]` = grupo K-means da âncora de origem. Os arquivos "in-sample E10.5" são a previsão E9.5→E10.5 com γ=3 (não reconstrução), então não medem viés do decodificador na receita atual.
- Nos pools E099/E101 o passo 2 usa n_saída = n_pool = 10.000: sorteio sem reposição pega todas as âncoras, e a composição-alvo do modelo é ignorada no passo 2. A composição-alvo é pouco confiável de qualquer forma: põe 21–24% da massa em k16 (2 células de origem) e encolhe quase todos os grupos grandes (k5 epicárdio 0,119→0,014; k11 0,176→0,012).
- A candidata tem soma expm1/célula 9.947 (mín. 9.412) por causa do corte sem renormalização; todos os outros arquivos 10.000.
**Resultados principais:**
- Real d1×d2 quase não se correlacionam (cardiomiócitos 0,37; demais ≈0), mas o modelo repete a direção nos dois passos (p1×p2 0,40–0,94).
- Sarcômero × cardiomiócitos: 279/239/230 (reais) → E11.5 335 → pool 573 → candidata 590; 1ª submissão 281. O aumento é de amplitude, uniforme em todos os genes (Ttn, Actc1, Tnnt2, Myl7, Myl4 2–3×), sem mudança da fração de células que expressam. Conferência do agente principal: o grupo k0 (cardiomiócitos de sarcômero alto) sobe 1,5× no passo 2 tanto no E101 quanto no E084/E080, e as células E11.5 deslocam-se para o estado k0 (k0 2,7% no real → 7,8% no E11.5 reagrupado → 11,1% no E12.5 E101 vs 6,8% na 1ª submissão). Passo 2 E101 +0,77 log2 vs −0,01 na 1ª submissão (γ_center 1); no E12.5 E084/E085 (γ1,5, saída 1.500 de 5.000) 335–360.
- Sangue: globinas embrionárias sobem (Hbb-y 870→2.667) e adultas descem (Hbb-bs 4,4→1,0; Hbb-bt 28→17), ao contrário da tendência real (Hbb-bt 0,7→28 em E9.5→E10.5); Mki67 15,9→67, Top2a 10→18; ribossomais 921→175; gene dominante 30% da célula (real 8%); distância ao vizinho real mais próximo 2,5× a das células reais retidas. O ciclo celular do sangue depende do freio dentro do sangue (E11.5: fator 1,0 → 8; 0,5 → 37,5; 0,3 → 69 cp10k): com a globina contida, a renormalização a 10k infla o resto.
- Epicárdio: encolhe sobretudo por composição (−0,018 na candidata; −0,047 na 1ª submissão); identidade quase intacta (97–99% das células de k5 seguem rotuladas epicárdio). Marcadores Wt1/Tbx18/Upk3b/Sema3d sobem 3–5× em 2 passos (reais: subida já em curso).
- Forma: genes/célula e CV² dos grupos cardíacos ≈ real; candidata 1,50× mais distante do real que as células reais retidas (1ª submissão 1,23×; pool 1,42×).
**Conclusão:** os exageros da candidata vêm principalmente da amplitude por passo (γ_center 1,5 composto em 2 passos, com o passo 2 repetindo a direção do passo 1) e, no sangue, do freio de globina combinado à renormalização. Não são de mistura nos grupos nem do corte.
**Decisão:** nenhuma mudança na candidata sem aval do responsável. Propostas (não rodadas): (a) receita E101b com γ_center 1 no passo 2 (ou nos dois); (b) perfil de sangue mais conservador (ex.: células de sangue copiadas do E10.5 real ou do E11.5 previsto, ou freio do ciclo celular no sangue).

## E104 — γ 1 no 2º passo e sangue conservador sobre a receita E101b (2026-11-12, só inferência)
**Hipótese (E103):** a amplitude exagerada (sarcômero 590 vs 230 real) vem de γ_center 1,5 composto nos 2 passos; o sangue previsto (Mki67 4×, globinas adultas caindo) é corrigível trocando as células de sangue por um perfil conservador. Aprovado pelo responsável.
**Critérios declarados antes:** sarcômero × cardiomiócitos 230–350 cp10k; Hbb-bs e Hbb-bt no sangue ≥ E10.5 real; Mki67 no sangue ≤ 2× E10.5 real; ensaio local só como custo (ref. 59,39).
**Código:** `src/scripts/run_e104_gamma2_blood.py` (Sonnet; revisado; subcomando `arm-e101b` acrescentado pelo agente principal), teste `tests/test_e104_gamma2_blood.py` (4 passam). Alteração mínima em `run_e099_blood_weight.py`: constante `PROXY_GAMMAS = (1.5, 1.5)` usada no `phase_proxy` (padrão idêntico; controle refeito 59,39 ± 0,12). Comandos: `uv run --no-sync python -m src.scripts.run_e104_gamma2_blood {gen,arms,arm-e101b,metrics,proxy --gammas G1 G2}`. Receita = E101 in0.3 (gate all 0,2, dentro do sangue 0,3, pools 10k, seed 42, modelo seed 53) mudando só γ: A1 `--step-gammas 1.5 1`; A2 `--step-gammas 1 1 --prop-gammas 1.5 1.5`. Sorteio idêntico à E101b (sangue 15%, corte 0,3 / 0,1 no sangue). B_real: linhas de sangue trocadas por sangue do E10.5 real (rótulo oficial, seed 42); B_e11: por sangue (kNN) do E11.5 previsto. Controles: E11.5 de A1 = E101 bit a bit; sorteio reproduz a E101b bit a bit.
**Resultados** (cp10k; nn = distância ao vizinho real ÷ retidas; tabela completa em `outputs/population_transformer/E104/comparison.md`):

| braço | sarcômero CM | epicárdio | ciclo sangue | Mki67 sg | Hbb-bs / Hbb-bt | Hbb-y | genes sg | nn | ensaio |
|---|---|---|---|---|---|---|---|---|---|
| E10.5 real | 230 | 18,9 | 27,1 | 15,9 | 4,4 / 28,3 | 870 | 1.595 | 1,00 | — |
| E101b | 590 | 74,9 | 85,5 | 67,0 | 1,0 / 16,7 | 2.667 | 813 | 1,50 | 59,39 ± 0,12 |
| 1ª sub (68,93) | 281 | 42,1 | 2,9 | 1,9 | 0,5 / 7,5 | 6.520 | 1.579 | 1,23 | — |
| A1 (γ 1,5/1) | 469 | 59,2 | 106,8 | 79,6 | 1,7 / 19,8 | 2.614 | 1.271 | 1,36 | 58,01 ± 0,09 |
| A2 (γ 1/1) | 381 | 51,0 | 83,8 | 59,7 | 1,8 / 23,1 | 2.618 | 1.571 | 1,24 | 55,77 ± 0,64 |
| A1_Breal | 469 | 59,2 | 27,5 | 15,8 | 4,9 / 26,8 | 904 | 1.542 | 1,26 | (A1) |
| A2_Breal | 381 | 51,0 | 24,9 | 15,1 | 4,1 / 26,6 | 853 | 1.599 | 1,17 | (A2) |
| A2_Be11 | 381 | 51,0 | 43,0 | 28,4 | 4,1 / 30,0 | 1.746 | 1.610 | 1,20 | (A2) |
| E101b_Breal | 590 | 74,9 | 25,8 | 15,1 | 4,7 / 25,8 | 879 | 1.550 | 1,39 | (E101b) |

Ensaio (DE / direção / MMD / variograma): γ 1,5/1,5 51,3/57,5/65,9/62,2; 1,5/1 51,5/56,9/63,4/59,6; 1/1 50,7/55,9/59,8/56,0.
**Leitura dos critérios:** nenhum braço atende os três. Sarcômero: só a 1ª submissão (281) fica na faixa; γ1 nos dois passos chega a 381. Sangue B_real: Mki67 e perfil iguais ao real por construção; Hbb-bs/bt ≈ real (diferença de amostragem; critério formal "≥" não atendido em um dos genes). B_e11 fica no meio. Custo: γ1 no passo 2 −1,38; γ1 nos dois −3,62 no ensaio (perdas em MMD e variograma). O ensaio não avalia a troca do sangue (o proxy não discrimina o sangue; E099–E101).
**SHA-256:** A1 `28180a3f…`; A2 `91596f5f…`; A1_Breal `82338380…`; A1_Be11 `706026ca…`; A2_Breal `0dbd909d…`; A2_Be11 `126de8ad…`; E101b_Breal `fcc0033f…`.
**Decisão:** pendente do responsável (2ª e última submissão).

## E105 — Sangue de 1 passo (E11.5) no lugar do sangue de 2 passos; teste análogo no ensaio (2026-11-12, só inferência)
**Pergunta (responsável, após a segunda opinião do Fable 5.2):** trocar o sangue da E101b pelo sangue do E11.5 previsto (menos exagerado: Hbb-bs 3,5, Hbb-bt 34, Mki67 43, 1.409 genes/célula) é melhor?
**Produção (montagem, sem modelo):** `run_e104_gamma2_blood arm-e101b --fonte e11` → `outputs/population_transformer/E104/arms/E101b_Be11/e12_5_E101b_Be11_1500.h5ad` (SHA `ae3a2a8b…`; 225 linhas de sangue trocadas por sangue kNN do E11.5 do E101, seed 42; o campo `n_sangue_E105_disponivel` = 630 no JSON é o pool do E11.5).
**Ensaio análogo:** `src/scripts/run_e105_blood_onestep_proxy.py` (agente principal; `uv run --no-sync python -m src.scripts.run_e105_blood_onestep_proxy`, ~2 min GPU). Proxy E8.5→E9.5→E10.5 com a receita E101b (γ 1,5/1,5, gate 0,2, dentro 0,3, corte 0,3/0,1, sangue 15%, sorteios 42/43/44); sobre o mesmo sorteio, braços base, e1 (sangue trocado pelo sangue kNN do 1º passo = E9.5 previsto) e real95 (sangue trocado por sangue real do E9.5, análogo da cópia do E10.5 na produção). Critério declarado antes: e1 custando > 0,3 vs base → fica a E101b.
**Resultados (média de 3 sorteios; diferença pareada vs base):**

| braço | total | DE | direção | MMD | variograma | Δ |
|---|---|---|---|---|---|---|
| base (= E101b) | 59,39 ± 0,12 | 51,33 | 57,47 | 65,86 | 62,17 | 0 |
| e1 (sangue de 1 passo) | 58,40 ± 0,07 | 50,71 | 57,12 | 64,46 | 60,52 | −0,99 |
| real95 (cópia do estágio de referência) | 59,74 | 51,44 | 58,41 | 65,50 | 63,12 | +0,35 |

**CORREÇÃO (2026-11-12):** a 1ª execução deu real95 = 61,13 (+1,74), mas era bug do agente principal, achado pela segunda opinião (Fable 5.2): o E9.5 tem só 213 células de sangue para 225 linhas, o sorteio repetiu índices e `_ler_linhas` não aceita repetidos (repetidos viravam linhas **zeradas**: 95 de 225 no sorteio 42). As linhas vazias inflavam o variograma (+6,3); zerar 95 linhas do próprio base dá +1,1. Corrigido no script (lê linhas únicas e reindexa; assert sem linhas vazias); resultado com bug guardado em `outputs/population_transformer/E105/bug/`. A tabela acima é a versão corrigida (real95 por sorteio: 59,64 / 59,69 / 59,89; ainda com ~40% de células repetidas). A produção (E101b_Breal/Be11) não tinha o bug (0 linhas zeradas, 0 repetidas).
**Validade do análogo (2ª opinião, verificado por ela):** no proxy o sangue previsto é ruim (2.850 genes/célula, hemoglobina 0,048, perfil parecido com o E8.5; concordância de sinal com a tendência real 63%, contra 93% na produção); mesmo assim a cópia só empata/ganha pouco. Na produção, onde o sangue previsto segue a tendência, espera-se a cópia relativamente pior. Oráculo do proxy (sangue real do E10.5): +3,3; sangue do E8.5: −2,6; sem sangue: −8,2; corte no sangue irrelevante.
**Conclusão corrigida:** sangue de 1 passo rejeitado (−0,99, critério declarado); cópia do estágio de referência sem ganho que justifique a troca (+0,35 num análogo favorável a ela). Recomendação (agente principal e 2ª opinião): manter a E101b sem troca.
**Decisão:** pendente do responsável.

## E106 — Âncora = própria célula sorteada (sem vizinho mais próximo) na receita E101b (2026-11-12, só inferência)
**Origem:** revisão de código (Fable/Opus, 2026-11-12) da candidata E101b. O código reproduz o arquivo bit a bit e o gate faz o que o E084/E101 descrevem, mas `decode_zero_weighted_change` usa como âncora a célula de origem **mais próxima da posição prevista**, não a célula sorteada (herança do E016/E027). Com γ_center 1,5 os grupos que andam muito caem sobre poucas células de fronteira: na E101b, 18,9% das células têm uma "gêmea" (Jaccard dos genes ligados > 0,8; real 0%; 1ª submissão 2,3%); sangue 225 células de 101 âncoras (64% com gêmea), cardíaco k0 775 células de 289 âncoras no pool. Passo 2: 85,8% de âncoras distintas (γ1: 93,3%; 1ª submissão 98,3%).
**Hipótese:** usar a própria célula sorteada como âncora elimina as gêmeas sem custo no ensaio.
**Critério declarado antes (aprovado pelo responsável):** ensaio (receita E101b, sangue 15%, sorteios 42/43/44) com custo ≤ 0,3 no total vs base, e gêmeas < 5%.
**Código:** opção `self_anchor` (padrão False = inalterado) em `decode_zero_weighted_change` → `generate_zero_weighted` → `rollout_step`, flag `--self-anchor` em `run_e075_rollout_e125.py` (Sonnet; revisado pelo agente principal); testes `tests/test_e106_self_anchor.py` (3 passam; com E084/E104, 12 passam). Script `src/scripts/run_e106_self_anchor.py` (`proxy {base,self}`, `gen`, `arms`). Branch `togs`, não commitado.
**Configuração:** idêntica à E101b (modelo seed 53, checkpoint E077, γ 1,5/1,5, gate all 0,2, dentro do sangue 0,3, seed 42, pools 10k, kNN E094, ao redor 0,15, sangue 15%, corte 0,3 / 0,1 no sangue) + `--self-anchor`.
**Ensaio (média de 3 sorteios):**
| braço | total ± dp | DE | direção | MMD | variograma | gêmeas |
|---|---|---|---|---|---|---|
| base (vizinho; reproduz 59,39) | 59,39 ± 0,12 | 51,33 | 57,47 | 65,86 | 62,17 | 8,9–9,7% (sangue 26–28%) |
| própria célula | 59,41 ± 0,16 | 51,92 | 57,48 | 65,53 | 62,00 | 0% |
Diferença pareada +0,02 (+0,07 / −0,02 / +0,01). **Critério atendido.**
**Produção (1.500 células, mesmo sorteio; real = E10.5, 1.500 células, rótulos oficiais):**
| | E101b (vizinho) | E106 (própria) | E10.5 real |
|---|---|---|---|
| gêmeas | 18,9% (sangue 64%) | **0%** | 0% |
| sangue % / hemoglobina mediana | 15,0 / 0,41 | 15,2 / 0,42 | 14,8 / 0,17 |
| genes/célula no sangue | 813 | **1.109** | 1.644 |
| sarcômero (Myh6/7, Myl7/2, Tnnt2, Actc1) em -CM, cp10k | 592 | 551 | 221 |
| células com gene dominante > 30% | 7,3% | 9,1% | 0% |
| composição (cardíaco / ao redor / ambíguos) | 67,3 / 4,1 / 13,5 | 66,9 / 3,7 / 14,2 | — |
Controle: o sorteio da base reproduz o arquivo E101b bit a bit; sarcômero da E101b 592 ≈ 590 do E103.
**Leitura:** a âncora própria elimina as gêmeas e devolve diversidade ao sangue (mais genes por célula) sem custo no ensaio. Não corrige a hemoglobina (41%) nem o exagero do sarcômero, que vêm da mudança decodificada e do γ (E103/E104). Gene dominante > 30% sobe um pouco (7,3 → 9,1%).
**Artefato:** `outputs/population_transformer/E106/arms/self_sangue15_bc0.1/e12_5_E106_self_sangue15_bc0.1_1500.h5ad` (SHA-256 `2c06f817426233a8ae352c07c1cb976c23a42f6bf85eecb156c2792dd830b9c5`, contrato válido). Demais em `outputs/population_transformer/E106/` (`proxy_*`, `gen10k_self/`, `arms_results.json`, `logs/`).
**Decisão:** E106 escolhida pelo responsável como 2ª submissão (2026-11-12, após E107/E108).

## E107 / E107b / E108 — Freio em todos os genes do sangue e γ 1,4 / 1,3 sobre a receita E106 (2026-11-12, só inferência)
**Achado que motivou (análise da E106):** o freio do E101 só nas 7 globinas desloca a inflação para outros genes eritroides no sangue previsto: Slc25a21 14,6% médio da célula (real E10.5 0,31%; máximo real <1%; 50×), Slc25a37 7,1% (28×), Mt1 3,2% (16×); 43 células com Slc25a21 dominante. A E101b tinha o mesmo; a 1ª submissão não (globina dominava). Outras classes sem inflação comparável (pior: Vcan 11× nos cardíacos). O ensaio não vê (sangue do proxy pouco muda de perfil).
**Código:** `make_gate(..., blood_inside_all=False, blood_globin_extra=1.0)` em `e084_lineage_gate.py` e flags `--blood-inside-all` / `--blood-globin-extra` em `run_e075_rollout_e125.py` (Sonnet; revisado; padrão inalterado; 16 testes passam). Script `src/scripts/run_e107_blood_all_genes.py` (`reference`, `run TAG` = gen + sorteio + ensaio). Receita = E106 (âncora própria, gate all 0,2, γ 1,5/1,5, seed 42, modelo seed 53, pools 10k, kNN E094, ao redor 0,15, sangue 15%, corte 0,3 / 0,1 no sangue). Ensaio = proxy E099 com a mesma receita e γ do braço.
**Critérios declarados antes:** sangue com Slc25a21/Slc25a37/Mt1 ≤ 3× E10.5 real; hemoglobina mediana 0,17–0,45 (E107; corrigido para 0,45–0,65 no E107b, após análise da tendência real: medianas E8.5 0,048 / E9.5 0,061 / E10.5 0,177, extrapolação logit 0,48–0,70; máximo real E10.5 0,51); genes/célula de sangue ≥ 1.109; outras classes inalteradas; ensaio ≥ 59,41 − 0,3.
**Resultados (1.500 células; sangue = % médio da célula):**
| braço | Slc25a21 | Slc25a37 | Mt1 | hemo | genes sg | Mki67 sg | sarcômero CM | dom>30% | ensaio | SHA |
|---|---|---|---|---|---|---|---|---|---|---|
| E10.5 real | 0,31 | 0,25 | 0,19 | 0,17 | 1.644 | 0,15 | 221 | 0% | — | — |
| E106 (globinas 0,3) | 14,6 | 7,1 | 3,2 | 0,42 | 1.109 | 0,54 | 552 | 9,1% | 59,41 ± 0,16 | 2c06f817 |
| E107 todos 0,3 | 0,51 | 0,21 | 0,16 | 0,86 | 1.425 | 0,08 | 571 | 10,8% | 58,34 ± 0,59 | 3cd34a68 |
| E107 todos 0,5 | 0,19 | 0,10 | 0,10 | 0,98 | 219 | 0,04 | 556 | 12,5% | 58,62 ± 0,58 | 2ed3fce1 |
| **E107b todos 0,3, globinas 0,20** | 0,93 | 0,49 | 0,33 | **0,60** | **1.621** | **0,15** | 587 | 8,8% | 58,32 ± 0,59 | 95fce430 |
| E107b todos 0,3, globinas 0,15 | 1,23 | 0,62 | 0,47 | 0,47 | 1.735 | 0,21 | 531 | 6,7% | 58,32 ± 0,59 | 2381d5c3 |
| E108 γ 1,4 (receita E106) | 13,6 | 6,0 | 3,0 | 0,42 | 1.015 | 0,59 | 527 | 7,5% | 58,75 ± 0,40 | 09e4acb5 |
| E108 γ 1,3 (receita E106) | 12,0 | 5,5 | 2,6 | 0,45 | 1.188 | 0,54 | 421 | 8,1% | 57,45 ± 0,18 | 9a797c29 |
Composição igual em todos (cardíaco 65–68, sangue 15, ao redor 4–5, ambíguos 13–16); gêmeas 0% (0,3% em todos 0,5). O sarcômero varia ±30 entre braços de γ 1,5 só pelo sorteio (o freio não toca cardiomiócitos).
**Leitura:**
1. Freio só em todos os genes (E107): resolve os eritroides acessórios, mas a hemoglobina dispara (0,86–0,98): na E106 a globina 0,42 era segurada pelo próprio Slc25a21 inflado na renormalização. Negativo.
2. E107b globinas 0,20: hemoglobina 0,60 (na faixa), genes/célula 1.621 (≈ real), Mki67 = real, Slc25a21 3,0× (no limite do critério), Slc25a37/Mt1 < 2×. Globinas 0,15: hemoglobina 0,47, mas Slc25a21 4× (falha), porque menos globina devolve espaço aos acessórios.
3. Ensaio: todos os braços com freio em todos os genes custam ~1,1 (58,3 vs 59,41) → **falham o critério de custo**. No proxy o sangue real muda muito (E8.5→E10.5) e frear o passo inteiro do sangue é penalizado; a patologia que o freio corrige só existe na produção.
4. γ (E108): 1,4 reduz o sarcômero 5% por −0,66; 1,3 reduz 24% (421, ainda 1,9× real) por −1,96. Responsável decidiu manter γ 1,5.
**Decisão:** γ 1,5 mantido (responsável). Sangue: E107b globinas 0,20 atende os critérios biológicos e falha o de custo (−1,1). **Responsável escolheu a E106** (critério: nota esperada; ver correção abaixo). Arquivo E107b não usado `all0.3_ge0.667` (`outputs/population_transformer/E107/all0.3_ge0.667/e12_5_E107_all0.3_ge0.667_1500.h5ad`).
**Correção / teste de sensibilidade (2026-11-12, mesmo dia):** o agente afirmou que o artefato do sangue da E106 "tende a pesar no MMD e no variograma"; não verificado e não sustentado. Teste (alvo substituto = E10.5 real, 3 sorteios de 1.500; não é o E12.5): trazer só Slc25a21/Slc25a37/Mt1 do sangue da E106 ao nível real muda MMD +0,2 e variograma +0,3 na escala do placar (o variograma sorteia 20.000 pares de genes, só 3 tocam esses genes; o MMD usa 30 PCs ajustados no alvo). E107b fica +2,6 MMD / +5,7 variograma acima da E106 contra o E10.5, mas por construção (sangue freado = mais parecido com o E10.5), o que não diz nada sobre o E12.5. As métricas veem o quanto o sangue andou, não o artefato em si; a única evidência sobre o E12.5 é o ensaio (E107b −1,1).

## E109 — Mesma régua para as receitas candidatas: ensaio de 1 e 2 passos ao lado da nota oficial (2026-11-12, só inferência)
**Pergunta (responsável):** como o ensaio de 1 passo e o de 2 passos se relacionam com a nota oficial, e quão grave é a queda 59 → 58 da E107b.
**Código:** `src/scripts/run_e109_proxy_ladder.py` (agente principal). Placar = o do ensaio E099/E106 (metade A, referência E9.5). Modelo seed 53, encoder/K-means seed 42. 1 passo: E9.5 real → E10.5; sub1 com pool 5.000 → 1.500 (como o 64,94); E106/E107b com pool 16.667 → 16.667 → sorteio kNN, **sangue 13%** (o E9.5 real inteiro tem só 213 células de sangue; 15% inalcançável), 3 sorteios. 2 passos: sub1 = arquivo E081 `s53_prod` reescorado; E106/E107b = médias do E106/E107. Controle: E081 `s53_single` reescorado = 64,94 (reproduz).
**Resultados:**
| receita | 1 passo | 2 passos | LB oficial E12.5 |
|---|---|---|---|
| γ3 passo único (64,94) | 64,94 | — | — |
| 1ª submissão (γ_c 1, γ_p 1,5, sem pós-processamento) | 58,62 | 55,14 | **68,93** |
| E106 | 62,59 ± 0,59 | 59,41 ± 0,16 | — |
| E107b | 62,36 ± 0,69 | 58,32 ± 0,59 | — |
Componentes (DE / direção / MMD / variograma): sub1 1 passo 51,6 / 64,0 / 62,3 / 55,1; 2 passos 48,8 / 57,0 / 59,1 / 54,7. E106 1 passo 52,1 / 61,9 / 70,3 / 65,1.
**Leitura:**
1. Os dois ensaios ordenam igual: E106 > E107b > 1ª submissão. Diferença E106 − sub1: +4,0 (1 passo) e +4,3 (2 passos). E106 − E107b: +0,2 (1 passo, sem discriminação: no E9.5 quase nenhuma célula de sangue passa o limiar de globina do freio) e +1,1 (2 passos).
2. **Ressalva importante:** a vantagem da E106 sobre a 1ª submissão no ensaio vem quase toda do sorteio de sangue a 15%, e no ensaio 15% é exatamente o sangue do gabarito (E099: mesma receita com sangue natural 52,67 vs 59,60 com 15%). Sem essa aposta, a receita E106 fica ~2,5 abaixo da 1ª submissão (52,7 vs 55,1). No E12.5 os 15% são aposta, não informação.
3. Só há um ponto de calibração ensaio → LB (sub1: 55,14 → 68,93); não dá para estimar a escala da relação.
**Decisão:** E106 mantida pelo responsável; a ressalva 2 fica registrada (o ganho esperado da E106 depende de o sangue do E12.5 estar perto de 15%).
**E109b — ensaio de 2 passos com sangue natural (sem reponderar; pedido do responsável):** E106 52,55 ± 0,34 (DE 45,9 / direção 53,4 / MMD 55,4 / variograma 55,6); E107b 52,39 ± 0,35 (−0,16, dentro do ruído). Sangue no sorteio 2,2–2,6% (gabarito 15,1%). 1ª submissão (E081 `s53_prod`, sem reponderar) 55,14 com sangue 4,4% (kNN). Conclusões: (1) o custo de 1,1 da E107b só aparece com 15% de sangue (o freio age nas células de sangue; com 2% quase não pesa); (2) sem a aposta no sangue, a receita E106 fica ~2,6 abaixo da 1ª submissão no ensaio; parte disso é que a 1ª submissão já gera mais sangue (4,4% vs 2,4%). Saídas: `outputs/population_transformer/E106/proxy_self_sanguenat/`, `outputs/population_transformer/E107/all0.3_ge0.667/proxy_sanguenat/`.

## E110 — Composição prevista respeitada no 2º passo e sangue com fração congelada (2026-11-12/13, só inferência)
**Hipótese:** a receita E106 perdia ~6 pontos no ensaio com sangue natural (52,55 vs E076 γ1,5 58,37 / E085 58,48) porque os pools de 10 mil fazem o 2º passo gerar 10.000 de 10.000 células (sorteio sem reposição pega todas as âncoras e ignora a composição prevista; E103). Proposta do responsável: deixar o modelo montar a composição e manter a fração do sangue (γ_prop = 0 nos grupos de sangue; o modelo prevê o sangue encolhendo 17× no passo 1, então γ_prop > 1 o encolheria mais).
**Critério declarado antes:** algum braço com composição respeitada e sangue natural ≥ 56 no ensaio (controle E106 52,55); senão, sem produção.
**Código:** `rollout_step(..., prop_gamma_fn=None)`, `blood_prop_freeze_fn` em `e078_fixes.py`, flag `--blood-prop-freeze` em `run_e075_rollout_e125.py` (Sonnet; revisado; padrão inalterado; testes `tests/test_e110_blood_prop_freeze.py`, 19 passam no conjunto). Script `src/scripts/run_e110_composition.py` (`proxy`, `prod`, `prod_s15`). Receita = E106 (seed 53, γ 1,5/1,5 salvo `_g2`, gate all 0,2, globinas do sangue 0,3, âncora própria, corte 0,3 / 0,1 no sangue).
**Ensaio (E8.5 16.667 → …; média de 3 réplicas):**
| braço | tamanhos | sangue | total ± dp | DE | direção | MMD | variograma |
|---|---|---|---|---|---|---|---|
| E106 (controle) | → 10.000 → 10.000 → sorteio | 2,4% | 52,55 ± 0,34 | 45,9 | 53,4 | 55,4 | 55,6 |
| E106 sangue 15% | idem | 15% | 59,41 ± 0,16 | 51,9 | 57,5 | 65,5 | 62,0 |
| A1 | → 5.000 → 1.500 | 4,6% | **58,21 ± 0,36** | 47,6 | 57,9 | 64,0 | 63,0 |
| A2 | → 10.000 → 5.000 → sorteio | 4,6% | 55,27 ± 0,28 | 47,0 | 55,6 | 60,1 | 58,0 |
| A2_s15 | idem, sangue 15% | 15% | **60,60 ± 0,29** | 51,7 | 58,2 | 68,3 | 63,1 |
| A2_frz | idem, γ_prop 0 no sangue | 3,5% | 54,53 ± 0,17 | 46,3 | 55,5 | 58,6 | 57,4 |
| A1_g2 | γ 2/2 | 5,1% | 59,84 ± 0,61 | 47,9 | 58,4 | 66,1 | 67,2 |
| A2_g2 | γ 2/2 | 5,0% | 58,59 ± 0,71 | 47,7 | 57,6 | 64,9 | 63,9 |
| A2_s15_g2 | γ 2/2, sangue 15% | 15% | 61,63 ± 0,38 | 51,0 | 59,0 | 69,3 | 66,8 |
| A2_frz_g2 | γ 2/2, γ_prop 0 no sangue | 3,9% | 57,34 ± 0,33 | 46,9 | 56,7 | 63,0 | 62,7 |
**Critério atendido** (A1 58,21; A1_g2 59,84). Respeitar a composição vale +5,7 (A1) / +2,7 (A2) com sangue natural e +1,2 com 15% (A2_s15 vs E106). O congelamento não é avaliável no ensaio (sangue de partida E8.5 = 1,6%) e custa −0,7.
**Produção (E10.5 16.667 → 10.000 → 5.000 → sorteio 1.500, tecido ao redor 0,15, corte; comparação com real/E106 da análise E107):**
| arquivo | cardíaco / sangue / ao redor / ambíguos | sangue: Slc25a21 / hemo / genes | sarcômero CM | dom>30% | SHA |
|---|---|---|---|---|---|
| E10.5 real | 49,3 / 14,8 / 21,3 / 14,7 | 0,31 / 0,17 / 1.644 | 221 | 0% | — |
| E106 | 66,9 / 15,2 / 3,9 / 14,0 | 14,6 / 0,42 / 1.109 | 552 | 9,1% | 2c06f817 |
| frz (γ_prop 0 no sangue) | 51,1 / **29,2** / 3,7 / 16,0 | 18,9 / 0,42 / 658 | 318 | 19,3% | 8ed7da40 |
| nofrz (sangue natural) | 67,7 / 6,8 / 5,3 / 20,1 | 13,2 / 0,41 / 1.297 | 334 | 3,9% | c54675c6 |
| **nofrz_s15** (sangue 15% no sorteio) | 62,0 / 14,9 / 4,7 / 18,3 | 13,3 / 0,40 / 1.304 | **388** | 8,1% | 7f18a30b |
**Leitura:** (1) respeitar a composição melhora o ensaio e, na produção, reduz o exagero do sarcômero (552 → 334–388) sem mudar γ (o grupo k0 de sarcômero alto deixa de ganhar massa pela amostragem forçada); (2) o congelamento dá sangue demais (pool 24%, arquivo 29%) e degradado (658 genes): **rejeitado**; (3) o artefato Slc25a21 do sangue continua (freio só nas globinas, como na E106; não pesa nas métricas, ver E107); (4) a dependência da aposta no sangue cai: no ensaio A2 natural 55,3 vs 15% 60,6 (E106: 52,6 vs 59,4), e A1 natural (58,2) fica acima da 1ª submissão (55,1).
**Artefatos:** `outputs/population_transformer/E110/` (`proxy_results.json`, `prod_{frz,nofrz}/`, `prod_nofrz_s15/`, `prod_results.json`, `logs/`). Arquivo candidato: `outputs/population_transformer/E110/prod_nofrz_s15/e12_5_E110_nofrz_s15_1500.h5ad` (SHA-256 `7f18a30b…`, contrato válido).
**Decisão:** pendente do responsável. Recomendação do agente: trocar a E106 pela E110 `nofrz_s15` (mesma aposta de 15% de sangue, +1,2 no ensaio análogo, sarcômero mais perto do real). γ 2/2 dá mais +1,0 a +1,6 no ensaio, mas o responsável preferiu não mexer no γ; não gerado na produção.

## E111 — Painel biológico das candidatas e E12.5 da receita E110 com γ 2/2 (2026-11-13)
**Pedido do responsável:** antes de decidir sobre γ 2, rever os indicadores usados até aqui (tecido ao redor, globina em outras células, etc.).
**Código:** `src/scripts/analyze_e111_full_diag.py` (agente principal; só leitura; tabela em `outputs/population_transformer/E111/diag.md`); geração γ 2 via `run_e110_composition prod g2` + `prod_s15 nofrz_g2` (receita E110 nofrz com `--step-gammas 2 2`; pool sem congelar, sorteio 15% de sangue, ao redor 0,15, corte). Real = E10.5, 1.500 células (seed 0), rótulo oficial; previstos = kNN E094.
**Painel (cp10k = média por célula; CM = cardiomiócitos, EPI = epicárdio/proepicárdio):**
| indicador | E10.5 real | 1ª sub | E106 | E110 γ1,5 | E110 γ2 |
|---|---|---|---|---|---|
| cardíaco / sangue / ao redor / ambíguos % | 49 / 15 / 21 / 15 | 46 / 4 / 28 / 23 | 67 / 15 / 4 / 14 | 62 / 15 / 5 / 19 | 65 / 15 / 4 / 16 |
| fora do sangue: células com globina ≥5% | 0,2% | 33,2% | 0,6% | 0,6% | 1,0% |
| globina média % (cardíaco / ambíguo / ao redor) | 0,29 / 0,35 / 0,56 | 3,1 / 6,4 / 9,8 | 0,48 / 0,92 / 2,0 | 0,48 / 1,0 / 1,7 | 0,57 / 1,1 / 1,9 |
| sangue: hemoglobina / genes | 0,17 / 1.644 | 0,97 / 1.579 | 0,42 / 1.109 | 0,40 / 1.304 | 0,32 / 1.203 |
| sangue: Slc25a21+Slc25a37+Mt1 / ciclo (cp10k) | 76 / 26 | 23 / 3 | 2.492 / 68 | 2.248 / 65 | 3.523 / 52 |
| dominante p90 / células >30% | 0,07 / 0% | 0,14 / 4,7% | 0,28 / 9,1% | 0,26 / 8,1% | 0,31 / 10,3% |
| sarcômero CM | 221 | 281 | 558 | 394 | 359 |
| epicárdio EPI / colágeno fora do sangue | 23 / 9 | 55 / 17 | 80 / 27 | 82 / 25 | 109 / 33 |
| ribossomais / mitocondriais % (mediana) | 10,7 / 7,5 | 8,7 / 8,7 | 6,6 / 7,0 | 7,1 / 7,7 | 6,1 / 7,2 |
| genes/célula / células acima do máx. real | 2.957 / 0% | 3.231 / 5,9% | 3.229 / 11,8% | 3.227 / 10,8% | 3.009 / 14,2% |
| gêmeas / tipos finos ≥1% | 0% / 19 | 2,3% / 22 | 0% / 17 | 0% / 17 | 0% / 17 |
**Ensaio correspondente (E110):** γ 1,5 A2 natural 55,27 / 15% 60,60; γ 2 A2 natural 58,59 / 15% 61,63 (A1 59,84).
**Leitura:** (1) tecido ao redor e globina fora do sangue seguem controlados em E106/E110 (a 1ª submissão tinha 33% das células não sanguíneas com globina ≥5%); (2) γ 2 melhora o ensaio (+1,0 com 15%, +3,3 natural) e não piora o sarcômero (359 vs 394; a composição respeitada contém o k0), mas amplia epicárdio (+33%), colágeno (+34%), eritroides acessórios no sangue (+57%) e valores acima do máximo real (14%); (3) nenhum indicador novo fora do sangue saiu do padrão já conhecido.
**Arquivo γ 2:** `outputs/population_transformer/E110/prod_nofrz_g2_s15/e12_5_E110_nofrz_g2_s15_1500.h5ad` (contrato válido; SHA em `E110/prod_results.json`).
**Segunda opinião (Fable 5.2, só leitura, 2026-11-13):** escolhe E110 γ2 (~55%; γ1,5 ~35%; E106 ~10%); o desempate é o melhor-de-2 (a 1ª submissão já cobre o cenário conservador). Conferiu o contrato do γ2. Riscos: γ2 extrapola além de qualquer mudança real (norma do deslocamento médio vs E10.5: real E9.5→E10.5 11,7, E8.5→E10.5 13,5; 1ª sub 7,65; γ1,5 13,0; γ2 16,8; genes com |lfc| ≥ 0,25: 452 / 621 / 171 / 627 / 950); ~0,74 do +1,03 do γ2 a 15% vem do variograma, via queda de genes/célula (média 2.725 vs γ1,5 2.948 vs real 2.980), imitando o salto técnico de detecção E9.5→E10.5 do ensaio, que não deve se repetir no E12.5; réplicas A2 variam só o sorteio (dp real maior, A1_g2 0,61); o ensaio usa o E9.5 como referência do DE; custo da aposta de 15% contra gabarito com pouco sangue nunca medido. A "incoerência" de genes/célula apontada é mediana (painel) vs média (dela), não erro. Checagens sugeridas em `docs/NEXT_STEPS.md`.
**Decisão:** responsável e agente concordam com E110 γ2 como candidata à 2ª submissão (não submetida), condicionada às checagens baratas de `docs/NEXT_STEPS.md`; fallback E110 γ1,5.

## E112 — Bateria de desempate pré-submissão: gabarito com 4% de sangue, seeds de geração do pool e ablação do corte (2026-11-13, só inferência)
**Motivação:** executar as 3 checagens de `docs/NEXT_STEPS.md` ("Antes da 2ª submissão") para decidir entre `E110 γ2` (`prod_nofrz_g2_s15`) e `E110 γ1,5` (`prod_nofrz_s15`), medindo (1) a robustez a diferentes seeds de geração do pool `10.000 → 5.000` (`gen_seed` 42/43/44 × sorteios 42/43/44 = 9 rodadas, mantendo `model_seed=53` fixo), (2) o custo da aposta de 15% de sangue caso o gabarito tenha apenas 4% de sangue (`T_b04`, 1.104 células, remoção aleatória de sangue com seed 0 preservando as demais classes, como no E087), e (3) a avaliação sem o filtro de zeros (`t=0` vs `t=0,3 / 0,1`) em `gen_seed=42`.
**Código:** `src/scripts/run_e112_tiebreak.py`; saída `outputs/population_transformer/E112/results.json`. Comando: `uv run --no-sync python -m src.scripts.run_e112_tiebreak`.
**Sanidade:** em `gen_seed=42` contra `T_orig` (15,13% de sangue), reproduz bit a bit todas as médias e desvios do E110 (`A2_s15` 60,60 ± 0,29; `A2_s15_g2` 61,63 ± 0,38; `A2` 55,27 ± 0,28; `A2_g2` 58,59 ± 0,71).
**Resultados — Matriz de decisão (média de 9 rodadas = 3 `gen_seeds` × 3 sorteios; entre parênteses `gen_seed=42`):**
| Braço | Gabarito `T_orig` (15,1% sangue) | Gabarito `T_b04` (4,0% sangue) | **Média (15% e 4%)** | **Pior caso (mín.)** |
|---|---|---|---|---|
| **E110 γ2 sangue 15%** (`A2_s15_g2`) | **61,80** (61,63) | **60,00** (59,82) | **60,90** (60,73) | **60,00** (59,82) |
| **E110 γ1,5 sangue 15%** (`A2_s15`) | 60,75 (60,60) | 59,93 (59,76) | 60,34 (60,18) | 59,93 (59,76) |
| E110 γ2 sangue natural ~5% (`A2_g2`) | 58,35 (58,59) | 60,68 (60,96) | 59,52 (59,78) | 58,35 (58,59) |
| E110 γ1,5 sangue natural ~4,6% (`A2`) | 55,60 (55,27) | 58,81 (58,43) | 57,21 (56,85) | 55,60 (55,27) |
Por `gen_seed` (42 / 43 / 44) em `T_orig`: γ1,5 `s15` = 60,60 / 60,88 / 60,77 (dp 0,14); γ2 `s15` = 61,63 / 61,58 / 62,19 (dp 0,34). Em `T_b04`: γ1,5 `s15` = 59,76 / 60,05 / 59,97 (dp 0,15); γ2 `s15` = 59,82 / 59,79 / 60,39 (dp 0,34).
**Teste sem corte (`no_cut`, `t=0` vs `with_cut`, `t=0,3 / 0,1` no sangue; `gen_seed=42`, `T_orig`):**
- γ1,5 `s15`: sem corte **59,91** (DE 51,99 / Dir 58,04 / MMD 67,86 / Vario 60,21; mediana 3.698 genes/cél) → com corte **60,60** (+0,69; Vario +2,90; 3.584 genes/cél).
- γ2,0 `s15`: sem corte **60,99** (DE 51,13 / Dir 58,76 / MMD 69,16 / Vario 63,85; mediana **3.695 genes/cél**) → com corte **61,63** (+0,64; Vario +2,96; 3.435 genes/cél).
**Leitura:**
1. **Aposta de 15% de sangue é altamente assimétrica a favor de `s15`:** se o alvo tiver 15% de sangue, `s15` ganha +3,45 (γ2) a +5,15 (γ1,5) sobre sangue natural; se o alvo tiver apenas 4% de sangue (`T_b04`), `s15` perde só −0,68 (γ2: 60,00 vs 60,68) e em γ1,5 ainda supera o sangue natural (59,93 vs 58,81). Tanto pela média dos dois cenários (60,90) quanto pelo pior caso (60,00), `s15` domina.
2. **O ganho do γ2 no variograma não é artefato do corte:** sem corte nenhum (`t=0`), γ1,5 e γ2 têm exatamente o mesmo número de genes detectados por célula (3.698 vs 3.695) e ainda assim o γ2 vence por **+1,08** no total (60,99 vs 59,91), com +3,64 no variograma e +1,30 no MMD. O corte adiciona ~+0,65 de forma idêntica aos dois.
3. **Desempate γ2 × γ1,5:** γ2 vence nas 3 `gen_seeds` em `T_orig` (+1,05 na média de 9 rodadas), empata com leve vantagem em `T_b04` (+0,07: 60,00 vs 59,93) e tem **média entre os cenários 15% e 4% de 60,90 vs 60,34 (+0,56 ≥ +0,50)**.
**Decisão:** confirmada a recomendação de **E110 γ2 (`outputs/population_transformer/E110/prod_nofrz_g2_s15/e12_5_E110_nofrz_g2_s15_1500.h5ad`, SHA-256 `75bc19f5a9de20f62b4adc51fff8cfd47e81a1688dcfe0f3fc5dca94d39df82d`)** para a 2ª submissão oficial.
**Resultado oficial (2026-11-13, submetido pelo responsável):** E110 γ2 → **LB T1:test 65,09** (DE 61,9 / direção 71,2 / MMD 69,1 / variograma 55,4). Total conferido: 0,25·61,9 + 0,25·71,2 + 0,30·69,1 + 0,20·55,4 = 65,085.
| componente | 1ª (E080) | 2ª (E110 γ2) | Δ | peso × Δ |
|---|---|---|---|---|
| DE | 65,8 | 61,9 | −3,9 | −0,98 |
| direção | 73,5 | 71,2 | −2,3 | −0,58 |
| MMD | 68,0 | 69,1 | +1,1 | +0,33 |
| variograma | 68,5 | 55,4 | −13,1 | −2,62 |
| **total** | **68,93** | **65,09** | **−3,84** | |
**Leitura:** (1) o ensaio de 2 passos ordenava E110 γ2 (61,63) muito acima da 1ª submissão (55,14), e o LB inverteu a ordem. Com dois pontos de calibração, o ensaio E9.5→E10.5 não previu o E12.5. (2) A perda veio quase toda do variograma, justamente o componente que o E111/E112 apontou como fonte do ganho do γ2 no ensaio (menos genes/célula e corte); o MMD foi o único que melhorou. (3) Ainda não se sabe qual parte (γ2, sangue 15%, corte 0,3, âncora própria, composição do 2º passo) causou a queda no variograma: não há submissões para isolar o efeito.
**Decisão:** resultado final = melhor das 2 = **68,93** (1ª submissão). Não restam submissões oficiais.

## E113 — Task 2 coração, v0: Transformer de população da Task 1 + posição herdada (2026-11-13)
**Pedido (responsável):** primeira ideia para a Task 2 reaproveitando embedding, Transformer e delta da Task 1; implementação pelo Antigravity (Gemini 4 Hydrogen High) por pedido explícito do responsável.
**Desenho:** `docs/E113_T2_HEART_V0.md` (escrito antes de rodar, com critérios). Dados D014/D015 (`data/T2/E8.5.h5ad`, `data/T2/E10.5.h5ad`, MERFISH 500 genes); os estágios de treino oficiais (E8.25/E8.75/E9.5) não estão na máquina, então há uma só transição real (E8.5 → E10.5). Partição 60/10/30 por estágio (seed 0); padronização por gene; AE 500→48 (hidden 256, 200 épocas, seed 42) + decoder ridge; K-means 32; `GroupTransitionTransformer` small (model_seed 53) com 16 pares de treino (1.024 → 1.024 células) e 4 de validação; geração de 5.000 células a partir de E8.5-teste (γ 1, β 0, seeds 42/43/44). Posição: cada célula herda o xyz da célula sorteada, centrado e × ŝ = rms(E10.5-treino)/rms(E8.5-treino) = **1,726**. Placar: `veckit.score("T2")` contra 16.786 células de E10.5-teste (10%), referência E8.5-teste; skill com piso = B0 (copiar E8.5) e teto = 5.000 células de E10.5-teste disjuntas; pesos oficiais (4 blocos de 25%).
**Código:** `src/scripts/run_e113_t2_heart_v0.py`, `tests/test_e113_t2.py`, `validate_task2_output` em `src/m0_contract.py`, parâmetro opcional `return_selected` em `generate_zero_weighted` e `rollout_step` (padrão inalterado). Escrito pelo Hydrogen; revisado e executado pelo agente principal (o Antigravity em modo `-p` encerrou antes de rodar, e `--mode auto` não está disponível na conta).
**Testes:** 24 passam; 2 falhas em `tests/test_e061_linear_encoder.py` são **anteriores** ao E113 (falham igual com as mudanças guardadas no stash; o teste espera `--encoder {nystrom,linear}` no help).
**Comando:** `uv run --no-sync python -m src.scripts.run_e113_t2_heart_v0` (1.057 s; 980 s só no placar).
**Resultados (média ± dp de 3 réplicas; 0–100):**
| braço | total | expressão | estados | forma/escala | org. local |
|---|---|---|---|---|---|
| B0 copiar E8.5 | 50,01 ± 0,37 | 50,02 | 50,00 | 50,04 | 50,00 |
| B1 copiar + ŝ | 54,09 ± 0,39 | 50,02 | 50,00 | 66,34 | 50,00 |
| M1 modelo | 56,38 ± 0,33 | 61,75 | 60,94 | 52,48 | 50,38 |
| **M2 modelo + ŝ** | **60,33 ± 0,33** | 61,75 | 60,94 | 68,26 | 50,38 |
| C teto | 99,07 ± 1,29 | 100,00 | 99,98 | 96,34 | 99,97 |
Brutas M2 vs B0: `de_score` 0,120 vs −0,560; `de_direction` 0,291 vs −0,029; `mmd_u` 0,0794 vs 0,1053; `variogram` 0,0682 vs 0,1367; `d2_shape` 0,0202 vs 0,0265; `occupancy_dice` 0,756 vs 0,755; |`scale_log_ratio`| 0,021 vs 0,554; `neighborhood_mmd` 0,246 vs 0,250 (teto 0,0023).
**Ressalva do piso:** o piso local de DES/DCS (B0) é negativo (−0,56 / −0,03), enquanto o oficial é 0. Com piso 0 em DES/DCS: B0 48,53, B1 52,61, M1 54,93, **M2 58,88** (bloco de expressão de M2 = 55,93). A diferença M2 − B1 (+6,27) quase não muda.
**Critérios declarados:** M2 ≥ B1 + 2 → **passou** (+6,24); M2 não perde mais de 1 em forma/escala e org. local → **passou** (+1,92 / +0,38); B1 > B0 em forma/escala → **passou** (+16,31).
**Leitura:** (1) a cadeia da Task 1 transfere para o MERFISH: o delta aprendido melhora DE, direção, MMD e variograma. (2) Herdar a posição não estraga o espaço, e o sorteio pela composição prevista melhora um pouco a forma (`d2_shape`). (3) A escala resolve `scale_log_ratio`, mas aqui ŝ usa o rms verdadeiro do E10.5 (in-sample); no E12.5 terá de ser extrapolado. (4) **Organização local (25% da nota) fica no piso** (0,246 vs piso 0,250 e teto 0,002): as vizinhanças continuam sendo as do E8.5. É o maior espaço de ganho. (5) Ocupação (Dice) também não sai do piso. (6) Avaliação na própria transição de treino, com células disjuntas; **não** é validação temporal.
**Artefatos:** `outputs/t2/E113/` (config, partições, checkpoint, predições, `results.json`, `summary.md`, `run.log`).
**Decisão:** v0 aceito como base da Task 2. Próximos passos dependem do responsável: baixar os estágios de treino (E8.25/E8.75/E9.5, embrião E6.75/E7.25/E8.0) para validação temporal honesta; atacar a organização local.

## E114 — Task 2 coração: validação temporal honesta E8.25…E9.5 → E10.5 com âncoras oficiais (2026-11-13)
**Hipótese:** a vantagem do E113 (+6,2 sobre copiar com escala) se mantém quando o E10.5 fica totalmente fora do treino.
**Desenho:** `docs/E114_T2_HEART_TEMPORAL.md` (escrito antes de rodar). Dados D014, D015 e D017–D019. Treino com as transições E8.25→E8.5, E8.5→E8.75 e E8.75→E9.5 (8 pares de treino e 2 de validação por transição; partição 90/10, seed 0). AE/K-means/Transformer iguais ao E113. Fonte da geração = E9.5 inteiro; 16.786 células; seeds 42/43/44. Escala `s_fit` extrapolada por regressão de log(rms) no estágio (4 estágios de treino). Placar `veckit` T2 com alvo = 10% do E10.5 e referência = 10% do E9.5, como no quadro oficial `T2:heart:val_extrap`, usando as **âncoras oficiais** desse quadro.
**Código:** `src/scripts/run_e114_t2_heart_temporal.py`, `tests/test_e114_t2_temporal.py`, escritos pelo Antigravity/Gemini 4 Hydrogen (testes e `--quick` rodados por ele); revisado pelo agente principal sem correções. O E10.5 só é carregado depois de todas as predições. Testes: 9 passam.
**Comando:** `uv run --no-sync python -m src.scripts.run_e114_t2_heart_temporal`.
**Resultados (âncoras oficiais; média ± dp de 3 réplicas):**
| braço | total | expressão | estados | forma/escala | org. local |
|---|---|---|---|---|---|
| B0 copiar E9.5 | 49,39 ± 0,20 | 48,55 | 47,73 | 50,19 | 51,10 |
| B1 copiar × s_fit | 49,79 ± 0,20 | 48,55 | 47,73 | 51,76 | 51,10 |
| M γ1 sem escala | 51,58 ± 0,26 | 52,64 | 50,68 | 48,86 | 54,15 |
| **M γ1 × s_fit** | **52,00 ± 0,26** | 52,64 | 50,68 | 50,54 | 54,15 |
| M γ2 × s_fit | 51,47 ± 0,22 | 52,58 | 50,14 | 49,32 | 53,83 |
| C teto | 97,94 ± 1,79 | 100,00 | 99,98 | 91,85 | 99,95 |
Escala: rms E8.25 354, E8.5 255, E8.75 217, E9.5 335 (não monotônico); `s_fit` = **1,047**, contra `s_oracle` = rms(E10.5)/rms(E9.5) = 1,318 (só diagnóstico).
**Critérios:** sanidade (B0 entre 47 e 53) **passou** (49,39: o placar local reproduz o piso oficial); modelo ≥ B1 + 2 **passou por pouco** (+2,21).
**Leitura:** (1) na validação no tempo o ganho cai de +6,2 (E113, in-sample) para **+2,2**: o E113 era otimista. (2) Ganhos pequenos em todos os blocos de expressão e na organização local (+3); `de_score` 0,058 e `de_direction` 0,136, ainda longe do teto (0,94/0,99). (3) γ2 não ajuda (−0,5). (4) A escala extrapolada erra muito (1,05 contra 1,32 real): com rms irregular entre estágios, a regressão é fraca. (5) Forma/escala do modelo fica abaixo de copiar com escala (−1,2): o sorteio por composição piora `d2_shape` e `occupancy_dice`.
**Artefatos:** `outputs/t2/E114/`.
**Decisão:** o v0 é melhor que copiar, mas por pouco. Próximos passos a decidir com o responsável (escala, organização local, embrião quando houver E8.0).

## E115 — Task 2 embrião: validação da interpolação E7.25 → E7.5 (← E8.0) com âncoras oficiais (2026-11-13)
**Hipótese:** a cadeia latente (interpolação de estados de grupo ou Transformer com γ = 1/3) supera copiar com escala por ≥ 3 no quadro oficial `T2:embryo:val_interp`.
**Desenho:** `docs/E115_T2_EMBRYO_INTERP.md` (escrito antes de rodar). Dados D016 (só alvo) e D020–D022. Painel de 498 genes (o oficial de validação; ordem dos dados = ordem do painel oficial, verificada contra `data/T2/panels/`). AE/K-means/Transformer treinados só com E6.75, E7.25 e E8.0; a = 1/3; `s_interp` = (rms E8.0 / rms E7.25)^a = **1,304** (real 1,359). Alvo = 583 células de E7.5 (5%, igual ao `truth_cells` oficial), referência = 1.330 de E7.25; predições de 1.167 células; seeds 42/43/44.
**Código:** `src/scripts/run_e115_t2_embryo_interp.py`, `tests/test_e115_t2_embryo.py` (Hydrogen; acréscimos opcionais em `_save_t2_h5ad`, `_build_pairs` e `build_temporal_transitions`, sem mudar o padrão). Revisado pelo agente principal sem correções. 17 testes da Task 2 passam.
**Comando:** `uv run --no-sync python -m src.scripts.run_e115_t2_embryo_interp --target-cells 583`.
**Resultados (âncoras oficiais; média ± dp):**
| braço | total | expressão | estados | forma/escala | org. local |
|---|---|---|---|---|---|
| B0 copiar E7.25 | 51,55 ± 0,77 | 48,94 | 52,05 | 51,70 | 53,48 |
| B1 copiar × s_interp | 54,76 ± 0,73 | 48,94 | 52,05 | 64,56 | 53,48 |
| I_state (interpolação latente) | 57,71 ± 0,17 | 49,75 | 54,74 | 70,05 | 56,28 |
| M_model (γ 1/3) | 56,34 ± 1,72 | 50,33 | 53,91 | 65,94 | 55,17 |
| M_model_g1 (γ 1) | 57,60 ± 0,50 | 52,68 | 55,78 | 65,19 | 56,76 |
| **MIX_cells** | **64,14 ± 0,75** | **64,75** | **68,09** | 63,65 | **60,10** |
| C teto | 98,74 ± 1,68 | 99,79 | 99,86 | 95,32 | 100,00 |
Brutas MIX vs I_state: `de_score` 0,246 vs −0,067; `de_direction` 0,541 vs 0,050; `mmd_u` 0,0415 vs 0,0703; `variogram` 0,0261 vs 0,0455.
**Critérios:** sanidade **passou** (B0 51,55); interpolação latente ≥ B1 + 3 **falhou por pouco** (I_state +2,95); regra de produção → **MIX_cells**.
**Leitura:** (1) misturar células reais dos estágios vizinhos bate por ~6,5 pontos tudo o que passa pelo latente. (2) Mesmo a interpolação exata de estados de grupo quase não melhora a expressão (49,75 vs 48,94): **o gargalo é o caminho latente → decoder**, que perde o sinal de expressão. Isso deve explicar também o ganho pequeno no coração (E114). (3) A posição herdada de E7.25 × escala dá melhor forma (70) que as nuvens canonicalizadas da mistura (63,65). (4) γ 1 supera γ 1/3 no Transformer: a mudança prevista por passo é pequena demais.
**Artefatos:** `outputs/t2/E115/`.
**Decisão:** produção do embrião com `MIX_cells` (E116). Próximo alvo de pesquisa: gerar expressão sem perder sinal no decoder (por exemplo, sorteio de células reais guiado pelo estado previsto) e combinar com a forma herdada.

## E116 — Task 2: arquivos candidatos de submissão (coração E12.5 e embrião E7.75) (2026-11-13, nada submetido)
**Desenho:** `docs/E116_T2_PRODUCTION.md`. Painéis oficiais baixados em `data/T2/panels/` (heart 500 = ordem dos dados; embryo test 497 = painel de 498 sem `AI646519`).
**Código:** `src/scripts/run_e116_t2_production.py` (`heart`, `embryo`), `tests/test_e116_t2_production.py` (Hydrogen). Desta vez o Antigravity teve um comando de shell negado no modo sem interface e não rodou nada nem relatou; o agente principal revisou o código (posição encadeada em 2 passos, painel, escala), rodou os testes (21 da Task 2 passam) e a produção.
**Comandos:** `uv run --no-sync python -m src.scripts.run_e116_t2_production embryo` (8 s) e `... heart` (249 s).
**Coração:** treino com os 5 estágios (4 transições; decoder com até 60.000 células do E10.5; checkpoint na época 210). `s_day` = rms(E10.5)/rms(E9.5) = 1,318.
| arquivo | receita | células | escala total | SHA-256 |
|---|---|---|---|---|
| `outputs/t2/E116/heart/heart_P1.h5ad` | 1 passo γ 1 a partir de E10.5 | 10.000 | 1,318 | `f183250e…dfd` |
| `outputs/t2/E116/heart/heart_P2.h5ad` | 2 passos γ 1 (E11.5 previsto 20.000) | 10.000 | 1,738 | `bfb57cec…36c` |
| `outputs/t2/E116/heart/heart_B.h5ad` | copiar E10.5 × escala (segurança) | 10.000 | 1,318 | `ca23aea2…217` |
**Embrião:**
| arquivo | receita | células | SHA-256 |
|---|---|---|---|
| `outputs/t2/E116/embryo/embryo_P1.h5ad` | MIX E7.5 + E8.0, a = 0,5 | 2.000 | `1a7a7c45…4a2` |
| `outputs/t2/E116/embryo/embryo_P2.h5ad` | MIX E7.25 + E8.0, a = 2/3 (mesmos estágios da validação E115) | 2.000 | `9f06d158…b51` |
**Verificação independente (agente principal):** os 5 arquivos têm genes = painel oficial exato e na ordem, `X` float32 finito ≥ 0, normalização CP10k (mediana 10.000), `obsm["spatial_3D"]` float32 n × 3 finito e número de células dentro dos limites (coração 1.000–34.641; embrião 1.000–5.000). Hashes completos em `outputs/t2/E116/manifest.json`.
**Recomendação (decisão do responsável):** embrião = P1 e P2 (as 2 submissões do quadro); coração = P1 (validado no E114: +2,2 sobre copiar) e P2 (aposta de rollout mais agressiva). `heart_B` fica de reserva, porque deve ficar perto de 50.
**Ressalvas:** não há validação do salto de 2 dias no coração; a escala do E12.5 é um palpite (o tamanho do tecido oscila entre estágios e o E12.5 pode ter outra dissecção, como na Task 1); o diagnóstico do `veckit` contra o E10.5 só confere carga e finitude, não é nota.


### E116 — resultado oficial (2026-11-13, informado pelo responsável)

Só 2 submissões de 1 arquivo cada na Task 2. Foi submetido `heart_P1.h5ad` no quadro do coração e `embryo_P1.h5ad` no do embrião. `heart_P2`, `heart_B` e `embryo_P2` ficaram sem uso.

| Quadro | Total | de_score | de_direction | mmd_u | variogram | d2_shape | occupancy_dice | scale_log_ratio | neighborhood_mmd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T2:heart:test_extrap` (E12.5) | **50,86** | 51,1 | 60,6 | 40,7 | 52,2 | 60,9 | 49,3 | 77,0 | 45,5 |
| `T2:embryo:test_interp` (E7.75) | **69,6** | 64,2 | 72,7 | 77,9 | 62,5 | 90,6 | 6,6 | 93,8 | 75,7 |

Leitura:
- **Embrião (69,6):** está acima do esperado pela validação (MIX 64,14 no E115). A mistura de células reais confirma-se como a receita certa para interpolação. O `occupancy_dice` muito baixo (6,6) é coerente com a validação: lá, a janela piso–teto é estreita (0,7047 a 0,7661) e o MIX ficou em 0,7012, já abaixo do piso. A métrica pouco discrimina, então a perda é provavelmente estrutural e não um erro de orientação.
- **Coração (50,86):** praticamente no nível de copiar o estágio anterior, como o +2,2 do E114 sugeria. O `mmd_u` (40,7) e a organização local (45,5) ficaram abaixo do piso, e a forma e a escala ajudaram. Isso é consistente com o gargalo do decoder (E115) e com a provável mudança de protocolo no E12.5.
- Decisão: as submissões da Task 2 estão esgotadas. Próxima pesquisa, se houver: decoder por recuperação de células reais guiada pelo estado previsto (E117).

## E117 — Task 2 coração v2: células reais do E10.5 reponderadas na direção prevista (entropy balancing sob restrição por voxel) (2026-11-13, nada submetido)
**Pedido (responsável):** analisar os últimos resultados e gerar mais uma versão para a Task 2 (Hydrogen desenvolve; agente principal corrige; Fable consultado).
**Diagnóstico que motivou (só leitura, 2026-11-13):**
- Protocolo oficial (https://virtualembryo.ai/challenge/data-protocol): MERFISH E8.25–E9.5 = porção do embrião com o tubo cardíaco; **E10.5 e E12.5 = coração dissecado inteiro, mesmo protocolo**. A transição de treino E9.5→E10.5 mistura troca de dissecção com desenvolvimento.
- Spearman entre deltas de pseudobulk de transições consecutivas: −0,12…+0,07; dentro do tipo celular (mesmo protocolo) ρ ≈ −0,3 em 20/21 tipos (efeito de lote por estágio). Genes/célula caem 71→61→52→35→30. Extrapolar mudança por gene não é confiável.
- No LB do `heart_P1` (50,86), a direção pontuou (dir 60,6), mas o MMD (40,7) e a vizinhança (45,5) ficaram abaixo do piso. `de_score`/`de_direction` dependem só da direção de `pb(pred) − pb(ref)`.
- Escala: com skill hiperbólico, a nota 77 implica razão real ≈ 1,24 ou ≈ 1,48; mantido 1,318. **Pendência:** o docstring de `size_fidelity` no `veckit` instalado lista RMS do coração E12.5 = 511,5 (estatística do estágio retido) e diz que `size_fidelity` é o que ranqueia; não usado, decisão do responsável.
- Embrião: hipótese de espelhamento na canonicalização do MIX refutada (dice igual com e sem espelho); embrião mantido.
**Desenho:** `docs/E117_T2_HEART_REWEIGHT.md` (com emenda do modo `sbal`). Expressão = linhas reais do pool; pesos `w_i = π_v · softmax_{i∈v}(x_i·θ)` (voxels 8³), θ por L-BFGS para a média = pb(pool) + α·δ; sorteio estratificado por voxel (forma preservada); posição real × s. Validação: pool E9.5, δ = média de pb(M_g1_sfit E114) − pb(E9.5), n 8.393, s_fit 1,047, âncoras oficiais `val_extrap`, seeds 42/43/44. Produção: pool E10.5, δ = pb(`heart_P1`) − pb(E10.5) (**informado pelo teste**: sabemos que essa direção deu dir 60,6), n 11.547, s 1,318, seed 42.
**Código:** `src/scripts/run_e117_t2_heart_reweight.py` e `tests/test_e117_t2_reweight.py` (Hydrogen; revisados sem bug); modo `sbal` (`voxel_balance_weights`) e rótulo do resumo acrescentados pelo agente principal a partir de um protótipo em scratch. 27 testes da Task 2 passam.
**Segunda opinião (Fable 5.2, só leitura):** desenho aceito como troca de risco informada pelo teste; α mínimo que preserve a direção; critério de escolha (adotado com cos ≥ 0,95).
**Comandos:** `uv run --no-sync python -m src.scripts.run_e117_t2_heart_reweight val`; `... prod --alpha 1 --mode sbal`.
**Resultados da validação (âncoras oficiais; média ± dp de 3 sorteios):**
| braço | total | expressão | estados | forma/escala | org. local | cos min |
|---|---|---|---|---|---|---|
| E114 copiar × s_fit | 49,79 | 48,55 | 47,73 | 51,76 | 51,10 | — |
| E114 modelo decoder γ1 × s_fit | 52,00 | 52,64 | 50,68 | 50,54 | 54,15 | — |
| copy_strat (α 0) | 50,14 ± 0,40 | 48,00 | 49,30 | 52,09 | 51,18 | — |
| bal_iid α1 / α2 | 51,85 / 52,21 | 52,26 / 53,09 | 51,79 / 52,83 | 49,25 / 47,93 | 54,10 / 54,98 | 0,98 / 0,99 |
| bal_strat α1 / α2 / α4 | 50,88 / 51,67 / 51,98 | 49,6 / 50,6 / 51,0 | 49,7 / 50,5 / 50,3 | 51,9 / 51,9 / 52,5 | 52,3 / 53,7 / 54,1 | 0,78 / 0,81 / 0,84 |
| sbal α0,5 | 52,05 ± 0,62 | 51,46 | 50,88 | 52,49 | 53,37 | 0,89 |
| **sbal α1 (escolhido)** | **52,77 ± 0,10** | 52,09 | 51,84 | 53,02 | 54,15 | 0,976 |
| sbal α2 | 53,62 ± 0,20 | 53,23 | 53,12 | 52,59 | 55,51 | 0,987 (ESS 10.756 < 3n) |
| sbal α4 | 53,77 ± 0,08 | 53,63 | 52,78 | 52,56 | 56,11 | 0,970 (ESS 451) |
**Critério:** menor α do `sbal` que cumpre cos ≥ 0,95, expressão ≥ M_g1 − 1, estados/local ≥ B1 − 1, forma ≥ B1 − 1,5, ESS ≥ 3n → **sbal α1**; aceitação (≥ B1 + 1,5 = 51,29) → **passou** (52,77). α2/α4 pontuam mais, mas falham o ESS (concentram o sorteio em poucas células).
**Leitura:** (1) células reais com a mesma direção do modelo empatam ou superam o decoder em todos os blocos fora da expressão; (2) o balanceamento global deforma a nuvem (forma 48–49), o sorteio por voxel com pesos globais perde direção (cos 0,8), e o balanceamento sob a restrição por voxel resolve os dois; (3) ganho sobre o decoder pequeno na validação (+0,77), mas a validação não reproduz o problema do teste (lá o decoder ficou abaixo do piso em MMD e vizinhança), que é onde a v2 deve ganhar.
**Produção:** `outputs/t2/E117/heart_v2_a1.h5ad` (11.547 × 500, SHA-256 `4ef434d8b7bd328373b626d6770b01afc8c24ea0ef754fea8080bd1c15dbdd11`; ESS 121.010; cos 0,973; ‖sh‖/‖δ‖ 0,95; rms 583,2) e controle `heart_v2_copy.h5ad` (SHA `e2b01917…b97d`). Verificação independente: painel oficial exato e na ordem, float32 finito ≥ 0, CP10k (mediana 10.000), `spatial_3D` float32 válido, sem nomes duplicados. Manifest em `outputs/t2/E117/manifest.json`.
**Decisão:** candidata v2 do coração = `heart_v2_a1`. Submissões da Task 2 esgotadas; uso a critério do responsável.

## E118 — Task 2 coração: posição no token do Transformer (2026-11-13, NEGATIVO)
**Pedido (responsável):** mesma cadeia que funcionou no E12.5 da Task 1, com o campo de posição no token, para o modelo prever também a movimentação.
**Desenho:** `docs/E118_T2_HEART_SPATIAL_TOKEN.md` (escrito antes de rodar, com ressalvas e critérios). Referencial canônico próprio por estágio (centróide, eixos principais, sinal pelo 3º momento, det = +1, RMS = 1); token do grupo + centróide (3) e desvio (3) canônicos; `SpatialGroupTransitionTransformer` (nova classe; saídas extras `spatial_center`, `spatial_dispersion`); perda `state_loss` + 1,0 × MSE espacial. Geração: `z' = ĉ_g + (z − c_g)·clip(ŝ_g/s_g, 0,5, 2)`. Protocolo do E114 (treino E8.25…E9.5, fonte E9.5, alvo E10.5, âncoras oficiais, seeds 42/43/44).
**Código:** `src/scripts/run_e118_t2_heart_spatial.py`, `tests/test_e118_t2_spatial.py`, classe nova em `nonlinear_pca.py` (Hydrogen; revisado pelo agente principal sem correções). 33 testes da Task 2 passam.
**Comando:** `uv run --no-sync python -m src.scripts.run_e118_t2_heart_spatial val`.
**Resultados (âncoras oficiais; média ± dp):**
| braço | total | expressão | estados | forma/escala | org. local |
|---|---|---|---|---|---|
| M_inherit (modelo espacial, posição herdada) | 51,00 ± 0,18 | 51,63 | 51,01 | 48,16 | 53,20 |
| M_spatial (centróide + dispersão) | 50,50 ± 0,68 | 51,63 | 51,01 | 52,74 | **46,60** |
| M_spatial_center (só centróide) | 51,46 ± 0,70 | 51,63 | 51,01 | 54,76 | 48,44 |
| R_spatial (E117 sbal α1 + posição prevista) | 50,14 ± 0,08 | 52,09 | 51,84 | 48,85 | 47,77 |
| ref.: E117 sbal α1 (posição real) | 52,77 | 52,09 | 51,84 | 53,02 | 54,15 |
| ref.: E114 M_g1_sfit | 52,00 | 52,64 | 50,68 | 50,54 | 54,15 |
Diagnóstico E9.5→E10.5 (32/32 grupos): MSE do centróide previsto 0,134 vs "não mover" 0,087; dispersão 0,0300 vs 0,0298.
**Critérios:** (1) posição prevista ajuda → **falhou** (Δ forma+local = −1,01); (2) movimento aprendido → **falhou** (prever erra mais que não mover). Produção não proposta.
**Leitura:** (1) o modelo não aprende o movimento: entre estágios sem registro, com dissecção diferente e só 3 transições, o deslocamento previsto é pior que ficar parado; (2) mover grupos rigidamente melhora a forma global (d2) mas quebra a vizinhança (células vizinhas de grupos diferentes se separam), e o saldo é negativo; (3) o termo espacial na perda também piorou a expressão do próprio modelo (M_inherit 51,00 vs 52,00 do E114, mesma geração), pois compete pelos mesmos pesos; (4) no E117, mover as células reais custa −2,6.
**Decisão:** ideia arquivada para a Task 2 com os dados atuais. Posição real/herdada continua sendo o melhor. Candidata do coração segue `outputs/t2/E117/heart_v2_a1.h5ad`.

## E119 — Task 2 coração: teto (oráculo) da mudança espacial por grupo, E9.5 → E10.5 (2026-11-13, NEGATIVO)
**Pergunta (responsável):** separar o modelo de expressão (como na Task 1) de um modelo espacial próprio (células antes/depois → delta dimensional). Antes de construir, medir o teto: aplicar o movimento **verdadeiro** de cada grupo (do E10.5 real) às células do E9.5.
**Desenho (declarado antes de rodar):** só inferência. Expressão fixa = células reais do E117 `sbal_a1` (validação, seeds 42/43/44); grupos = PCA 30 + K-means 32 ajustados em E9.5 + E10.5 (oráculo); centróide e desvio de cada grupo no referencial canônico próprio de cada estágio (função do E118). Braços: `inherit` (posição real × s_fit), `rigid_full`/`rigid_center` (translação por grupo, fórmula do E118, com o alvo verdadeiro), `warp_s0.01`/`warp_s0.1` (deformação thin-plate suave ajustada nos centróides, ponderada pelo tamanho do grupo), `warp_half` (metade do warp). Âncoras oficiais `val_extrap`. Critério: melhor warp ≥ `inherit` + 1,0.
**Código:** `src/scripts/run_e119_t2_spatial_oracle.py` (escrito pelo agente principal: script curto só de inferência, reaproveita funções do E118). Checagem: `inherit` = 52,67 reproduz o E117 `sbal_a1` (52,77; só gira a nuvem).
**Comando:** `uv run --no-sync python -m src.scripts.run_e119_t2_spatial_oracle` (1.701 s).
**Resultados (média ± dp; expressão e estados idênticos em todos: 52,09 / 51,84):**
| braço | total | forma/escala | org. local | d2 | ocupação |
|---|---|---|---|---|---|
| **inherit** | **52,67 ± 0,28** | 52,61 | 54,15 | 50,7 | 52,3 |
| rigid_full (oráculo) | 47,14 ± 0,15 | 36,59 | 48,03 | 16,9 | 42,7 |
| rigid_center (oráculo) | 49,07 ± 0,23 | 44,53 | 47,84 | 37,2 | 47,1 |
| warp_s0.01 (oráculo) | 45,60 ± 0,12 | 28,10 | 50,38 | 8,1 | 26,9 |
| warp_s0.1 (oráculo) | 44,74 ± 0,11 | 25,53 | 49,50 | 9,0 | 27,1 |
| warp_half (oráculo) | 44,10 ± 0,20 | 21,78 | 50,71 | 5,1 | 26,0 |
**Critério:** **falhou** (melhor warp −7,07 vs inherit).
**Leitura:** (1) mesmo com o movimento verdadeiro, mover piora tudo no espaço; o warp suave preserva melhor a vizinhança (50 vs 48 do rígido), mas destrói a forma. (2) O "movimento" de grupo entre referenciais canônicos não é movimento físico: os centróides se deslocam em média 0,52 raio RMS, e cada grupo (ou tipo celular) já ocupa quase o órgão inteiro (raio interno mediano 0,67–0,70 RMS). O deslocamento reflete recomposição e troca de dissecção, não migração. (3) Ressalva: E9.5→E10.5 inclui a troca de dissecção; E10.5→E12.5 (mesmo protocolo) poderia ter movimento mais físico, mas não há transição de mesmo protocolo para aprender.
**Decisão:** modelo espacial separado arquivado para a Task 2. A posição real × escala (E117) segue como a melhor realização espacial.

### E117 — resultado oficial (2026-11-13, informado pelo responsável)
2ª submissão do quadro `T2:heart:test_extrap`: `outputs/t2/E117/heart_v2_a1.h5ad` (SHA `4ef434d8…`). Skills: de_score 51,1 / de_direction 60,5 / mmd_u **38,6** / variogram 51,0 / d2_shape 63,5 / occupancy_dice 45,3 / scale 78,0 / neighborhood_mmd 44,9 (contra `heart_P1`: 51,1 / 60,6 / 40,7 / 52,2 / 60,9 / 49,3 / 77,0 / 45,5). Pela reconstrução dos pesos dos blocos, ≈ −0,6 em relação ao `heart_P1`; o coração fica com 50,86 (melhor das duas).
**Leitura:** (1) a hipótese do E117 (MMD abaixo do piso causado pelas células sintéticas do decoder) foi **refutada**: com células 100% reais do E10.5, o MMD ficou ainda mais baixo; quem afasta a distribuição do E12.5 é o deslocamento na direção prevista com amplitude cheia (α = 1 ≈ amplitude do `heart_P1`), embora a direção acerte o ranking de genes (dir 60,5). (2) A escolha de α na validação E9.5→E10.5 favoreceu amplitude; o teste pediu o contrário (o Fable havia recomendado α mínimo). É a terceira inversão validação → teste (γ na Task 1, E114, E117): com a troca de dissecção, a validação E9.5→E10.5 não é guia confiável para o E12.5. (3) A vizinhança abaixo do piso mesmo com posições reais indica que a reponderação altera a composição local de forma que o E12.5 não segue.
**Receita mais defensável, se houver outra chance:** células reais do E10.5, sorteio `sbal`, α pequeno (~0,1–0,2), o bastante para a direção superar o ruído de amostragem, com MMD/vizinhança perto do piso. Não gerada.

## E120 — Task 3: reprodução do piso/teto e decomposição composição × estado do delta KO − WT (2026-11-13, só diagnóstico)
**Pergunta (responsável):** refazer o piso (`wt_identity`) com o scorer oficial e medir quanto do delta pseudobulk KO − WT vem de mudança de composição versus mudança dentro do estado, antes de escolher uma abordagem para a Task 3 (alvo oculto: β-catenina KO E8.75).
**Código:** `src/scripts/run_e120_t3_floor_decomp.py` (escrito por subagente Sonnet, revisado pelo agente principal; removidas 2 linhas mortas) + `tests/test_e120_t3.py` (3 testes: identidade da decomposição, total 50/100 nas âncoras, pesos unitários). Métricas do pacote oficial instalado (`common.core_metrics`: de_score, de_direction, severity_slope, mmd_unbiased, variogram_score, skill). Total = pesos do site (DES 30, DCS 25, PSS 25 com |log β|, MMD 12, variograma 8).
**Dados:** D018/D019 (WT E8.75/E9.5), D023–D025 (KOs). Seed 0; PCA 30 + MiniBatchKMeans K = 32 ajustados em até 20 mil células WT + 20 mil KO; clusters compartilhados = ≥ 20 células em cada lado.
**Comando:** `uv run python -m src.scripts.run_e120_t3_floor_decomp --seed 0` (~5 min). Artefatos: `outputs/t3/E120/{results.json,summary.md,run.log}`.
**Parte A — piso/teto (âncoras publicadas Gata4: MMD 0,03141, variograma 0,032212):**
| verdade | MMD piso | variograma piso | total piso | DES teto | DCS teto |
|---|---|---|---|---|---|
| rep1 | 0,01839 | 0,022624 | 52,31 | 0,954 | 0,986 |
| **rep2** | **0,03149** | **0,032912** | **49,95** | 0,978 | 0,991 |
| rep1+rep2 | 0,02334 | 0,024872 | 51,43 | 0,905 | 0,991 |
O piso publicado é reproduzido com a **réplica 2** como verdade (provavelmente subamostrada: o teto publicado de DES, 0,870, é menor que o nosso com 46 mil células). Oráculo réplica → réplica: rep1→rep2 = 81,07 (DES 0,46, DCS 0,73); rep2→rep1 = 84,22. Ou seja, nem a outra réplica do mesmo KO passa de ~84.
**Parte B — decomposição (exata: comp + within + excl = dt; excl ≈ 0 nos dois quadros):**
| quadro | R² composição | R² dentro do estado | oráculo comp | oráculo within | oráculo ambos | piso |
|---|---|---|---|---|---|---|
| Gata4 E8.75 (rep1+rep2) | **0,72** | 0,56 | **80,38** | 71,49 | 93,74 | 51,43 |
| Mab21l2 E9.5 | 0,29 | **0,88** | 66,88 | **82,27** | 90,02 | 50,00 (âncoras locais) |
**Leitura:** (1) O peso relativo de composição × estado **não é estável entre KOs**: no Gata4 a composição domina, no Mab21l2 domina o deslocamento dentro do estado. (2) Boa parte do delta **não pode ser efeito do gene**: Mesp1-Cre só deleta no mesoderma, mas no Gata4 o cluster de tubo neural cai de 7,9% para 0,9%, mesênquima extraembrionário sobe 7×, mesoderma paraxial sobe 5× (o KO é um corte maior: 42–46 mil células contra 24,8 mil do WT, que é só a região cardíaca); e o deslocamento dentro do estado (‖μK − μW‖ ≈ 3–8) é da mesma ordem em tubo neural/ectoderma/crista neural e em cardiomiócitos, nos dois KOs. Isso indica um componente grande de **cobertura do corte + lote técnico** (lâminas diferentes, M164 vs M125), e não de biologia. (3) Hipótese decorrente (não testada): se o quadro oculto da β-catenina (E8.75, Mesp1-Cre, mesmo protocolo e possivelmente mesmo lote do Gata4) compartilhar esse componente, os KOs do Gata4 trazem informação sobre a parte não específica do delta, e o efeito específico fica restrito ao mesoderma. O site avisa que copiar o delta do KO de treino (Mab21l2, E9.5) erra a direção; copiar o do Gata4 (mesmo estágio) não foi avaliado pela organização no material lido.
**Decisão:** nenhuma ainda. Pendências com o responsável: (a) confirmar o opt-in P3 que libera o Gata4 para treino; (b) aprovar o próximo diagnóstico — quantificar o componente não específico (delta em linhagens não mesodérmicas, Gata4 rep1 vs rep2 vs Mab21l2) antes de qualquer modelo.

## E121 — Candidata E12.5 conservadora: receita E094 + freio 0,25 + dissecção por cota + corte 0,1 no sangue (2026-11-17, só inferência, nada submetido)
**Origem:** pedido do responsável depois da 2ª submissão (E110 γ2, LB 65,09 < 68,93). Voltar à receita conservadora do E094 e mudar só o freio, a dissecção e o corte do sangue. Para a dissecção, o responsável propôs seguir a tendência linear das classes oficiais (ao redor 38,1 → 30,2 → 21,2; ambíguos 30,9 → 23,4 → 14,7 entre E8.5 e E10.5). A reta dá ~4% de ao redor e ~0% de ambíguos no E12.5; foi escolhido o meio-termo com piso: **ao redor 6,5%, ambíguos 4,5%**.
**Desenho aprovado antes de rodar:** modelo seed 53 (checkpoint E077), γ 1,5/1,5, gate `all` **fator 0,25** (sem freio dentro do sangue), âncora no vizinho mais próximo (sem `--self-anchor`), E10.5 16.667 → E11.5 5.000 → E12.5 5.000, seed 42; kNN do E094; sorteio de 1.500 (seed 42) com **cota exata** de ao redor (98) e ambíguos (68), e o restante uniforme entre coração e sangue (sangue natural, sem peso); corte x<0,3 → 0, e x<0,1 → 0 nas células classificadas como sangue.
**Código:** `src/scripts/run_e121_conservative.py` (`quota_draw`, `cut`, fases `draw` e `proxy`; o proxy reusa o `phase_proxy` do E099 com `FACTORS=(0.5, 0.25)`, sangue natural, `BLOOD_CUT=0.1`); testes `tests/test_e121_quota.py` (3 passam). Branch `togs`, não commitado.
**Comandos:** `run_e075_rollout_e125 --output-dir outputs/population_transformer/E121/gen5000_f0.25 --seed 42 --model-seed 53 --n-cells 5000 --final-source-pool-cells 5000 --e115-cells 5000 --step1-pool-cells 16667 --load-checkpoint outputs/population_transformer/E077/e075_small_checkpoint_used.pt --step-gammas 1.5 1.5 --lineage-gate all --lineage-gate-factor 0.25 --composition-diag`; a mesma geração com `--lineage-gate-factor 0.5` em `E121/repro_f0.5`; `uv run --no-sync python -m src.scripts.run_e121_conservative --phase draw` e `--phase proxy`.
**Reprodutibilidade:** a geração com fator 0,5 é **bit a bit idêntica** ao `E086/gen5000` (diferença máxima 0), que é o pool do E094. Logo, a única diferença do pool para o do E094 é o freio.
**Comparação (classes pelo kNN do E094; hemoglobina = fração das globinas nas contagens):**
| arquivo | coração / sangue / ao redor / ambíguos | hemo ≥5% | sujas ≥5% fora do sangue | genes/célula | dominante p90 | menor não-zero |
|---|---|---|---|---|---|---|
| 1ª submissão (LB 68,93) | 46,1 / 3,6 / 27,7 / 22,6 | 35,6 | 32,0 | 3.231 | 0,142 | 0 |
| 2ª submissão E110 γ2 (LB 65,09) | 65,0 / 15,1 / 4,2 / 15,7 | 15,5 | 0,9 | 3.009 | 0,309 | 0,1 |
| E094 | 64,9 / 5,3 / 7,5 / 22,3 | 17,3 | 12,1 | 3.314 | 0,098 | 0,3 |
| pool E121 (5.000, sem corte) | 51,1 / 3,7 / 27,6 / 17,6 | 5,6 | 2,0 | 3.180 | 0,078 | 0 |
| **E121** | **82,7 / 6,3 / 6,5 / 4,5** | **7,2** | **1,0** | 3.416 | 0,100 | 0,1 |
**Ensaio E8.5 → E9.5 → E10.5** (harness do E099: sem dissecção, sangue natural, corte 0,3 / 0,1 no sangue, sorteios 42/43/44): fator 0,5 = 52,97 / 52,14 / 52,74 (média 52,62); fator 0,25 = 52,97 / 52,21 / 52,76 (média **52,65**). Diferença +0,03: o freio 0,25 não custa nada no ensaio. Limitação já conhecida: o E8.5 de partida tem 1,6% de sangue, então o ensaio quase não exercita o freio, e a cota de dissecção é específica do E12.5 e não é medida por ele.
**Leitura:** (1) o freio 0,25 corta a contaminação de globina fora do sangue de 12,1% (E094) para 1,0%, no nível da 2ª submissão, mas sem forçar sangue; (2) a remoção leva o sangue natural de 3,7% no pool para 6,3%; (3) o coração vai a 82,7%, o maior entre as candidatas, como consequência da cota de 11%; (4) com γ 1,5 o gene dominante p90 fica em 0,100, perto do E094 e longe do 0,309 da 2ª submissão; (5) nenhuma métrica local mede o E12.5, e não há submissões restantes.
**Artefatos (git-ignored):** `outputs/population_transformer/E121/` (`gen5000_f0.25/`, `repro_f0.5/`, `results_draw.json`, `proxy/proxy_results.json`, `logs/`). Candidata: `outputs/population_transformer/E121/e12_5_E121_conservative_1500.h5ad`, SHA-256 `138175ecb919b7b06d43df29c8e49a2a982158ca459d7168e8a979488f27602f`; contrato T1:test válido (1.500 × 32.285, float32, finita, não negativa, ordem dos genes igual).
**Decisão:** nenhuma; arquivo de referência para o responsável.

## E122 — Score local de 1 passo (E9.5 → E10.5) da 2ª submissão e da E121 + diagnóstico de composição dos arquivos E12.5 (2026-11-17, só inferência)
**Pergunta (responsável):** comparar, numa mesma página, a composição por grupo/tipo, os resíduos < 0,3 e os scores locais (1 passo e proxy 2) da 1ª submissão (E080), da 2ª (E110 γ2), da E121 e do arquivo de outro participante (`data/outros_participants/linear_balanced_OT2048_E12.5.h5ad`). Faltava o score de 1 passo da 2ª e da E121.
**Código:** `src/scripts/run_e122_onestep_scores.py` (régua do E109: metade A do placar E10.5, referência E9.5, `lb_scale`; modelo seed 53; seed 42). Pool E9.5 real 16.667 (seed 1042) → 5.000 geradas → sorteios 42/43/44 de 1.500 → corte 0,3 (0,1 no sangue, kNN E094). sub2 = γ 2, gate all 0,2, globinas do sangue 0,3, âncora própria; sangue natural e reponderado (máximo 13,2%: o pool tem 4% de sangue). E121 = γ 1,5, gate all 0,25, âncora no vizinho, sorteio uniforme (sem cota de dissecção: o gabarito tem tecido ao redor). Comando: `uv run --no-sync python -m src.scripts.run_e122_onestep_scores`.
**Controle:** sub1 1 passo = 58,62 (51,6 / 64,0 / 62,3 / 55,1), idêntico ao E109.
**Resultados (1 passo; total ± dp de 3 sorteios; DE / direção / MMD / variograma):**
| receita | 1 passo | proxy 2 (já medido) | LB E12.5 |
|---|---|---|---|
| 1ª submissão (E080) | 58,62 | 55,14 (E081) | 68,93 |
| 2ª submissão (E110 γ2), sangue natural 3,9% | 64,68 ± 0,47 (51,9 / 66,9 / 72,7 / 65,9) | 58,59 | — |
| 2ª submissão (E110 γ2), sangue 13,2% | 69,53 ± 0,14 (56,4 / 68,5 / 79,7 / 72,1) | 61,63 (15%) | 65,09 |
| E121, sangue natural 3,6% | 61,68 ± 0,38 (51,8 / 65,4 / 67,8 / 60,2) | 52,65 | — |
**Diagnóstico de composição (kNN E094; script em scratchpad, só leitura):** coração / sangue / ao redor / ambíguos e % de células com algum valor em (0; 0,3): 1ª 46,1 / 3,6 / 27,7 / 22,6, 90,7%; 2ª 65,0 / 15,1 / 4,2 / 15,7, 14,9% (corte em 0,1); E121 82,5 / 6,3 / 6,5 / 4,7, 6,3% (corte 0,1 no sangue); OT2048 44,4 / 17,5 / 21,3 / 16,8, 88,4%; E10.5 real 48,8 / 15,3 / 21,2 / 14,7, 0,7% (amostra de 2.000). OT2048 tem ~21% das células em tipos que só existem nos rótulos de E8.5/E9.5 (Endocardium 12,5%, OFT/RV-CM, Foregut etc.) e ~11% de cardiomiócitos.
**Leitura:** (1) nos dois ensaios a ordem é 2ª > E121 > 1ª (exceto proxy 2, em que E121 < 1ª), e o LB pôs a 1ª acima da 2ª; os ensaios de E10.5 seguem sem prever o E12.5 (agora também no de 1 passo). (2) A E121 fica entre a 1ª e a 2ª no ensaio de 1 passo (+3,1 sobre a 1ª), com γ 1,5 e sem aposta de sangue.
**Artefatos (git-ignored):** `outputs/population_transformer/E122/` (`results.json`, `run.log`). Página: https://claude.ai/artifact/7vmTUXL4aFwFJ9ZHGjBzzi
**Decisão:** nenhuma; diagnóstico para o responsável.

## E123 — Task 3: Δ_comum (efeito de experimento) vs Δ_específico (efeito do gene) (2026-11-19, só diagnóstico)
**Pergunta:** o delta KO − WT tem um componente comum, medido nas células onde o Mesp1-Cre não age, que seja reprodutível e transfira para o mesoderma e entre KOs? Desenho e critérios declarados antes: `docs/E123_T3_COMMON_DELTA.md`.
**Dados:** D018, D019, D023, D024, D025 (Gata4 liberado para treino pelo responsável em 2026-11-19; `DATA_POLICY` atualizado). Seed 0; PCA 30 + MiniBatchKMeans K = 32 conjunto; linhagem do cluster pelo rótulo majoritário do WT (≥ 50%).
**Código:** `src/scripts/run_e123_t3_common_delta.py` + `tests/test_e123_t3.py` (4 testes passam), escritos por subagente Sonnet e revisados pelo agente principal sem correções. Checagem extra de réplica por cluster: `outputs/t3/E123/e123b_replicate_check.py` (mesma clusterização).
**Comando:** `uv run --no-sync python -m src.scripts.run_e123_t3_common_delta --seed 0` (~3 min). Artefatos: `outputs/t3/E123/{results.json,summary.md,run.log}`.
**Resultados:**
| medida | valor | critério | leitura |
|---|---|---|---|
| Q1 cos(c_g1, c_g2) | **0,778** (nulo por permutação 0,113) | ≥ 0,7 | **passou**: o Δ_comum se repete entre réplicas |
| Q2 FE de c_g nos clusters `meso_card` | **0,06** (R² −0,77) | R² ≥ 0,3 | **falhou**: o vetor comum global não explica o desvio dentro do mesoderma |
| Q3 cos(c_g, c_mab) | **−0,04** | ≥ 0,5 genérico | **próprio da série**: Gata4 e Mab21l2 não compartilham o Δ_comum |
| cos(Δ_total pseudobulk, c) | Gata4 **0,80**; Mab21l2 0,73 | — | no pseudobulk (80% da nota), o delta total está alinhado com o componente medido fora do mesoderma |
| Q4 ‖d_k‖ médio | Gata4: meso_card 6,66, nao_meso 6,29 | — | o desvio dentro do estado tem a mesma ordem onde o gene não pode agir |
| réplica por cluster: cos(d_k rep1, d_k rep2), mediana | meso_card 0,91; nao_meso 0,76; excl 0,85 | — | os desvios por cluster são reprodutíveis, mas cada cluster tem sua direção |
Composição (Q5): `nao_meso` cai de 25,9% (WT) para 21,4%/12,7% (rep1/rep2); 42% das células WT ficam em clusters `excl` (rótulo Unknown ou sem maioria). Espacial (Q6): RMS WT 217 vs KOs 284/300.
**Leitura:** (1) existe um efeito de experimento grande e reprodutível na série do Gata4, mas ele **depende do estado celular** (não é um vetor único por gene) e **não se repete no Mab21l2** (outra lâmina/estágio), coerente com o aviso do site de que copiar o delta do KO de treino erra a direção. (2) Como ‖d_k‖ fora do mesoderma ≈ ‖d_k‖ dentro, o efeito específico do Gata4 é, no máximo, uma fração modesta do desvio (se ortogonal, ≈ √(6,66² − 6,29²) ≈ 2,2, ~11% da energia); hipótese, não medida diretamente. (3) A transferência para a β-catenina depende de ela pertencer à mesma série (Mesp1-Cre, E8.75, 2 réplicas, como o Gata4); não verificável com os dados locais.
**Decisão:** o Δ_comum entra na cadeia **por estado celular** (aprendido com o Gata4 pelo Transformer por grupo, ou por um modelo de "ganho por gene" dependente da expressão), e não como vetor global. O Mab21l2 não deve dominar o treino do Δ_comum. Próximo passo proposto ao responsável: E124 (modelo de efeito de experimento ajustado fora do mesoderma e testado dentro) + baselines.

## E124 — Task 3: baselines por componente do Δ no quadro local do Gata4 (2026-11-19, sem rede neural)
**Pergunta:** quanto da nota rende cada parte do Δ (composição/recorte, viés dentro do estado, efeito do gene) num cenário que imita o teste: mesma série, efeito do gene desconhecido. Desenho, critérios e emenda: `docs/E124_T3_BASELINES.md`.
**Dados:** fonte = Gata4 rep1 (D024); gabarito = rep2 (D025); WT = D018. Clusterização sem a rep2 (PCA 30 + K-means 32, seed 0); n = 7.000; sorteios 42/43/44; métricas e pesos oficiais com âncoras publicadas do Gata4.
**Código:** `src/scripts/run_e124_t3_baselines.py` + `tests/test_e124_t3.py` (4 testes passam), escritos por Sonnet e revisados pelo agente principal. Na revisão achei um erro do **desenho**: λ = 1 não regulariza com pesos em contagem de células. Rodei também a emenda `--lam 1300`, declarada antes da rodada completa.
**Comandos:** `uv run --no-sync python -m src.scripts.run_e124_t3_baselines --seed 0` e `... --lam 1300 --out-dir outputs/t3/E124_lam1300`.
**Resultados (total, média ± dp de 3 sorteios):**
| braço | o que é | total | DES | DCS | PSS | MMD | var. (skills) |
|---|---|---|---|---|---|---|---|
| B0 | 7.000 células WT | 46,26 ± 4,00 | 0,36 | 0,50 | 0,54 | 0,48 | 0,50 |
| B1 | cópia da rep1 (mesmo gene e série) | **81,09 ± 0,72** | 0,67 | 0,82 | 0,95 | 0,80 | 0,87 |
| B3c | só composição da rep1 | **71,85 ± 0,57** | 0,64 | 0,72 | 0,86 | 0,67 | 0,69 |
| B3w | só desvio por cluster da rep1 | 63,67 ± 0,95 | 0,54 | 0,68 | 0,83 | 0,56 | 0,36 |
| B3 | composição + desvio da rep1 | 74,83 ± 0,22 | 0,65 | 0,81 | 0,91 | 0,73 | 0,47 |
| B2 (λ 1300) | cenário β-catenina: nada do Gata4 dentro do mesoderma, exceto a massa total | 67,54 ± 0,11 | 0,58 | 0,66 | 0,88 | 0,65 | 0,48 |
| B2c | B2 com vetor comum global | 66,44 ± 0,28 | 0,54 | 0,68 | 0,87 | 0,65 | 0,46 |
| B2x (λ 1300) | B2 com ganho ajustado também nos clusters `excl` | **69,66 ± 0,38** | 0,60 | 0,72 | 0,89 | 0,66 | 0,46 |
Com λ = 1 (desenho original): B2 67,24, B2x 69,53. FE do modelo de ganho no `meso_card`: λ 1 → −0,99; **λ 1300 → 0,35** (vetor global c: 0,26).
**Critérios:**
- **Sanidade B0 ∈ [48, 52]: falhou** (46,26 ± 4). Causa: 7.000 células sorteadas do WT não são idênticas ao WT completo. O ruído de amostragem gera um "delta" aleatório que o placar pune (DES −0,71); o piso oficial com o WT inteiro é 49,95 (E120). Isso não afeta a comparação entre braços, mas **alerta para a produção**: ruído de amostragem no pseudobulk custa pontos.
- B2 ≥ B0 + 10: **passou** (também contra o piso oficial 49,95).
- B2 ≥ B1 − 15 (66,09): **passou** (67,54; B2x 69,66).
- Modelo de ganho ajuda (B2 > B2c e FE > 0,06): **passou** com λ 1300 (escolhido pelo FE, conforme a emenda).
**Leitura:** (1) a **composição** (quais tipos celulares e em que proporção) é a parte que mais rende: sozinha dá 71,9. O desvio dentro do estado, somado a células reais, piora o variograma (skill 0,36–0,48), embora ajude a direção. (2) Sem usar nada do Gata4 dentro do mesoderma, chega-se a ~70 (B2x); o efeito específico do Gata4 vale, no máximo, ~11 pontos (B1 − B2x). (3) Somar o desvio médio do cluster a cada célula desloca toda a nuvem e estraga a estrutura de correlação entre genes (variograma). Uma versão com ganho γ < 1 ou com sorteio de células reais da fonte deve ser testada.
**Decisão:** B2x (λ 1300) é o baseline do cenário "mesma série" que o Transformer (E125) tem de superar. O B3c mostra que a cabeça de **composição** do Transformer é a mais importante.

## E125 — Task 3: cadeia da Task 1 (PCA + K-means + Transformer condicionado + decodificador por células reais + máscara) no quadro local do Gata4 (2026-11-19)
**Pergunta:** a cadeia da Task 1 adaptada para WT → KO supera as regras do E124 (cenário β-catenina B2x = 69,66)? Desenho e critérios: `docs/E125_T3_TRANSFORMER.md`.
**Desenho:**
- StandardScaler + PCA 30 + K-means 32, ajustados sem a rep2.
- `ConditionedGroupTransitionTransformer` (nova classe em `nonlinear_pca.py`; embedding de condição somado aos tokens; arquitetura small, AdamW lr 1e-3, dropout 0,05, 250 épocas, paciência 25).
- Pares de bags de 2.048 células: WT875 → rep1 (condição 1), WT95 → Mab21l2 (condição 2), identidades (condição 0).
- Decodificador: células reais do WT + γ·Δgene por grupo; grupos só do KO vêm da rep1.
- T_mask: nos grupos do mesoderma, proporção relativa do WT e desvio do modelo de ganho do E124 (λ 1300).
- γ* escolhido pela perda latente na validação interna (WT875 → rep1). Model seeds 53/54/55; sorteio 42; n = 7.000.
**Código:** `src/scripts/run_e125_t3_transformer.py`, `tests/test_e125_t3.py` (12 testes T3 passam), escritos por Sonnet e revisados pelo agente principal sem correções.
**Comando:** `uv run --no-sync python -m src.scripts.run_e125_t3_transformer --seed 0` (473 s).
**Resultados (média ± dp em 3 model seeds; gabarito = rep2):**
| braço | total | DES | DCS | PSS | MMD | var. (skills) |
|---|---|---|---|---|---|---|
| T_comp | 72,27 ± 2,29 | 0,65 | 0,73 | 0,85 | 0,66 | 0,68 |
| T_full γ 0,25 / 0,5 / 1 | 73,78 / 75,04 / **76,47 ± 2,11** | 0,70 | 0,81 | 0,89 | 0,71 | 0,52 |
| **T_mask (cenário β-catenina)** | **75,12 ± 0,91** | 0,68 | 0,81 | 0,89 | 0,67 | 0,51 |
| T_comp_noMab | 71,63 ± 1,48 | 0,66 | 0,72 | 0,84 | 0,64 | 0,68 |
| T_mask_noMab | 74,50 ± 0,59 | 0,68 | 0,80 | 0,88 | 0,67 | 0,51 |
Por seed: γ* = 1,0 em todos os modelos (borda da grade); melhor época = 249 de 250 em todos (**não convergiu**). Composição prevista do `meso_card`: 0,250 (WT 0,325; rep1 0,218; rep2 0,265, só diagnóstico).
**Critérios:**
- T_mask ≥ 70,66: **atendido** (75,12; +5,5 sobre B2x e acima até de B3 = 74,83).
- T_comp ≥ 70,85: **atendido** (72,27).
- Mab ajuda: **não** (+0,62 < 1 dp).
- Estabilidade dp ≤ 1,5: **não** para T_comp (2,29); T_mask atende (0,91).
**Leitura:**
1. A cadeia supera as regras por margem clara no cenário β-catenina. A máscara reduz a variância entre seeds (0,9 contra 2,1–2,3).
2. Parte do ganho sobre B2x pode vir de o modelo **encolher a composição em direção ao WT**: p̂ meso_card 0,250 fica entre rep1 e WT e, por acaso, mais perto da rep2. Com o treino ainda não convergido, esse encolhimento pode ser em parte sub-ajuste, não generalização.
3. γ* = 1 na borda e época 249/250 pedem estender a grade e as épocas, com escolha pela validação interna e não pela rep2.
4. O Mab21l2 não ajuda de forma significativa; manter com peso baixo ou retirar.
5. T_full γ 1 (76,47) usa o efeito do próprio Gata4 no mesoderma e não se aplica à β-catenina.
**Decisão:** T_mask é a base da candidata "mesma série". Próximo (a aprovar): convergência (épocas por validação), grade γ ∈ {1; 1,25; 1,5} pela validação interna, ensemble das 3 seeds, controle do ruído de amostragem e a candidata "série desconhecida" com prior de literatura.

## E126 — Task 3: ajuste por validação interna e arquivos candidatos A ("mesma série") e B ("série desconhecida") (2026-11-19, nada submetido)
**Desenho:** `docs/E126_T3_TUNING_PRODUCTION.md` (com resultado da Parte 1 e emenda). Prior de literatura: `docs/E126_bcatenin_prior.json` (12 genes do painel, citações; central: Klaus et al. 2007 PNAS, doi:10.1073/pnas.0703113104, mesmo Cre/alelo/estágio). Painel oficial T3 baixado (D026; idêntico à ordem dos dados).
**Código:** `src/scripts/run_e126_t3_production.py` (`val`/`prod`, `--recipe {e126,e125}`) + `tests/test_e126_t3.py`; parâmetros opcionais `patience`/`gammas` em `run_e125_t3_transformer.py` (padrão inalterado). Escrito por Sonnet, revisado pelo agente principal. 18 testes T3 passam.
**Comandos:** `... val --seed 0`; `... val --seed 0 --recipe e125`; `... prod --seed 0 --recipe e125 --gamma 1.0 --prior docs/E126_bcatenin_prior.json`.
**Validação (gabarito rep2; n 7.400; ensemble das seeds 53/54/55):**
| receita | T_mask_ens | com reposição | seeds 53/54/55 | T_cmask_ens (composição de B) | γ* | melhor época |
|---|---|---|---|---|---|---|
| e126 (sem Mab, até 1.000 épocas, grade γ 1–1,5) | 72,19 (**falhou** ≥ 74,12) | 70,37 | 71,91 / 71,30 / 72,02 | 65,13 | 1,0 | 985–999 |
| **e125** (com Mab, 250 épocas) + ensemble + sem reposição | **75,54 (passou)** | 75,75 | 76,81 / 73,90 / 76,11 | 68,68 | 1,0 | 249 |
**Leitura:**
1. Treinar até convergir piora: o modelo copia a composição da rep1 e perde o encolhimento em direção ao WT. O ponto bom de 250 épocas é empírico; não há garantia de que transfira.
2. O ganho do sorteio sem reposição (+1,8 na receita e126) **não se repete** na e125 (−0,2). Fica neutro.
3. O ensemble fica perto da média das seeds (75,54 contra 75,61), com menos risco que uma seed isolada. A seed 53 é a melhor individual (76,81), mas não foi escolhida, pois isso seria escolher pela rep2.
**Produção (receita e125, treino com rep1 + rep2, γ 1, n 7.400):**
| arquivo | receita | SHA-256 |
|---|---|---|
| `outputs/t3/E126/prod_e125/t3_bcatenin_A.h5ad` | ensemble + máscara + desvio γ 1 fora do mesoderma + ganho no mesoderma | `940f61c6…3e07a` |
| `outputs/t3/E126/prod_e125/t3_bcatenin_B.h5ad` | composição com máscara + multiplicadores de literatura no mesoderma, sem desvio de viés | `16ce0d1c…14b614` |
**Verificação independente:** 7.400 × 500, genes = painel oficial na ordem, `float32` finito ≥ 0, `spatial_3D` `float32` (7.400, 3) finito, `obs_names` únicos; `veckit.score(T3)` carrega os dois.
**Problemas encontrados (abertos):**
- (a) A **não está em CP10k**: a mediana de `sum(expm1(X))` é 7.871, contra 10.000 nos dados reais (o desvio somado em log + corte em 0 quebra a normalização). A validação usou a mesma construção, então os 75,54 já incluem esse efeito, mas o site exige `.X` log-normalizado. Proposta: testar na validação a variante renormalizada antes de decidir.
- (b) Em B, o efeito do prior é **pequeno demais** no pseudobulk e foi engolido pela composição: Isl1 +0,019 e Bmp4 +0,074 em relação ao WT, contra o esperado (DOWN). O prior só age nas células `meso_card`/`meso_outro`; muitas células do mesoderma faríngeo/SHF estão em clusters `excl` (49% das células). Proposta: aplicar também em `excl` e revisar os fatores.
**Decisão:** A é candidata validada (sujeita a (a)); B precisa de revisão (b) antes de ser submissível. Nada submetido.

### E126 — emenda 2: CP10k da A e prior da B (2026-11-19)
**Comandos:** `... val --seed 0 --recipe e125 --tag renorm`; `... prod --seed 0 --recipe e125 --gamma 1.0 --renorm-a --renorm-b --prior-lineages meso_card,meso_outro,excl --prior docs/E126_bcatenin_prior.json --tag v2` (prior revisado: Isl1/Bmp4 fold 0,25).
**A renormalizada (validação, gabarito rep2):** T_mask_ens 75,54 (cp10k mediana 7.899) contra T_mask_ens_renorm **72,36** (10.000). Critério (≥ 75,04): **não atendido** → A fica **sem renormalizar** (`outputs/t3/E126/prod_e125/t3_bcatenin_A.h5ad`, SHA `940f61c6…3e07a`). O formato desse arquivo foi aprovado na checagem do site. Leitura: a queda de biblioteca gerada pelo desvio em log faz parte do que a validação premiou. Risco: a especificação pede `.X` log-normalizado e não diz "soma 10.000", e o validador aceitou.
**B v2** (`outputs/t3/E126/prod_e125_v2/t3_bcatenin_B.h5ad`, SHA `3feb65f566ad67e725c88a85edd4305f3114147b070384e09044de1ccd97bd12`, CP10k exato).
- Sanidade obrigatória: Isl1 −0,053 e Bmp4 −0,149 no pseudobulk em relação ao WT → **passou** (antes: +0,019 / +0,074).
- Ainda discordam do prior (todos inferidos, fold 0,75): Wnt2, Msx2, Pitx2, Tbx3, Dkk1. Concordam: Bmp2, Hand1, Hey2, Tbx2, Tgfb2.
- A parte de composição de B rende 68,68 no cenário "mesma série" (T_cmask_ens); a parte de genes não é validável.
**Candidatas finais (a decidir pelo responsável):** A = `prod_e125/t3_bcatenin_A.h5ad` (mesma série; validada 75,54); B = `prod_e125_v2/t3_bcatenin_B.h5ad` (série desconhecida; composição + prior). Os arquivos `prod_e125/t3_bcatenin_B.h5ad` (prior fraco) e `prod_e125_v2/t3_bcatenin_A.h5ad` (A renormalizada) ficam descartados.

### E126 — resultado oficial da candidata A (2026-11-19, informado pelo responsável)
`T3:bcatenin`, arquivo `outputs/t3/E126/prod_e125/t3_bcatenin_A.h5ad` (SHA `940f61c6…3e07a`): **total 52,56**. Skills: de_score 54,1; de_direction 60,2; severity_slope 50,0 (piso); mmd_u **37,7 (abaixo do piso)**; variograma 53,1. Resta 1 submissão.
**Leitura:**
1. A validação local (75,54) superestimou muito. Ela usava a réplica 2 do **mesmo gene**; para a β-catenina, a aposta "mesma série" rendeu só +2,6 sobre o piso.
2. A direção é positiva (60), mas fraca. O tamanho da mudança fica no piso (inclinação sem relação ou invertida).
3. A distribuição fica mais longe da verdade que o próprio WT (MMD 37,7). Ou seja, o deslocamento/composição herdado do Gata4 afasta a nuvem da β-catenina.
**Diagnóstico local A × B (sem gabarito):** cos(Δ_A, Δ_B) 0,84 (Spearman 0,79); cos com o Δ do Gata4: A 0,79 e B 0,56; ‖Δ‖ A 4,11, B 2,85, Gata4 5,77; MMD até o WT: A 0,0174, B 0,0064 (WT subamostrado: −0,0002). B fica bem mais perto do WT e menos parecida com o Gata4, mantendo boa parte da direção de A.

### E126 — resultado oficial da candidata B (2026-11-19, informado pelo responsável)
`T3:bcatenin`, arquivo `outputs/t3/E126/prod_e125_v2/t3_bcatenin_B.h5ad` (SHA `3feb65f5…bd12`): **total 54,02**. Skills: de_score 55,6; de_direction 60,8; severity_slope 50,0 (piso); mmd_u 48,7; variograma 47,5.
**Comparação A → B:** +1,46 no total. MMD 37,7 → 48,7 (+11,0, ≈ +1,3 no total), como previsto pela distância menor até o WT. Direção e DES ficam iguais ou um pouco melhores (60,2 → 60,8; 54,1 → 55,6). O variograma cai (53,1 → 47,5). A severidade fica no piso nas duas.
**Resultado final da Task 3 (melhor de 2):** **54,02** (B). Submissões da Task 3 esgotadas.
**Lições:**
1. Validar com a outra réplica do mesmo gene mede "mesma série + mesmo gene" e superestimou a A em ~23 pontos. Para um gene novo, o único teste honesto seria outro gene da mesma série, que não existia.
2. O componente específico da série do Gata4 não transfere para a β-catenina. A parte que transferiu (direção ≈ 60) é comum a A e B: composição/recorte e máscara.
3. A severidade ficou no piso nas duas: o tamanho da mudança por gene não acompanha o real nos genes DE da verdade.

## E127 — Candidatas E12.5 pontuadas contra a 1ª submissão como gabarito (2026-11-24, só inferência)
**Pedido do responsável:** usar o arquivo da 1ª submissão (E080, LB 68,93) como pseudo-gabarito e pontuar E094, E110 γ2 (2ª submissão, LB 65,09) e E121.
**Desenho:** verdade = as 1.500 células de `E080/prod_g1_g1_p15_none/e12_5_rollout_small_zero_0_1500.h5ad` (sem split_half); referência do DE = E10.5 real, subamostra 10% seed 0 (2.498 células); métricas oficiais do veckit (de_score, de_direction, mmd_unbiased seed 0, variogram seed 0). As âncoras do T1:test não são conhecidas, então a escala 0–100 usa as do T1:val e é **só aproximada** (copy_last dá 62,8 aqui, não 50). Sanidade: a própria 1ª submissão (teto) e copy_last (1.500 células E10.5, seed 0).
**Código/comando:** `src/scripts/run_e127_pseudo_truth.py`; `uv run --no-sync python -m src.scripts.run_e127_pseudo_truth` (~2 min). Resultados: `outputs/population_transformer/E127/results.json`.

| braço | de_score | de_direction | mmd_u ↓ | variograma ↓ | total (escala val) |
|---|---|---|---|---|---|
| 1ª sub vs ela mesma (teto) | 0,992 | 1,000 | −0,0008 | 0 | 100,0 |
| copy_last E10.5 | −0,260 | 0,018 | 0,0340 | 0,00086 | 62,83 |
| **E094** | **0,717** | **0,579** | **0,0200** | 0,00124 | **82,87** |
| E121 | 0,638 | 0,508 | 0,0320 | 0,00166 | 76,11 |
| E110 γ2 (2ª sub) | 0,630 | 0,447 | 0,0441 | 0,00378 | 68,93 |

**Leitura:** (1) a ordem é E094 > E121 > E110 γ2 em todas as 4 métricas; (2) E110 γ2 é a mais distante da 1ª submissão e tem MMD e variograma piores que copy_last, coerente com o LB real (a 2ª ficou −3,84 abaixo da 1ª, sobretudo no variograma); (3) a pseudo-verdade é uma previsão, não o E12.5 real: isto mede **semelhança com a 1ª submissão**, não qualidade. Só sugere que, se a 1ª acertou por estar perto do real, E094 seria a mais próxima dela.
**Decisão:** nenhuma; Task 1 sem submissões restantes. Diagnóstico post-mortem.
**Resultado oficial da E094 (2026-11-24, informado pelo responsável):** submetida pela conta do professor do responsável (com permissão dele), não pela conta da equipe. **LB T1:test 70,66** (DE 64,9 / direção 74,2 / MMD 74,7 / variograma 67,3; posição 253/368 naquele quadro), contra 68,93 da 1ª submissão: +1,73. Contribuições (peso × Δ): DE −0,23, direção +0,18, MMD **+2,01**, variograma −0,24. O ganho vem quase todo do MMD, a métrica mais sensível à composição. A E094 difere da 1ª sobretudo pela dissecção (ao redor 27,7% → 7,5%), o que apoia a hipótese do protocolo do E12.5 (só coração) quando ela vem sem os exageros da E110 (γ2, variograma 55,4). A ordem do E127 (E094 > E110 γ2) se confirmou no LB.

## E128 — Pseudo-gabarito E12.5 ajustado às notas do LB (2026-11-24, só diagnóstico post-mortem)
**Pedido do responsável:** montar um E12.5 "provável" cujo placar reproduza as notas reais do LB T1:test, para pontuar outras submissões sem gabarito.
**Fatos estruturais usados:** o gabarito do T1:test deve ter 638 células (no índice oficial `min_cells = min(1000, truth_cells)`; T1:test pede 638), então o modelo usa N = 1.276 (subamostra 10%) com `split_half(1276, 0)`: verdade = metade A, teto = metade B; piso = copy_last = a própria referência E10.5 subamostrada (2.498 células), receita que reproduz as 6 âncoras do T1:val. Logo o placar é função só do gabarito, sem parâmetro livre.
**Alvos (skill LB, DE/dir/MMD/vario):** E080 65,8/73,5/68,0/68,5 (68,93); E110 γ2 61,9/71,2/69,1/55,4 (65,09); E094 64,9/74,2/74,7/67,3 (70,66); daniel (participante daniel0, D027) 67,3/68,0/69,9/64,6 (67,72, informado pelo responsável). bahia (Foo_fighters_04) sem nota: número cego. API pública `api.virtualembryo.ai/challenge/leaderboard?task=T1` só devolve o top 200 da trilha human (corte 69,12); cópias em `outputs/population_transformer/E128/lb_T1_test_*_2026-11-24.json`.
**Código:** `src/approaches/pseudo_truth/fast_score.py` (placar com cache, bit-idêntico ao veckit; MWU **não** é inerte: no T1:val tira 1 gene e muda o teto de DE 0,8507 → 0,8464, por isso a reavaliação final usa `exact_de=True`), `fit.py` (sep-CMA-ES em numpy, mapa pesos → células com números aleatórios comuns), `src/scripts/run_e128_verify_fast_score.py`, `run_e128_pseudo_truth_fit.py` (reservatório 65.325 células, piloto), `run_e128_source_fit.py`, `run_e128_real_fit.py`; testes `tests/test_e128_{fast_score,fit,real_fit}.py` (10 passam). Código por Sonnet, revisado pelo agente principal. Commit base `e2b93b9` + árvore não versionada. Seed 0 em tudo.
**Etapas e resultados (total previsto vs real):**
1. *Piloto por cluster (K=64, células reais + previsões, início no perfil E10.5, 300 aval.):* perda 1.852, todas as 12 notas 3–19 abaixo do alvo. NEGATIVO.
2. *Pesos por fonte (8 fontes, previsões permitidas no gabarito, 200 aval.):* perda 250 com 3 alvos; leave-one-out E080 −8,4, E094 −1,1, E110 +8,6. Cego daniel (antes de saber a nota; meu palpite registrado era "a nota é do bahia", errado): ~49–50 vs real 67,72. Causa: arquivos com células no gabarito ganham nota inflada (bahia 85–90). NEGATIVO.
3. *Só células reais E8.5/E9.5/E10.5 (regra do responsável), composição K=48 + deslocamento por gene δ = Σ a_j·(pb(arquivo j) − pb(ref)) aplicado como c·exp(δ) e renormalização CP10k (zeros preservados); base = arquivos-alvo; 500 aval.; 5 buscas:*

| busca | perda | E080 | E110 | E094 | daniel | bahia (cego) |
|---|---|---|---|---|---|---|
| real | — | 68,93 | 65,09 | 70,66 | 67,72 | ? |
| 4 alvos | 332 | 63,33 | 62,94 | 70,68 | 64,32 | 49,87 |
| sem E080 | 145 | **61,75** (−7,2) | 63,66 | 69,80 | 65,96 | 52,09 |
| sem E110 | 270 | 64,15 | **63,92** (−1,2) | 69,66 | 65,05 | 52,85 |
| sem E094 | 292 | 64,60 | 62,85 | **71,28** (+0,6) | 65,02 | 50,22 |
| sem daniel | 206 | 66,02 | 66,80 | 70,83 | **48,94** (−18,8) | 51,31 |

Gabaritos: ~80% E10.5, ~16% E9.5, ~5% E8.5. Coeficientes a: E080 1,5–2,5, E094 1,0–2,5, daniel ~2, E110 ≈ −0,5 a 0,3.
**Leitura:** (1) critério declarado (leave-one-out < ~2 pontos) **não atendido**: passa para E094 e E110, falha para E080 (−7,2) e daniel (−18,8). (2) A E080 fica sempre subestimada (DE ~58 vs 65,8; MMD ~59 vs 68). (3) O daniel só pontua quando a própria direção de mudança está na base: o E12.5 real tem um componente de mudança que as nossas 3 submissões não cobrem e o daniel cobre. (4) Com os 4 alvos a ordem E094 > daniel > E080 ≈ E110 sai quase certa; o bahia fica perto de 50 em todas as buscas (palpite, não validado).
**Artefatos (git-ignored):** `outputs/population_transformer/E128/{pool,pilot,source_fit_*,real_fit_*,logs}/`, `verify_fast_score.json`.
**Decisão:** nenhuma submissão possível; ferramenta não validada para pontuar arquivos fora do ajuste. Próximo passo possível, a decidir pelo responsável: deslocamento com base independente dos arquivos (ex.: tendência real E8.5→E9.5→E10.5 + componentes por grupo), para que a validação leave-one-out seja honesta também para direções novas.
**Diagnóstico E128 (direções, scratch `diag_dir.py`/`diag_genes.py`):** correlação parcial de postos (controle pb(ref), como `de_direction`) entre os deltas pb(arquivo) − pb(ref): E080/E110/E094 entre si 0,45–0,62; com daniel só 0,10–0,21; com bahia 0,26–0,31. Pelas notas (piso 0, skill hiperbólico), a correlação da verdade com cada arquivo é ≈ teto × (2 − 1/skill): E094 0,65·c, E080 0,64·c, E110 0,60·c, daniel 0,53·c (c = teto split-half, ~0,8). Logo a mudança real tem uma componente grande que só o daniel cobre. Genes dessa componente (daniel − média das nossas): **caem** hemoglobinas embrionárias (Hbb-y −2,4, Hba-x −2,3, Hba-a1, Hbb-bh1), proliferação/cromatina (Ccnd2, Hmgb1, H3f3b, Dek, Ptma, Top2a), Vcan, Camk1d, Fbn2, Sox4, Nfia; **sobem** Meg3/Rian/Airn, Nrxn3, Apoe, Slc1a3, Mdk, alguns Rpl/Rps. Leitura em termos de dados: o daniel prevê um tecido mais maduro (menos divisão, sem sangue primitivo), enquanto as nossas inflavam globinas e Ccnd2. Genes/célula (mediana): E080 3.231, E094 3.313, daniel 2.664, bahia 2.620; E8.5 4.150, E9.5 4.217, E10.5 3.068.
**Nota do bahia (Foo_fighters_04), informada pelo responsável em 2026-11-24:** LB T1:test DE 65,2 / direção 73,4 / MMD 59,5 / variograma 57,5 → total **64,00**. Teste cego das buscas E128c (base = direções dos arquivos): 49,9–52,9 nas 5 buscas → erro −11 a −14 (direção prevista 56–59 vs 73,4). As buscas E128d (base real, em andamento) não usam o bahia: servem como teste cego honesto.
**E128d (base independente dos arquivos; 2026-11-24/25):** δ = Σ a_b·base_b com base = t1 = pb(E10.5) − pb(E9.5), t2 = pb(E9.5) − pb(E8.5) e 30 componentes TruncatedSVD de 20 mil células reais (seed 0), cada vetor com p99,9|v| = 1; + corte τ de valores baixos (τ = 0,8·sigmoid(u)) com renormalização CP10k; composição K=48; 800 aval., seed 0; alvos E080/E110/E094/daniel; bahia cego. Script `run_e128_real_fit.py --basis real --tau`; driver `src/scripts/e128_driver.sh`.

| busca | perda | E080 | E110 | E094 | daniel | bahia (cego, real 64,00) |
|---|---|---|---|---|---|---|
| 4 alvos | 760 | 59,13 | 65,33 | 66,72 | 59,95 | 56,60 |
| sem E080 | 329 | **57,73** (−11,2) | 64,74 | 65,47 | 62,29 | 57,32 |
| sem E110 | 647 | 59,51 | **63,31** (−1,8) | 66,48 | 60,93 | 54,92 |
| sem E094 | 628 | 58,49 | 64,39 | **66,50** (−4,2) | 62,91 | 56,85 |
| sem daniel | 200 | 65,22 | 64,42 | 69,20 | **50,80** (−16,9) | 56,06 |

Leitura: encaixe pior que o E128c (perda 760 vs 332) e todos os arquivos subestimados; o bahia cego melhora (erro −7 a −9 vs −11 a −14 no E128c), mas o critério leave-one-out segue falhando (E080, daniel). Gabaritos com ~1.500 genes DE (n_up+n_dn; T1:val real tinha 432) e tetos altos (DE 0,94, MMD 0,0028): deslocamento grande demais deixa o teto "fácil" e empurra todos para baixo. NEGATIVO. Em seguida: E128e (δ por 5 grupos de clusters, bahia como 5º alvo, warm do E128d, σ0 0,2, 1.200 aval.) e E128f (substituto de pseudobulk para DE/direção, MAE 0,32 de skill vs placar completo em 30 pontos; cadeia A substituto 8.000 aval. → B completo 400 aval., 2 rodadas). Teste de capacidade `f_cap`: só etapa A, 20.000 aval., 5 alvos, sem regularização.
**E128 `f_cap` (teste de capacidade da base real, 2026-11-25):** `run_e128f_chain --alvos E080,E110,E094,daniel,bahia --warm real_fit_d_all --tag f_cap --rounds 1 --budget-a 20000 --budget-b 1 --n-per-cluster 32 --lam 0 --seed 0` (δ comum + δ por 5 grupos, τ, K=48). Etapa A (só substituto DE/direção, 20 mil aval., 1,7 h): perda DE+direção 1.137 → **282** e para aí. No placar completo exato, perda 764: E080 60,45 (DE 58,3/65,8; dir 70,4/73,5; MMD 56,6/68,0; vario 56,4/68,5), E110 66,21, E094 68,91, bahia 59,63 (DE 58,3/65,2; dir 65,6/73,4), daniel 61,48 (DE 58,6/67,3; dir 64,8/68,0). 1.439 genes DE no gabarito; tetos DE 0,93, direção 0,71. **Leitura:** nem otimizando só DE e direção a base (t1, t2, 30 SVD, 5 grupos × 8) chega nas notas de DE de E080/bahia/daniel (presas em ~58). Falta de capacidade, não de orçamento. E128f (mesma base) cancelado (driver_f morto por PID).
**E128g-analítico (scratch `g_dir.py`, `g_dir2.py`; só vetores, sem células):** pergunta: existe *algum* vetor dt = pb(verdade) − pb(ref) que dê DE e direção dos 5 arquivos? dt = Q(posto(s)), s = Σ a_i·p_i + β·w0 (p_i = posto residualizado de dp_i; w0 = tendência E10.5−E9.5; Q = quantis da tendência real com escalas separadas para up/down), mínimos quadrados nos 10 alvos, tetos (direção, DE) fixados à mão. Resultado: com tetos (0,70; 0,80) a perda cai a 3,5, mas exige ~9.000 genes DE (escala 1.200× a tendência de 1 dia); tetos altos (0,85; 0,93) dão perda 49–95. Isso é incoerente, porque um gabarito com 9.000 genes DE teria teto split-half próximo de 1, não 0,70. Leave-one-out nesse espaço (melhor caso): E110 −0,8/−0,5 (DE/dir), E094 −2,2/−1,4, bahia −1,7/−2,3; **E080 −10/−17 e daniel −17/−14 em todas as variantes**. **Leitura:** a direção da E080 e a do daniel têm componentes próprias que não se preveem a partir das outras 4. Logo o critério "leave-one-out < 2 pontos para todos" é inatingível por identificabilidade, qualquer que seja a forma de montar as células. NEGATIVO informativo.
**Composição por tipo celular (rótulos oficiais; arquivos por kNN-15 no PCA-50 do reservatório; `pool/celltype.npy`):** os gabaritos ajustados já são cardíacos (f_cap: ~45% CM, ~30% endocárdio/VIC, sangue 2,7%), com 30–35% de células E8.5/E9.5. Previsões: E094 tem menos tecido não cardíaco (ectoderme 2,1%, PHM 4,9%) e o melhor MMD (74,7); bahia tem PHM 17,7% e o pior (59,5); sangue alto não é decisivo (E110 14,5% → 69,1; daniel 17,2% → 69,9).
**E128e lote 1 (δ por 5 grupos de clusters, base real, τ, bahia como 5º alvo, warm E128d, σ0 0,2, 1.200 aval., seed 0; `e128_driver_e.sh`):**

| busca | perda exata | E080 (68,93) | E110 (65,09) | E094 (70,66) | daniel (67,72) | bahia (64,00) |
|---|---|---|---|---|---|---|
| 5 alvos | 642 | 60,60 | 65,76 | 69,57 | 62,74 | 60,08 |
| sem E080 | 313 | **57,39** (−11,5) | 65,58 | 67,56 | 64,04 | 60,08 |
| sem E110 | 538 | 63,09 | **68,26** (+3,2) | 72,59 | 63,26 | 59,49 |

Leitura: pouco melhor que o E128d (642 vs 760 no encaixe), mas o leave-one-out continua falhando (E080 −11,5; E110 +3,2). A ordem com 5 alvos (E094 > E110 > daniel > E080 > bahia) erra a posição da E080 (real: E094 > E080 > daniel > E110 > bahia). Lote 2: sem E094 (perda 596) → E094 **69,42** (−1,2); sem daniel (210) → daniel **49,65** (−18,1); sem bahia (363) → bahia **53,27** (−10,7). Resumo do leave-one-out do E128e: E094 −1,2, E110 +3,2, E080 −11,5, bahia −10,7, daniel −18,1. NEGATIVO.
**Conclusão E128 (2026-11-25):** em 6 famílias de pseudo-gabarito, nenhuma reproduz as 5 notas com leave-one-out < 2 pontos: só pesos por fonte, clusters, base = arquivos, base real, base real + grupos, e o teste analítico só de vetores. O teste analítico mostra que a falha vem da identificabilidade e não da busca: E080 e daniel têm componentes de direção próprias, que as outras submissões não preveem. Dá para usar a ferramenta só como indicação *relativa* para arquivos parecidos com E094/E110, cujo erro leave-one-out fica em 1–4 pontos, sempre reportando o intervalo entre gabaritos ajustados. Não dá para usá-la como nota absoluta nem para arquivos de outra "família" de método.

## E129 — Evolution Strategies (ES) na previsão do E10.5: fase 0, custo de uma avaliação (2026-11-26, só inferência)

**Motivação:** pedido do responsável após ler "Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning". O ES ajusta pesos usando como recompensa a nota não diferenciável (DE, direção, MMD, variograma), em vez da perda de treino. Desenho aprovado: ajuste fino do checkpoint seed 53 em dois braços, A = 1 passo E9.5→E10.5 e B = rollout de 2 passos E8.5→E9.5→E10.5; recompensa em folds do hold-out (E072), LB só para relatório. Fase 0 (aprovada): medir custo antes de qualquer perturbação.

**Desenho:** `src/scripts/run_e129_es_cost.py`. Pipeline do E076 (`build_original_pipeline`, checkpoint `E069/train/ae_p48_h256_e200_s53`, seed 42, CUDA). A: pool E9.5 de 5.000 → 1.500, γ3. B: pool E8.5 de 16.667 → 5.000 → 1.500, γ 2/2. Placar rápido do E128 (`fast_score.TruthCtx`, `exact_de=True`) montado uma vez por gabarito, com âncoras oficiais: LB T1:val (1.249 células) e fold 0 do hold-out do E072 (3.000). Seeds de geração 42 (duas vezes), 43, 44.

**Resultados:** sanidade: A = **64,94** e B = **59,25** no LB, idênticos ao E072/E076, então o placar em memória reproduz o `score_e105_local`. Determinismo: mesma seed gera a mesma matriz e a mesma nota nos dois braços.

| | geração | nota (1 gabarito) | avaliação | LB s42/s43/s44 | hold-out f0 s42/s43/s44 | dp de sorteio (LB / f0) |
|---|---|---|---|---|---|---|
| A 1 passo γ3 | ~2,0 s | ~1,0 s | **~3,4 s** | 64,94 / 64,67 / 64,86 | 62,82 / 62,71 / 63,00 | 0,14 / 0,14 |
| B 2 passos γ2/2 | ~8,5 s | ~0,9 s | **~9,4 s** | 59,25 / 59,20 / 60,55 | 58,60 / 58,43 / 59,81 | 0,76 / 0,75 |

Montagem única: pipeline 11 s, pools 7 s, gabaritos 22 s. O forward do Transformer leva 1,1 ms: o custo está na decodificação e geração em genes (CPU numpy), não no modelo. Parâmetros perturbáveis: Transformer 81.633; decoder ridge 49 × 32.285 = 1.581.965.

**Leitura:** (1) Com N = 30 por iteração: A ≈ 1,7 min/iteração e B ≈ 4,7 min/iteração (serial); 100 iterações ≈ 3 h (A) e ≈ 8 h (B). (2) O ruído de sorteio em B (dp 0,76) é 5× o de A e tem a ordem do ganho esperado; números aleatórios comuns (mesma seed de geração em toda a população da iteração) são obrigatórios e a avaliação final precisa de várias seeds. (3) O hold-out f0 acompanha o LB (A ≈ −2,1; B ≈ −0,7) e na mesma ordem entre seeds.

**Artefatos (git-ignored):** `outputs/population_transformer/E129/cost/{config.json,report.json,run.log}`. Comando: `systemd-run --user --scope -q -p MemoryMax=20G uv run --no-sync python -m src.scripts.run_e129_es_cost --output-dir outputs/population_transformer/E129/cost`.

**Decisão:** fase 1 aprovada pelo responsável (2026-11-26).

### E129 fase 1a — piloto de σ no braço A (2026-11-26)

**Código:** `src/scripts/run_e129_es.py` (novo). θ = θ0 + s ⊙ u, s = RMS de cada tensor do Transformer (piso 1e-3); só o Transformer é perturbado (81.633 parâmetros; encoder, decoder ridge e K-means fixos). Iteração: 15 pares antitéticos (N = 30), mesma seed de geração para toda a população (1000 + t), recompensa = média das notas nos folds 1 e 2 do hold-out do E072, postos centrados reescalados para dp 1, u ← u + α·(1/N)Σ zᵢεᵢ com α = σ/2 (regra de Qiu et al. 2025). Seed do ruído 7. Relatório: fold 0 e LB com seed 42 (não usados na seleção). Avaliação final: seeds 42/43/44. σ ∈ {0,003; 0,01; 0,03}, 15 iterações cada, partindo sempre do checkpoint original. ~103 s/iteração.

**Comando:** `systemd-run --user --scope -q -p MemoryMax=20G uv run --no-sync python -m src.scripts.run_e129_es --arm A --sigmas 0.003 0.01 0.03 --iters 15 --output-dir outputs/population_transformer/E129/pilot_A`

| | recompensa f1+f2 (s42/43/44) | média | fold 0 média | LB média | LB s42 DE/dir/MMD/vario |
|---|---|---|---|---|---|
| original | 64,36 / 64,25 / 64,55 | 64,39 | 62,84 | 64,82 | 52,9/63,8/75,7/65,3 |
| σ 0,003 | 63,68 / 64,29 / 64,52 | 64,17 (−0,22) | 62,59 (−0,25) | 64,55 (−0,27) | 52,2/63,3/74,1/64,9 |
| σ 0,01 | 64,71 / 64,89 / 64,52 | 64,71 (+0,32) | 63,06 (+0,21) | 65,21 (+0,38) | 53,1/64,1/75,4/66,6 |
| σ 0,03 | 64,96 / 65,02 / 65,10 | **65,02 (+0,64)** | **63,44 (+0,60)** | **65,50 (+0,68)** | 53,4/63,7/76,0/66,5 |

**Leitura:** o ganho cresce com σ; em σ 0,03 cada seed fica acima de todas as seeds do original nos três quadros, e o fold 0 (reservado) acompanha a recompensa. A média da população subiu de 64,38 para 65,05 ao longo das 15 iterações, sem estabilizar. Ainda abaixo do critério (+1 no fold 0, 5 seeds). σ 0,003 não sai do ruído (diferença ± menor que o dp de avaliação). Ganho espalhado entre DE, MMD e variograma.

**Decisão:** rodada principal com σ 0,03 (melhor recompensa; o fold 0 não foi usado na escolha): A-ES 100 iterações, A-hill (controle 1+λ: 30 candidatos u+σε, move para o melhor se superar o centro na mesma seed) 100 iterações, B-ES 60 iterações; final com 5 seeds. Três processos em paralelo com 5 threads BLAS cada (a 1ª tentativa sem limite de threads deu ~2,3× de lentidão por disputa de CPU e foi interrompida; parciais em `E129/main_*` sem `_t5`, descartadas). Saídas em `E129/main_{A_es,A_hill,B_es}_t5/`.

### E129 fase 1b — rodada principal, σ 0,03 (2026-11-26/27)

Comandos: `src/scripts/run_e129_es.py --sigmas 0.03 --final-seeds 42 43 44 45 46` com `--arm A --method es --iters 100`, `--arm A --method hill --iters 100` e `--arm B --method es --iters 60`, em paralelo, `OMP/OPENBLAS/MKL_NUM_THREADS=5`, `MemoryMax` 10–12 GB. A iteração 1 do A-ES reproduz o piloto bit a bit. Tempo: A ~135 s/iteração (3,8 h), B ~330 s/iteração (5,6 h). Seleção = iteração final (declarado antes; nada escolhido por fold 0/LB).

| braço / método | recompensa f1+f2 | fold 0 (5 seeds) | LB (5 seeds) | LB DE/dir/MMD/vario | ‖u‖ rms |
|---|---|---|---|---|---|
| A original | 64,44 | 62,91 | 64,91 | 52,8/63,9/75,1/66,1 | 0 |
| A ES (100 it.) | 66,93 (+2,49) | **65,43 (+2,52)**; seeds 65,12–65,79 | 67,43 (+2,52) | 54,7/65,8/78,4/69,0 | 0,030 |
| A hill (100 it.) | 68,91 (+4,47) | **67,62 (+4,71)**; seeds 67,21–67,94 | **69,12 (+4,20)** | 57,4/66,1/78,5/73,3 | 0,295 |
| B original | 60,62 | 59,25 | 60,00 | 48,5/58,1/68,0/64,8 | 0 |
| B ES (60 it.) | 63,61 (+2,99) | **62,35 (+3,10)**; seeds 61,76–63,18 | 63,27 (+3,27) | 51,7/59,5/73,9/66,5 | 0,023 |

Trajetória (fold 0, seed 42, a cada 10 iterações): A-ES 62,8 → 63,4 → 63,7 → 64,0 → 64,9 → 64,3 → 64,1 → 65,3 → 64,8 → 65,1 → 65,5; A-hill 62,8 → 64,0 → 65,7 → 65,5 → 66,4 → 65,7 → 67,2 → 67,2 → 67,5 → 67,1 → 67,5 (moveu em 97 de 100 iterações); B-ES 58,6 → 60,3 → 60,2 → 61,2 → 61,4 → 62,5 → 63,2. Nenhuma curva estabilizou.

**Leitura:** (1) Critério declarado (+1 no fold 0, 5 seeds) atingido nos três; o fold 0 reservado acompanha a recompensa (diferença f0 − recompensa estável em ~−1,5), então não é sobreajuste às células dos folds 1+2. (2) Ganho em todos os componentes; o maior no variograma (+7,2 no hill) e no MMD (+3,4). (3) **A subida de encosta (hill) supera o ES** com o mesmo número de avaliações: ela andou 10× mais no espaço de pesos (‖u‖ 0,30 vs 0,03). O ES ficou limitado pelo passo α = σ/2 do artigo, não pela qualidade da direção; a comparação ES × hill está confundida pelo tamanho do passo. (4) O braço B (2 passos) ganha +3,1, mais que o A-ES na mesma escala de passo: otimizar a cadeia de ponta a ponta corrige parte da degradação do 2º passo.

**Ressalva central:** a recompensa usa células do E10.5, o mesmo estágio do placar. O fold 0 e o LB são células diferentes, mas da mesma população. Portanto 69,12 **não** é uma previsão fora do tempo como era o 64,94 (checkpoint treinado só em E8.5→E9.5): é ajuste ao estágio-alvo. Ele mede quanto a métrica pode ser melhorada pelos pesos, não quanto o modelo prevê melhor um estágio não visto. Para isso falta a validação temporal (recompensa num estágio, teste no seguinte).

**Artefatos (git-ignored):** `outputs/population_transformer/E129/main_{A_es,A_hill,B_es}_t5/` (`summary.json`, `<método>_sigma0.03/history.json`, `u_iterNNN.npy` por iteração, `run.log`). Parciais interrompidas em `E129/main_{A_es,A_hill,B_es}/` (sem uso).

### E129 fase 1c — validação temporal (braço T), NEGATIVO (2026-11-27)

**Desenho:** mesmo ES/hill (σ 0,03, 100 iterações, 15 pares, seeds iguais), mas a recompensa vem só da transição em que o checkpoint foi treinado: E8.5 real (pool 16.667) → E9.5 previsto (1.500, γ3), pontuado em 2 folds de 3.000 células do E9.5 (permutação rng(0), partes 0 e 1), referência = 10% do E8.5; âncoras medidas (piso = copiar o E8.5, DE/direção piso 0; teto = 1.500 células da parte 2 do E9.5). Teste = E9.5 real → E10.5 (γ3), em f0/f1/f2/LB, que agora ficam **todos** fora da otimização. Código: `--arm T` em `run_e129_es.py`; `Board.anchors` em `run_e129_es_cost.py` (padrão = âncoras oficiais, comportamento anterior inalterado). Comando: `run_e129_es --arm T --method {es,hill} --sigmas 0.03 --iters 100 --final-seeds 42 43 44 45 46 --output-dir outputs/population_transformer/E129/temporal_T_{es,hill}` (5 threads BLAS, em paralelo, ~3,4 h).

| | recompensa E8.5→E9.5 | E10.5 fold 0 | hold-out 3 folds | LB | LB DE/dir/MMD/vario |
|---|---|---|---|---|---|
| original | 50,36 | 62,91 | 63,93 | 64,91 | 52,8/63,9/75,1/66,1 |
| T ES | 61,44 (+11,1) | 60,98 (**−1,93**) | 62,08 (−1,85) | 62,75 (−2,16) | 51,1/62,4/71,8/64,1 |
| T hill | 65,37 (+15,0) | 57,80 (**−5,11**) | 58,83 (−5,10) | 59,07 (−5,84) | 48,3/60,6/66,1/60,1 |

Trajetória no fold 0 (seed 42): ES 62,8 → 62,6 → 62,9 → 62,2 → 61,6 → … → 60,8 (neutro até ~20 iterações, depois cai); hill 62,8 → 61,9 → 60,5 → 58,8 → … → 57,3 (cai desde o início). Todas as 5 seeds abaixo do original nos dois métodos.

**Conclusão:** ajustar os pesos para maximizar a nota numa transição **piora** a transição seguinte, e piora mais quanto mais se ajusta (hill > ES). O ganho da fase 1b (até 69,12 no LB) é ajuste ao estágio-alvo, não melhora de previsão. Não há janela útil: o ES fica neutro só enquanto quase não se move. O ajuste por métrica aprende particularidades da transição recompensada (composição/escala daquele par de estágios) que não se repetem no par seguinte; isso bate com o que já se via nos γ (γ3 bom em 1 passo, ruim em 2).

**Decisão:** não levar o ES/hill para o rollout do E12.5 (a recompensa disponível é sempre a transição anterior, exatamente o caso que falhou). Encerrar o E129 aqui. Se retomado, só com regularização explícita (ex.: recompensa em várias transições ao mesmo tempo, ou penalidade de distância ‖u‖), avaliada com este mesmo teste temporal.

## E130 — Score local de 1 passo (E9.5 → E10.5) da receita da submissão "extra" (E094) (2026-12-01, só inferência)
**Pergunta (responsável):** qual é o score de 1 passo da receita da submissão extra (E094 = E085 `prod_g1.5_all_f0.5` + corte 0,3), na mesma régua do E122?
**Código:** `src/scripts/run_e130_extra_onestep.py` (importa as constantes do E122; o `main` do E122 é uma função única, então a sequência de passos foi repetida). Branch `togs`, não commitado.
**Comando:** `uv run --no-sync python -m src.scripts.run_e130_extra_onestep`
**Configuração:** régua do E109 (metade A do placar E10.5, referência E9.5, `lb_scale`); modelo seed 53 (checkpoint E077), seed 42; pool E9.5 real 16.667 (seed 1042) → 5.000 geradas → sorteios 42/43/44 de 1.500 uniformes (sem cota de dissecção, sangue natural). extra = γ 1,5/1,5, gate `all` fator 0,5, sem freio dentro do sangue, âncora no vizinho, corte x<0,3 → 0 em todas as células (sem corte 0,1 no sangue).
**Controles:** sub1 1 passo = 58,62 (51,6 / 64,0 / 62,3 / 55,1), reproduz o E109; E121 = 61,68 ± 0,38 (51,75 / 65,4 / 67,8 / 60,2), reproduz o E122.
**Resultado (total ± dp de 3 sorteios; DE / direção / MMD / variograma):**
| receita | 1 passo |
|---|---|
| **extra (E094)** | **61,69 ± 0,38** (51,79 / 65,40 / 67,83 / 60,24) |
| E121 (fator 0,25, corte 0,1 no sangue) | 61,68 ± 0,38 (51,75 / 65,40 / 67,82 / 60,23) |
| 1ª submissão | 58,62 |
**Leitura:** a extra empata com a E121 no 1 passo (+0,01, muito abaixo do dp 0,38): no E9.5 → E10.5 o fator do gate (0,5 vs 0,25) e o corte do sangue (0,3 vs 0,1) não mudam a nota, coerente com o E121 no proxy de 2 passos (+0,03). Ambas ficam +3,1 acima da 1ª e abaixo da 2ª (64,68 / 69,53), como já visto: o ensaio não prevê a ordem do LB no E12.5. O pool tem 3,4% de sangue (3,6% nos sorteios).
**Artefatos (git-ignored):** `outputs/population_transformer/E130/` (`results.json`, `run.log`).
**Decisão:** nenhuma; diagnóstico para a apresentação final.
