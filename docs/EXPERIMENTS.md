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
**Decisão:** pendente do responsável; recomendação do agente: substituir a E101b pela E106 como candidata à 2ª submissão.
