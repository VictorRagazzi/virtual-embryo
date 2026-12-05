# Próximos passos

**2026-11-13: as 2 submissões oficiais foram usadas.** 1ª (E080) = 68,93; 2ª (E110 γ2) = 65,09. Resultado final = 68,93. As candidatas listadas abaixo são histórico.

Seções anteriores (filas de outubro e de 2026-11-10, pendências de higiene) estão em `docs/archive/NEXT_STEPS_ate_2026-11-10.md`. Nada abaixo autoriza execução por si só; ver regras em `docs/STATUS.md`.

## Estado em 2026-11-11 (fim da sessão E087–E094) e próximos passos

### Onde paramos
- **Candidata à 2ª submissão (escolha do responsável, nada submetido):**
  - preferida: `outputs/population_transformer/E094/e12_5_mid15_knnfull_cut03_1500.h5ad` (receita mid15 + sorteio com o kNN retreinado em todas as células + corte x<0,3→0);
  - alternativa equivalente: `outputs/population_transformer/E090/mid15_cut/e12_5_mid15_cut03_1500.h5ad` (mid15 original + corte 0,3).
  - As duas são sorteios equivalentes das mesmas 5.000 células E12.5; diferença é ruído de sorteio.
- **Decisões do responsável nesta sessão:**
  - manter a receita da mid15 (não trocar γ: γ é mais arriscado que a reamostragem);
  - corte 0,3 em vez de arredondar para contagens (arredondar com o N do E10.5 equivale a corte ~0,56, fundo demais);
  - **parar de afinar o modelo no proxy E10.5** (E092/E093: γ por grupo × gene, ligar genes). Ganhos de ~1,7 ponto, do tamanho do ruído, e é ajuste fino que não deve sobreviver à extrapolação para o E12.5.
- **Aprendizados que valem para qualquer próximo passo:**
  - O variograma mede quase só as marginais por gene, sobretudo a fração de células que detecta cada gene (E088). Coexpressão quase não pesa.
  - O salto de detecção no E10.5 (~3.900 → ~2.800 genes/célula) é técnico (menos moléculas por célula), não biológico.
  - Valores reais são log(1 + 10⁴·k/N) com k inteiro; nada abaixo de 1 molécula (~0,3–0,9). A previsão tinha resíduos de ~0,005 do decoder. Daí o corte 0,3 (E089).
  - Com β=0, gene zerado na âncora nunca liga na previsão (está no `decode_zero_weighted_change`). O modelo desliga bem e liga mal (E091).
  - Gancho opcional `group_hook` no decoder (E092), desligado por padrão, com o padrão verificado bit a bit.
  - kNN de tipo celular retreinado com 58.823 células: `outputs/population_transformer/E094/knn_full.joblib` (acerto de classe 0,944). Usar este nos próximos filtros.

### 1. E095 — Ajuste de "cara de núcleo": DESCARTADO (2026-11-11)
A premissa ("E8.5–E10.5 de células inteiras, E12.5 de núcleos") estava errada. Releitura de https://virtualembryo.ai/challenge/data-protocol (2026-11-11): *"Task 1 material was profiled by 10x Single-cell Multiome (ATAC + gene expression), from nuclei"*, com o *10x Chromium Nuclei Isolation Kit*; kit, química e profundidade (~30 mil leituras) descritos uma vez, sem variação por estágio; E12.5 consta na mesma tabela do Multiome, e a única diferença declarada é a dissecção. O Multiome exige núcleos, então **todos os estágios da Task 1 são núcleos**. (A página `/challenge/data` diz "Real dissociated single cells"; tratado como redação solta.) O QC oficial filtrou por % mitocondrial (limiar não publicado) e usou SoupX: os 6–8% de mt- do treino já são o perfil de núcleo deste laboratório. Reduzir mt- a ~1% ou subir Malat1 afastaria a previsão do real. Literatura (pesquisa só de leitura): sem % publicada de mt-/ribossomais/Malat1 em núcleos de coração de camundongo.

Tabela de referência (mediana da % da expressão por célula), mantida para o próximo item:

| | mitocondriais (13 genes mt-) | ribossomais (Rpl/Rps, 101) | nucleares (Malat1, Meg3, Neat1, Kcnq1ot1, Snhg11, Gm42418) |
|---|---|---|---|
| E8.5 real | 6,4% | 12,9% | 0,7% |
| E9.5 real | 5,9% | 13,1% | 0,8% |
| E10.5 real | 7,8% | 10,9% | 1,2% |
| candidata E12.5 (mid15 + corte) | 8,2% | 6,9% | 1,7% |

### 1b. E097 — Diagnóstico da queda de ribossomais (FEITO 2026-11-11; ver E097: segue a queda real E9.5→E10.5, ~2 pontos por passo; responsável decidiu manter a candidata sem ajuste)
A queda de Rpl/Rps na candidata (6,9% vs 10,9–13,1% no real) não se explica por núcleo × célula. Diagnóstico só de leitura, sem gerar arquivo nem mudar a candidata; desenho em `docs/STATUS.md` / conversa de 2026-11-11.

### 2. Outros escopos levantados (não executados)
- ~~Modelos simples como comparação~~ feito no E096: melhor simples 52,69 vs Transformer 64,94 no passo único; alerta não disparado (salto de 2 dias não testado).
- **Robustez entre sementes de treino:** as 11 sementes variam de 54,8 a 64,9 no E10.5; a seed 53 pode ser sorte. Medir quanto o E12.5 muda entre as sementes boas.
- **Passo único × dois passos:** pular E10.5 → E12.5 direto com mudança dobrada, em vez de passar pelo E11.5 previsto.
- **Ligar genes no modelo (só se voltarmos a mexer no modelo):** saída extra que preveja a fração de células com cada gene ligado por grupo, treinada nas transições reais. É a solução de verdade para o "liga mal", mas é ajuste de modelo; o responsável preferiu não seguir por ora.

## Antes da 2ª submissão (CONCLUÍDO em 2026-11-13 — E112)
1. **Gabarito com sangue reduzido a 4% (`T_b04`) vs 15,1% (`T_orig`)**: `A2_s15_g2` (γ2, 15% sangue) pontua **61,80** em `T_orig` e **60,00** em `T_b04` (média **60,90**, pior caso **60,00**), superando `A2_s15` γ1,5 (**60,75** / **59,93**, média **60,34**, pior caso **59,93**) e os braços de sangue natural (`A2_g2`: 58,35 / 60,68, média 59,52; `A2`: 55,60 / 58,81, média 57,21).
2. **Seeds de geração do pool (`gen_seed` 42/43/44)**: vantagem do γ2 se mantém nas 3 seeds (`61,63 / 61,58 / 62,19` vs `60,60 / 60,88 / 60,77` em `T_orig`).
3. **Ablação sem corte (`t=0`)**: mesmo sem o filtro de zeros, onde γ1,5 e γ2 têm o mesmo nº de genes por célula (mediana 3.698 vs 3.695), o γ2 vence por **+1,08** (60,99 vs 59,91; variograma +3,64, MMD +1,30), confirmando que o ganho do γ2 vem da amplitude/distribuição e não de um artefato do corte.
**Decisão final pela regra pré-registrada:** média dos cenários γ2 − γ1,5 = **+0,56 (≥ +0,5)** → submeter **E110 γ2** (`outputs/population_transformer/E110/prod_nofrz_g2_s15/e12_5_E110_nofrz_g2_s15_1500.h5ad`, SHA-256 `75bc19f5a9de20f62b4adc51fff8cfd47e81a1688dcfe0f3fc5dca94d39df82d`).
