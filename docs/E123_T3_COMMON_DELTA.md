# E123 — Task 3: existe um Δ_comum (efeito de experimento) separável do Δ_específico (efeito do gene)?

Desenho escrito antes de rodar (2026-11-19). Aprovado pelo responsável na mesma data. Só diagnóstico: nenhum modelo, nenhuma submissão.

## Pergunta

Na Task 3, `Δ = pb(KO) − pb(WT)`, com pb = média por gene (pseudobulk). Hipótese: `Δ = Δ_comum + Δ_específico`.

- **Δ_comum:** efeito de experimento (recorte maior do tecido, lâmina e lote). Deve aparecer também nas células **onde o gene não foi desligado**.
- **Δ_específico:** efeito do gene. Deve ficar **restrito à linhagem do Mesp1-Cre** (mesoderma), com possível vazamento para vizinhos.

Se o Δ_comum existir, for reprodutível e explicar parte do delta dentro do mesoderma, ele pode ser aprendido com o Gata4 e transferido para a β-catenina, que tem o mesmo estágio, o mesmo Cre e 2 réplicas. Essa transferência é o pilar das opções B, C e D do plano da Task 3.

## Dados

D018 (WT E8.75), D019 (WT E9.5), D023 (Mab21l2 KO E9.5), D024/D025 (Gata4 KO E8.75, réplicas 1 e 2; liberadas em 2026-11-19). Os 500 genes estão na mesma ordem em todos os arquivos (verificado). Seed 0.

## Método

1. PCA 30 em genes padronizados, ajustado em até 20 mil células de cada arquivo. MiniBatchKMeans K = 32 em conjunto (WT + KOs dos dois estágios), seed 0. É a mesma família de clusterização do E120.
2. Linhagem de cada cluster, dada pelo rótulo majoritário do WT do estágio correspondente (rótulos usados só para diagnóstico):
   - `meso_card`, núcleo cardíaco do Mesp1: CM (V-CM, IFT-CM, A-CM, SV-CM, OFT-CM), PHM (aPHM, pPHM, Dorsal-/Lateral-PAM no E9.5), Endo/Endoth (Endo, Intra-Endoth-*, HEM-Endoth, Chamber-Endo, early-VEC, Great Artery Endoth, Cush-EndoMT-Endo, BEC), Peri, JCF, Proepi, ST, DMP;
   - `meso_outro`, mesoderma com contribuição incerta do Mesp1: PAM-1..4 (E8.75), SOM, LPM, ExEM-*, Allantois;
   - `nao_meso`, onde o Cre não age: Neural Tube, Forebrain, NCC, d-CSE, V-CSE, pSE, SE, Branch Arch, a-FG, D-FG, Lateral FG, Foregut, Gut Endoderm, Hindgut, EXE-Endoderm, Caudal Epiblast, Hepatocytes;
   - `Unknown` / sem maioria ≥ 50%: excluídos.
3. Para cada KO (g1, g2, mab) e cada cluster compartilhado (≥ 20 células em cada lado): desvio dentro do estado `d_k = μ_KO,k − μ_WT,k` (500 genes). Δ_comum estimado por KO: `c = média ponderada (pelas células KO) de d_k nos clusters nao_meso`.

## Medidas e leitura (critérios declarados antes)

| ID | Medida | Leitura |
|---|---|---|
| Q1 | cos(c_g1, c_g2) | reprodutibilidade do Δ_comum entre réplicas. **≥ 0,7** = reprodutível |
| Q2 | R² de c_g (g = g1+g2) explicando d_k nos clusters `meso_card` (média ponderada; também por cluster) | quanto do delta no mesoderma é efeito de experimento. **≥ 0,3** = relevante |
| Q3 | cos(c_g, c_mab) | o Δ_comum é genérico (mesmo entre lotes/estágios)? **≥ 0,5** = genérico; < 0,3 = próprio da série do Gata4 |
| Q4 | resíduo `r_k = d_k − c_g` em `meso_card` vs `nao_meso`: norma média | onde mora o Δ_específico do Gata4. Esperado: ‖r‖ maior no mesoderma |
| Q5 | composição por linhagem (fração de células) WT vs g1 vs g2 vs mab | a mudança de composição é de recorte (nao_meso muda tanto quanto meso)? |
| Q6 | RMS e extensão 3D por arquivo (já medidos: WT 8.75 rms 217; g1 284; g2 300; WT 9.5 335; mab 297) | o recorte do KO é maior que o do WT |

Também, como controle de escala: ‖d_k‖ médio por linhagem e cos(d_k, c) por cluster.

**Decisão decorrente:**
- Q1 e Q2 passam → o Δ_comum vira componente explícito da cadeia (E124/E125).
- Q1 passa e Q2 falha → o delta no mesoderma é sobretudo específico; o Δ_comum só ajuda fora do mesoderma.
- Q1 falha → não há Δ_comum estável; o plano volta a se apoiar em prior de literatura + γ.

## Artefatos

`outputs/t3/E123/{results.json,summary.md,run.log}`. Comando: `uv run --no-sync python -m src.scripts.run_e123_t3_common_delta --seed 0`.
