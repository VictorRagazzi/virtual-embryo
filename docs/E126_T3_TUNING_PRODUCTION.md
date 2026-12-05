# E126 — Task 3: ajuste por validação interna e arquivos candidatos (A "mesma série", B "série desconhecida")

Desenho escrito antes de rodar (2026-11-19). Aprovado pelo responsável na mesma data. Nada é submetido sem o responsável.

## Decisões herdadas do E125

- Encoder PCA 30 + K-means 32; `ConditionedGroupTransitionTransformer` (small); decodificador por células reais; máscara do mesoderma com o modelo de ganho (λ 1300, ajuste em `nao_meso` + `excl`).
- **Sem Mab21l2** (critério "Mab ajuda" não atendido no E125). Pares: WT875 → KO (condição 1) e WT875 → WT875 (condição 0).
- Seeds de modelo 53/54/55, combinadas em **ensemble**: média de p̂ e de ẑ.

## Parte 1 — validação (rep2 = gabarito; nenhuma escolha usa a rep2)

Treino com a rep1, como no E125, com três mudanças:

1. **Épocas:** até 1.000, paciência 50, melhor checkpoint pela perda de validação (pares WT875 → rep1 de validação).
2. **γ** ∈ {1; 1,25; 1,5}, escolhido pela perda latente da validação interna (por seed; o ensemble usa a média dos γ*).
3. **Sorteio estratificado sem reposição** dentro de cada grupo, quando o grupo tem células suficientes. n = 7.400 (limite oficial: 1.000–7.449).

| Braço | O que é |
|---|---|
| T_mask_ens | candidata A (ensemble, γ*, sem reposição) |
| T_mask_ens_rep | igual, com reposição (mede o efeito do ruído de amostragem) |
| T_mask_s53/54/55 | seeds individuais |
| T_cmask_ens | parte de composição da candidata B: composição com máscara, **sem** nenhum desvio dentro do estado |

**Referências:** E125 T_mask 75,12; E124 B2x 69,66; B3c 71,85.

**Critério:** A segue se T_mask_ens ≥ 74,1 (E125 − 1). Caso contrário, volta-se à configuração exata do E125 (250 épocas, γ 1).

## Parte 2 — produção (treino com as duas réplicas)

- Encoder e K-means em WT875 + rep1 + rep2.
- Pares da condição 1: WT875 → rep1 e WT875 → rep2 (64 + 8 cada); identidade: WT875 → WT875 (32 + 4).
- Épocas pela mesma regra; γ = o γ* médio da Parte 1.
- Modelo de ganho ajustado nos clusters da união rep1 + rep2.
- Grupos só do KO: células reais do Gata4 (rep1 + rep2).
- Previsão a partir de todas as células do WT875, condição 1.

**Candidata A ("mesma série"):** T_mask_ens.

**Candidata B ("série desconhecida, mesmo protocolo"):** composição com máscara do modelo (recorte), **sem** desvio de viés dentro do estado, mais **multiplicadores de literatura** nas células `meso_card`/`meso_outro`:

- Para cada gene do prior, `x ← log1p(expm1(x)·f_g)`, com f = 0,5 (DOWN, evidência direta), 0,75 (DOWN, inferida), 2,0 (UP, direta) ou 1,33 (UP, inferida).
- Depois, renormalização da célula para manter a soma de `expm1` original (CP10k).
- O prior fica em `docs/E126_bcatenin_prior.json`, com citações.

B não é validável na parte de genes (o Gata4 não é a β-catenina); só a composição (T_cmask_ens) é medida.

**Coordenadas:** cada célula herda o `spatial_3D` da célula real sorteada. A forma não é pontuada na Task 3 (site); os referenciais do WT e do Gata4 se misturam nos grupos só do KO, sem efeito na nota.

**Contrato:**
- `var_names` = `data/T3/panels/T3__bcatenin.genes.txt` (SHA-256 `bf40079b…99fa`; idêntico ao painel do Gata4 e à ordem dos dados);
- `X` `float32` finito ≥ 0;
- `obsm["spatial_3D"]` `float32` n × 3;
- n = 7.400;
- `obs_names` únicos.

Verificação extra: `veckit.score(task="T3")` carrega o arquivo (contra a rep2; nota in-sample, só checagem).

## Artefatos

`outputs/t3/E126/{val,prod}/`, com `results.json`, `summary.md`, `run.log`, `manifest.json` (SHA-256 dos arquivos) e os `.h5ad` das candidatas.

## Resultado da Parte 1 e emenda (2026-11-19)

- **Parte 1:** T_mask_ens = 72,19, abaixo do critério (≥ 74,12): **não atendido**.
- **Convergência:** melhores épocas entre 985 e 999. Convergido, o modelo copia a composição da rep1 (p̂ meso_card 0,231 contra rep1 0,223) e perde o encolhimento em direção ao WT que, no E125, coincidiu com a rep2.
- **γ\* = 1** em todas as seeds, também na grade {1; 1,25; 1,5}.
- **Sorteio sem reposição:** +1,8 (72,19 contra 70,37 com reposição).
- **Composição só com máscara (T_cmask_ens):** 65,13.
- **Fator misturado:** a retirada do Mab21l2 mudou também o K-means; WT meso_outro foi de 0,043 no E125 para 0,122 aqui.

**Emenda, conforme a regra declarada:** a receita de treino volta a ser exatamente a do E125 (com Mab21l2, PCA/K-means nos 4 arquivos, 250 épocas, paciência 25, grade de γ do E125). Mantêm-se o ensemble e o sorteio sem reposição (decodificação). Essa combinação é validada (`val --recipe e125`) antes da produção (`prod --recipe e125 --gamma <γ*>`). Critério para usá-la como A: ≥ 74,12. Se falhar, A = a melhor seed individual não é permitida (seria escolha pela rep2); usa-se então a receita do E125 com seed única 53, exatamente como validada no E125.

## Emenda 2 (2026-11-19): CP10k da A e prior da B

- A sai com mediana de `sum(expm1)` = 7.871 (dados reais: 10.000 exatos). Testa-se `T_mask_ens_renorm`. **Critério:** adotar a renormalização se ≥ T_mask_ens − 0,5; senão manter A sem renormalizar.
- Na B, o prior não alterou o sinal de Isl1/Bmp4 no pseudobulk. Revisão:
  - fold 0,25 para Isl1/Bmp4;
  - prior aplicado a `meso_card`, `meso_outro` e `excl`;
  - CP10k ao final.
- **Sanidade obrigatória da B:** Isl1 e Bmp4 com delta de pseudobulk negativo em relação ao WT.
- O formato do arquivo A foi aprovado na checagem de formato do site (responsável, 2026-11-19; sem nota, sem gasto de tentativa).
