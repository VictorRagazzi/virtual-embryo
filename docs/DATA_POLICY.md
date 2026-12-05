# Política de dados, pesos e proveniência

## 1. Finalidade

Este arquivo controla quais dados, modelos e recursos podem entrar no pipeline. Ele deve ser atualizado **antes** de qualquer download ou treinamento externo.

## 2. Regras operacionais

- Dados oficiais de treino E8.5 e E9.5 são permitidos.
- E10.5 e E12.5 são alvos retidos e não podem entrar no conteúdo da previsão enquanto forem splits de avaliação.
- Esclarecimento de 2026-10-27: o E10.5 foi liberado pela organização (`data/E105.h5ad`, baixado como `E10.5_RNA.h5ad`; ver D013). Uso autorizado hoje: **somente avaliação local (score)**; ele não entra no conteúdo das previsões nem no treino. O E12.5 continua oculto.
- Atualização de 2026-11-10 (decisão do responsável, Estratégia 1/E075): o E10.5 passa a ser usado também como **dado de treino** (alvo da transição E9.5→E10.5 e entrada real do rollout para E12.5), por estar liberado para treino na fase atual. Pendente de confirmação pelo responsável: se o opt-in P3 exigido pela plataforma já foi feito. O E12.5 continua oculto e não é usado.
- Segundo as regras consultadas para a Task 1, dados externos depois de E9.5 até E13.5, inclusive, são excluídos; E10.5 e E12.5 são proibidos de forma absoluta enquanto forem alvos.
- Dados externos posteriores a E13.5 podem ser candidatos, desde que a fonte, estágio e uso sejam declarados e as regras atuais sejam reconfirmadas.
- Decisão do responsável (2026-11-10): consultar literatura publicada (leitura de artigos e páginas, sem baixar nem usar dados) é permitido como conhecimento biológico, inclusive a publicação de origem dos dados da competição. O que não pode é usar **dados** externos dos estágios E10.5–E14.5. Uso atual: escolher entre previsões já geradas (ex.: fração de sangue no coração embrionário); nenhum número da literatura entra no treino.
- Decisão do responsável (2026-11-19, Task 3): literatura publicada sobre a β-catenina (Ctnnb1) e a via Wnt no mesoderma cardíaco pode ser usada "à vontade" como prior de direção/escopo do efeito (máscara de linhagem e multiplicadores por gene). Cada artigo usado deve ser citado no experimento que o usar (autores, ano, DOI). Nenhum **dado** externo de KO de β-catenina ou Gata4 em E8.75 (alvos/validação retidos, inclusive outro alelo ou perturbação que imite o fenótipo) pode ser usado.
- Estágios informados por somitos ou Theiler stage devem ser convertidos e avaliados, não tratados como rótulos diferentes.
- Um modelo pré-treinado conta como fonte externa. Seu corpus deve ser auditado.
- Scores do leaderboard podem selecionar uma predição, mas não podem ser invertidos para recuperar propriedades do alvo.
- Reconsultar as regras oficiais antes de cada submissão, pois elas podem mudar.

## 3. Registro de fontes

Preencher uma linha antes do uso.

| ID | Fonte/modelo | URL/versão | Organismo/tecido | Estágios | Licença | Uso planejado | Proveniência verificada? | Situação |
|---|---|---|---|---|---|---|---|---|
| D001 | Challenge E8.5 | `data/E85.h5ad`, SHA-256 `8eab2d0ccaa89f92861b09816b76b6a731b8ed6b5995e4af196d9ed8ff76e504` | mouse, heart-centred | E8.5 | oficial | treino | sim | PERMITIDO |
| D002 | Challenge E9.5 | `data/E95.h5ad`, SHA-256 `0296e0043842f944a663f3c11ac1542d1bbee733c1cd657bd56f75af65958361` | mouse, heart-centred | E9.5 | oficial | treino/referência | sim | PERMITIDO |
| M001 | scGPT heart local | [perturblab/scgpt-heart](https://huggingface.co/perturblab/scgpt-heart), commit `f494d85028a4adb01487d9b53f2a6ee9da7765da`; SHA-256 local e LFS `23b4c43f403a4069e3acaa2a11c9a7be971b14e3c363739a6c4d24651c3feee7` | células cardíacas normais do CellxGene Census; card não traz manifesto por célula/estudo | aproximadamente 1,8 milhão de células; estágios individuais não manifestados | MIT declarada pelo card | único embedding celular da nova abordagem | evidência pública de fonte/escopo e identidade do binário; ausência de manifesto completo aceita como risco residual pelo responsável em 2026-09-24 | PERMITIDO_POR_DECISAO_DO_RESPONSAVEL |
| M002 | scGPT `whole-human` (candidato) | [Model Zoo oficial](https://github.com/bowang-lab/scGPT#pretrained-scgpt-model-zoo); objeto/version/hash ainda não selecionado | humano, células normais; múltiplos tecidos | não reportados no Model Zoo | MIT no repositório oficial; termos do objeto ainda confirmar | possível substituto de M001, somente após auditoria | parcialmente: descrição oficial informa 33 milhões de células humanas normais; falta manifesto/versionamento do objeto e análise de regra temporal | PENDENTE |
| D003 | Mouse Gastrulation Atlas, subconjunto local | `data/E65_ex.h5ad`, SHA-256 `35aa54490a6ef8fc37efc7a97ea33bf45f1ed1add7e684b21943e87423baf04c`; Pijuan-Sala et al. 2019, E-MTAB-6967 | mouse, embrião; mesoderma nascente | E6.5 / TS9 | CC0 no repositório público | treino exploratório M2; embeddings e agrupamento conjunto | origem/estágio/metadados compatíveis com E-MTAB-6967; transformação local não possui manifesto independente | PERMITIDO |
| D004 | Mouse Gastrulation Atlas, subconjunto local | `data/E675_ex.h5ad`, SHA-256 `9edd7afc8f82c07199f0dae78ad322e2773f525ede09cce318257f5bed37699f`; Pijuan-Sala et al. 2019, E-MTAB-6967 | mouse, embrião; mesoderma | E6.75 / TS9 | CC0 no repositório público | treino exploratório M2; embeddings e agrupamento conjunto | idem D003 | PERMITIDO |
| D005 | Mouse Gastrulation Atlas, subconjunto local | `data/E70_ex.h5ad`, SHA-256 `4be77ba03f32b493d578325cb4bf33ba7625ede232b71f040bcbdd002f01b9e8`; Pijuan-Sala et al. 2019, E-MTAB-6967 | mouse, embrião; mesoderma | E7.0 / TS10 | CC0 no repositório público | treino exploratório M2; embeddings e agrupamento conjunto | idem D003 | PERMITIDO |
| D006 | Mouse Gastrulation Atlas, subconjunto local | `data/E725_ex.h5ad`, SHA-256 `cc13e17f8f4a9f72423ef2f9d3f1fd4e6e54a4af316eedd51145b5f5795b64a9`; Pijuan-Sala et al. 2019, E-MTAB-6967 | mouse, embrião; mesoderma | E7.25 / TS10 | CC0 no repositório público | treino exploratório M2; embeddings e agrupamento conjunto | idem D003 | PERMITIDO |
| D007 | Mouse Gastrulation Atlas, subconjunto local | `data/E75_ex.h5ad`, SHA-256 `0e58ffac018e857a948d58dfbda5989a07ac2493fba2b4b5b6f352943899fd23`; Pijuan-Sala et al. 2019, E-MTAB-6967 | mouse, embrião; mesoderma/cardiomiócitos | E7.5 / TS11 | CC0 no repositório público | treino exploratório M2; embeddings e agrupamento conjunto | idem D003 | PERMITIDO |
| D008 | Mouse Gastrulation Atlas, subconjunto local | `data/E775_ex.h5ad`, SHA-256 `4dd53f735c90414a4d747ef93ccb548c667e1331dab5ac89ee7798d56501f232`; Pijuan-Sala et al. 2019, E-MTAB-6967 | mouse, embrião; mesoderma/cardiomiócitos | E7.75 / TS11 | CC0 no repositório público | treino exploratório M2; embeddings e agrupamento conjunto | idem D003 | PERMITIDO |
| D009 | Mouse Gastrulation Atlas, subconjunto local | `data/E80_ex.h5ad`, SHA-256 `e6edaf3319e033bdfa71232cdc6d0697f67cadd61003eee00c934882d02aa43e`; Pijuan-Sala et al. 2019, E-MTAB-6967 | mouse, embrião; mesoderma faríngeo/cardiomiócitos | E8.0 / TS12 | CC0 no repositório público | treino exploratório M2; embeddings e agrupamento conjunto | idem D003 | PERMITIDO |
| D010 | Mouse Gastrulation Atlas, subconjunto local | `data/E825_ex.h5ad`, SHA-256 `acfb95df7f2a34efad5deea6d8cc3acaea056d15407afb697e15d917701b11b9`; Pijuan-Sala et al. 2019, E-MTAB-6967 | mouse, embrião; mesoderma faríngeo/cardiomiócitos | E8.25 / TS12 | CC0 no repositório público | treino exploratório M2; embeddings e agrupamento conjunto | idem D003 | PERMITIDO |
| D011 | Mouse Gastrulation Atlas, subconjunto local | `data/E85_ex.h5ad`, SHA-256 `ff2e063bdf4e40e46130427141b1cb284bcd7b4613024811c029aa0d7721b12d`; Pijuan-Sala et al. 2019, E-MTAB-6967 | mouse, embrião; mesoderma faríngeo/cardiomiócitos | E8.5 / TS12 | CC0 no repositório público | treino exploratório M2; embeddings e agrupamento conjunto | idem D003; não há sobreposição de identificadores com D001 | PERMITIDO |
| D012 | Feulner et al. 2024, perinatal heart (bioRxiv 10.1101/2024.03.05.583423v2; PMID 42725465) | [GEO GSE150817](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150817), público desde 2024-08-31, última atualização 2026-10-06; arquivos `GSE150817_perinatheart.raw_umi_counts.final_cells.tsv.gz` (106.352.908 B) e `GSE150817_perinatheart.metadata.final_cells.tsv.gz` (3.404.321 B); SHA-256 `039beccaeac2861efabdaf63da71665e2d87413521812d38997d78ea44bdbe6c` (UMI) e `c08546419875c77a9974bcadb8ec1d2b192356890d73af4e60cf3122ef7240ba` (metadado); cópia local em `data/external/GSE150817/` (baixada em 2026-10-15) | mouse C57Bl/6NJ, coração inteiro; Drop-seq (GPL19057); arquivo `final_cells` com 67.330 células (E14.5 15.121; E16.5 11.237; E18.5 8.413; P0 10.337; P4 10.704; P7 11.518; 6 réplicas por estágio) — o resumo GEO cita 49.769, diferença a reconciliar; UMI crus; metadado com anotação `cell_type` | E14.5, E16.5, E18.5, P0, P4, P7 — todos posteriores a E13.5. As réplicas E14.5 vêm de GSE109247 (Adamts19 WT e KO): genótipo E14.5 verificado em 2026-10-15 como **WT**: as réplicas r1–r6 têm ninhadas L1–L4, idênticas às ninhadas WT 1–4 do GSE109247 (KO são das ninhadas 5+), e os flowcells conferem com as amostras WT onde o GEO os informa (r1 = GSM2935824 `HLLVHBGXY`; r6 = WT r6 `HL2YVBGX5`) | GEO/NCBI sem restrição de uso declarada pelo NCBI; submetentes podem reter direitos (termos do GEO); citar a publicação | ponto temporal tardio para interpolação E9.5→E14.5+ e diagnóstico de genes que continuam mudando; normalização própria para `log1p(CP10k)` e harmonização aos 32.285 genes oficiais | regras oficiais lidas em 2026-10-15 (virtualembryo.ai/challenge/rules §10): dados após E13.5 permitidos se fonte e estágios forem declarados na submissão; nenhum estágio desta fonte cai na janela proibida | PERMITIDO (declarar na submissão, incluindo GSE109247 para E14.5) |
| D013 | Challenge E10.5 (liberado pela organização) | `data/E105.h5ad` (baixado como `E10.5_RNA.h5ad`, 2026-10-27); https://virtualembryo.ai/challenge/data | mouse, heart-centred | E10.5 | oficial | **somente avaliação local (score)**; não entra nas previsões nem no treino. A página diz que na fase P3 os estágios de validação viram dado de treino "after explicit opt-in" e que E12.5 continua oculto | sim (fornecido pela organização) | PERMITIDO SÓ PARA AVALIAÇÃO; opt-in P3 para treino: A CONFIRMAR pelo responsável antes de qualquer uso |
| D014 | Challenge Task 2 (MERFISH 3D, 500 genes) — coração E8.5 (estágio de validação `T2:heart:val_interp`, liberado na P3) | `data/T2/E8.5.h5ad`, SHA-256 `41c76db18bfaa92c1d66f8220ec5fbb6d6acccb0a6b78241f40080a3096d37db`; baixado pelo responsável em 2026-11-13 de https://virtualembryo.ai/challenge/data | mouse, região cardíaca; 23.710 células; `obsm["spatial_3D"]` | E8.5 | oficial | treino e avaliação local da Task 2 (E113) | sim (fornecido pela organização) | PERMITIDO (opt-in P3 do responsável) |
| D015 | Challenge Task 2 (MERFISH 3D) — coração E10.5 (`T2:heart:val_extrap`, liberado na P3) | `data/T2/E10.5.h5ad`, SHA-256 `d6b37967f9cf3533091964cd07421c48a5c7c04628e9321123a426cb2a9c7e8b`; idem D014 | mouse, região cardíaca com tecido ao redor; 167.864 células | E10.5 | oficial | treino e avaliação local da Task 2 (E113) | sim | PERMITIDO (opt-in P3 do responsável) |
| D016 | Challenge Task 2 (MERFISH 3D) — embrião E7.5 (`T2:embryo:val_interp`, liberado na P3) | `data/T2/E7.5.h5ad`, SHA-256 `e8e47255ddeca96d5604c7cd4923bbf27765c24bc6a3cd44e800cd6ea05a7d54`; idem D014 | mouse, embrião inteiro; 11.665 células | E7.5 | oficial | validação local do embrião (alvo do E115) | sim | PERMITIDO (opt-in P3 do responsável) |
| D017 | Challenge Task 2 (MERFISH 3D) — coração E8.25 (treino; `E8.25_late`) | `data/T2/E8.25_late.h5ad`, SHA-256 `d56f94d3e2d719ed3074d86c03eae457ccf90b24145d33300f9958f0e8078593`; baixado pelo responsável em 2026-11-13 de https://virtualembryo.ai/challenge/data | mouse, região cardíaca; 58.716 células | E8.25 | oficial | treino e validação local da Task 2 (E114+) | sim | PERMITIDO |
| D018 | Challenge Task 2 (MERFISH 3D) — coração E8.75 (treino; também referência WT da Task 3) | `data/T2/E8.75.h5ad`, SHA-256 `149ab6df7c99ad85046c8aebebcf0c43689b3720c59ffb7cc550edcf2f13a83c`; baixado pelo responsável em 2026-11-13 de https://virtualembryo.ai/challenge/data | mouse, região cardíaca; 24.826 células | E8.75 | oficial | treino e validação local da Task 2 (E114+) | sim | PERMITIDO |
| D019 | Challenge Task 2 (MERFISH 3D) — coração E9.5 (treino; também referência WT da Task 3) | `data/T2/E9.5.h5ad`, SHA-256 `371ca6530e084de2b6cd6703b49d95f4bb59546c9291659809575382a630ee9a`; baixado pelo responsável em 2026-11-13 de https://virtualembryo.ai/challenge/data | mouse, região cardíaca; 53.742 células | E9.5 | oficial | treino e validação local da Task 2 (E114+) | sim | PERMITIDO |
| D020 | Challenge Task 2 (MERFISH 3D) — embrião E6.75 (treino; 498 genes) | `data/T2/E6.75.h5ad`, SHA-256 `ab58b9217d1b9a18b0181f498475a9eb821ac2c92ab2b7e45a623da0e4fffe70`; baixado pelo responsável em 2026-11-13 de https://virtualembryo.ai/challenge/data | mouse, embrião inteiro; 7.093 células | E6.75 | oficial | treino e validação local da Task 2 (E114+) | sim | PERMITIDO |
| D021 | Challenge Task 2 (MERFISH 3D) — embrião E7.25 (treino; 498 genes) | `data/T2/E7.25.h5ad`, SHA-256 `c34192a31036b783b97ce1877ac50fc920b39faa3e00dc3c637b3e7e04255ee6`; baixado pelo responsável em 2026-11-13 de https://virtualembryo.ai/challenge/data | mouse, embrião inteiro; 13.295 células | E7.25 | oficial | treino e validação local da Task 2 (E114+) | sim | PERMITIDO |
| D022 | Challenge Task 2 (MERFISH 3D) — embrião E8.0 (treino; 500 genes) | `data/T2/E8.0.h5ad`, SHA-256 `17530e23fbfa6a139ff68d0353a489d83790f5b60f036b7d2f58303a1ff8a810`; baixado pelo responsável em 2026-11-13 de https://virtualembryo.ai/challenge/data | mouse, embrião inteiro; 31.671 células | E8.0 | oficial | treino e validação local da Task 2 (E115+) | sim | PERMITIDO |
| D023 | Challenge Task 3 (MERFISH 3D) — Mab21l2 KO E9.5 (treino) | `data/T3/E9.5_mab21l2_ko.h5ad`, SHA-256 `5b1668ab982e64f7683fbf5f905218fab311c63548de5f5bc18a74f9d4d357e0`; baixado pelo responsável em 2026-11-13 de https://virtualembryo.ai/challenge/data | mouse, KO condicional, região cardíaca; 50.294 células, 500 genes (mesma ordem do WT) | E9.5 | oficial | treino e diagnóstico da Task 3 (E120+); referência WT = D019 | sim | PERMITIDO |
| D024 | Challenge Task 3 — Gata4 KO E8.75, réplica 1 (validação `T3:gata4`; Mesp1-Cre; Gata4 F/F; Gata6 F/+) | `data/T3/E8.75_gata4_ko_1.h5ad`, SHA-256 `3805715d25c85873a8c51c86be44e8e42affaec0557e1b05f9d99db2ef976cad`; idem D023 | mouse; 42.257 células; lâmina M164 | E8.75 | oficial | diagnóstico e avaliação local da Task 3 (E120); referência WT = D018 | sim | PERMITIDO_POR_DECISAO_DO_RESPONSAVEL (2026-11-19: liberado para treino e validação local da Task 3, E123+; regras §10: uso das respostas de validação só para preparar previsões P3) |
| D025 | Challenge Task 3 — Gata4 KO E8.75, réplica 2 (validação `T3:gata4`) | `data/T3/E8.75_gata4_ko_2.h5ad`, SHA-256 `1760657da7c477c4bf986352fdf1a066bb6a5fe995f1b9deca8ee859722074e4`; idem D023 | mouse; 46.396 células; lâmina M164 | E8.75 | oficial | idem D024 | sim | idem D024 (liberado em 2026-11-19) |
| D026 | Painéis oficiais da Task 3 (`T3__bcatenin.genes.txt`, `T3__gata4.genes.txt`) | https://virtualembryo.ai/challenge/panels/ , baixados pelo agente em 2026-11-19 em `data/T3/panels/`; SHA-256 dos dois arquivos `bf40079bfb50c78d9360905156bd7fd8b39e711ad0cc44866e6dac3f7e9999fa` (idênticos) | lista de 500 genes (sem expressão) | — | oficial | ordem de `var_names` das submissões T3; idêntica à ordem dos arquivos D018/D023–D025 (verificado) | sim | PERMITIDO |
| D027 | Submissões E12.5 (T1:test) de outros participantes, cedidas ao responsável | `data/outros_participants/bahia.h5ad` (time Foo_fighters_04; 3.500 × 32.285; SHA-256 `7b0c158c…8a279`) e `data/outros_participants/daniel.h5ad` (time daniel0; 1.000 × 32.285; SHA-256 `1a171f81…04a4`); recebidos pelo responsável (bahia em 2026-11-17) | previsões (não são dados medidos) | E12.5 previsto | arquivos de previsão de terceiros | **só análise pós-competição** (E128: reservatório de células e arquivos a pontuar contra pseudo-gabaritos); não entram em treino nem em submissão; não enviar a serviços externos | cedidos pelos autores ao responsável | PERMITIDO (pós-competição, uso interno) |

Situações permitidas:

- `PERMITIDO`
- `PENDENTE`
- `BLOQUEADO_POR_ESTAGIO`
- `BLOQUEADO_POR_LICENCA`
- `BLOQUEADO_POR_PROVENIENCIA`
- `USO_APENAS_EXPLORATORIO_NAO_SUBMISSAO`
- `PERMITIDO_POR_DECISAO_DO_RESPONSAVEL`

### Decisão explícita sobre M001

Em 2026-09-24, o responsável aceitou formalmente o risco residual de proveniência e autorizou M001 para a candidata de submissão. A documentação pública descreve pré-treino em aproximadamente 1,8 milhão de células cardíacas normais do CellxGene Census; o hash, repositório e licença estão registrados acima. Não existe manifesto completo das células/estudos e, portanto, esta decisão não equivale a afirmar proveniência perfeita ou integralmente auditada. Artefatos novos não devem ser marcados automaticamente como não submetíveis apenas por derivarem de M001; continuam sujeitos às demais regras de dados, contrato e validação.

## 4. Checklist por dataset

- [ ] URL e versão registradas.
- [ ] Licença compatível.
- [ ] Organismo e tecido conhecidos.
- [ ] Estágio ou intervalo conhecido.
- [ ] Conversão de estágio documentada quando necessário.
- [ ] Ausência de E10.5/E12.5 confirmada.
- [ ] Janela proibida filtrada.
- [ ] Lista de genes registrada.
- [ ] Normalização registrada.
- [ ] Batch/replicatas registrados.
- [ ] Forma de entrada no modelo descrita.

## 5. Checklist por modelo pré-treinado

- [ ] Nome exato do checkpoint.
- [ ] Hash/versão.
- [ ] Repositório e licença.
- [ ] Descrição do corpus de pré-treinamento.
- [ ] Lista ou intervalo de estágios embrionários auditado.
- [ ] Possível presença da janela proibida investigada.
- [ ] Uso permitido confirmado ou modelo bloqueado.
- [ ] Função no pipeline registrada: encoder, embedding auxiliar ou baseline.

O projeto decidiu não utilizar Mouse Geneformer ou outro foundation model na nova abordagem. Referências a modelos anteriores podem permanecer no histórico do repositório, mas não devem entrar neste pipeline.

### Auditoria da série D003–D011

Os nove arquivos foram fornecidos e selecionados localmente pelo responsável. Todos têm exatamente 32.285 genes na ordem oficial (SHA-256 da sequência `807549e15be019899fa83cbab864bec87ad278f60c272e39819c7302cc2285b8`), valores `float32` finitos e não negativos e metadado `uns['log1p']`. Em amostra determinística de até 128 células por arquivo, `sum(expm1(X), genes)` é 10.000 com erro de arredondamento, confirmando `log1p(CP10k)`. Não há IDs `obs_names` ou `cell_velocyto_loom` repetidos entre os arquivos; tampouco há `obs_names` em comum com D001/D002. A filtragem local reteve apenas quatro rótulos mesodérmicos/cardiogênicos e não veio acompanhada de manifesto de transformação; por isso o uso é restrito aos experimentos exploratórios autorizados e essa seleção não deve ser confundida com o atlas integral.

## 6. Dados derivados

Artefatos derivados devem guardar:

- IDs das fontes;
- parâmetros de filtragem;
- genes removidos ou agrupados;
- seed;
- versão do código;
- data da geração;
- shape e dtype;
- hash ou manifesto dos arquivos de origem.

## 7. Observação sobre pré-processamento

O arquivo final precisa conter os 32.285 genes. Filtros de baixa variância ou agrupamentos de genes podem ser usados internamente, mas o decoder e a exportação devem restaurar a matriz completa na ordem oficial. Genes descartados do encoder não podem simplesmente desaparecer da submissão.
