"""Composição nos 4 grupos (coração / sangue / ao redor / ambíguos) para a apresentação final.

Real E8.5/E9.5/E10.5: rótulo oficial (obs['celltype']), todas as células.
Submissões E12.5: kNN do E094 (outputs/population_transformer/E094/knn_full.joblib), mesmo mapa do E086.
Só leitura; não treina, não pontua, não altera arquivos de data/.
"""
from pathlib import Path
import csv, sys
import anndata as ad, joblib, numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.scripts.e086_celltype_knn import to_class, CLASSES

OUT = Path(__file__).resolve().parent / 'data' / 'composicao.csv'
rows = []
for name, path in [('E8.5 real', 'data/E85.h5ad'), ('E9.5 real', 'data/E95.h5ad'), ('E10.5 real', 'data/E105.h5ad')]:
    a = ad.read_h5ad(ROOT / path, backed='r'); c = to_class(a.obs['celltype'].astype(str).values)
    rows.append((name, 'rotulo oficial', len(c), c)); a.file.close()
clf = joblib.load(ROOT / 'outputs/population_transformer/E094/knn_full.joblib')['classifier']
for name, path in [('1a submissao (E080)', 'outputs/population_transformer/E080/prod_g1_g1_p15_none/e12_5_rollout_small_zero_0_1500.h5ad'),
                   ('2a submissao (E110 g2)', 'outputs/population_transformer/E110/prod_nofrz_g2_s15/e12_5_E110_nofrz_g2_s15_1500.h5ad'),
                   ('extra (E094)', 'outputs/population_transformer/E094/e12_5_mid15_knnfull_cut03_1500.h5ad')]:
    a = ad.read_h5ad(ROOT / path); x = a.X.toarray() if hasattr(a.X, 'toarray') else np.asarray(a.X)
    c = to_class(clf.predict(x)); rows.append((name, 'kNN E094', len(c), c))
with OUT.open('w', newline='') as f:
    w = csv.writer(f); w.writerow(['populacao', 'fonte', 'n', *CLASSES])
    for name, src, n, c in rows:
        w.writerow([name, src, n, *[round(100 * float((c == k).mean()), 2) for k in CLASSES]])
print(OUT.read_text())
