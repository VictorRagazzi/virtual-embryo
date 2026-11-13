"""E086b: braço intermediário do filtro de dissecção (tecido ao redor com peso 0,15; demais 1).

Reusa o classificador em cache do E086 (`phase1.joblib`) e as 5.000 células de `E086/gen5000`; mesmo sorteio
(`draw_arm`, seed 42) e mesmas validações dos braços do E086. Só acrescenta `arms/mid15`, sem tocar nos outros.

    uv run --no-sync python -m src.scripts.run_e086b_mid_arm
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import anndata as ad
import joblib
import numpy as np

from src.m0_contract import validate_task1_output
from src.scripts.e078_fixes import globin_index, globin_share
from src.scripts.e086_celltype_knn import CLASSES, draw_arm, to_class

OUT = Path("outputs/population_transformer/E086")
GEN = OUT / "gen5000/e12_5_rollout_small_zero_0_5000.h5ad"
WEIGHTS = {"surrounding": 0.15, "ambiguous": 1.0, "cardiac": 1.0, "blood": 1.0}


def main() -> None:
    _, genes, final, _ = joblib.load(OUT / "phase1.joblib")
    src = ad.read_h5ad(GEN); X = np.asarray(src.X)
    assert X.dtype == np.float32 and np.array_equal(src.var_names.to_numpy(str), genes)
    cls = to_class(final.predict(X))
    rows = draw_arm(cls, WEIGHTS, 1500, 42)
    a = ad.AnnData(X[rows].copy(), obs=src.obs.iloc[rows].copy(), var=src.var.copy()); a.var_names = src.var_names
    a.obs_names = [f"E12.5_dissect_mid15_{i}" for i in range(a.n_obs)]
    a.uns.update(dict(src.uns)); a.uns["dissection_filter"] = {"weights": WEIGHTS, "classifier": "E086 kNN"}
    contract = validate_task1_output(a, genes, min_cells=638, max_cells=5118)
    d = OUT / "arms/mid15"; d.mkdir(parents=True, exist_ok=True)
    path = d / "e12_5_dissection_mid15_1500.h5ad"; a.write_h5ad(path, compression="gzip")
    chk = ad.read_h5ad(path); M = np.asarray(chk.X)
    lab = final.predict(M); c = to_class(lab)
    s = globin_share(M, globin_index(genes)); counts = np.expm1(M.astype(np.float64)); frac = counts.max(1) / counts.sum(1)
    fine = {k: round(100 * v / len(lab), 2) for k, v in zip(*np.unique(lab, return_counts=True))}
    rep = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "weights": WEIGHTS,
           "contract": contract, "shape": list(M.shape), "float32": M.dtype == np.float32,
           "finite": bool(np.isfinite(M).all()), "nonneg": bool((M >= 0).all()), "obs_columns": list(chk.obs.columns),
           "gene_order_equal_source": bool(np.array_equal(chk.var_names.to_numpy(str), src.var_names.to_numpy(str))),
           "composition_class_pct": {k: round(100 * float((c == k).mean()), 2) for k in CLASSES},
           "fine_labels_pct": dict(sorted(fine.items(), key=lambda kv: -kv[1])),
           "fine_labels_gt1pct": int(sum(v > 1 for v in fine.values())),
           "pct_blood_ge5": 100 * float((s >= .05).mean()), "pct_blood_ge20": 100 * float((s >= .20).mean()),
           "zero_fraction": float((M == 0).mean()), "median_detected_genes": float(np.median((M > 0).sum(1))),
           "top_gene_share_median": float(np.median(frac)), "top_gene_share_p90": float(np.quantile(frac, .9))}
    (OUT / "report_mid15.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "fine_labels_pct"}, indent=1, default=str))
    print(list(rep["fine_labels_pct"].items())[:15])


if __name__ == "__main__":
    main()
