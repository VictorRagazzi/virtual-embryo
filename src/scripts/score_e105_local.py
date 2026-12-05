"""Score E10.5 predictions locally against the released E10.5 data with the official veckit functions.

Reproduces the server's T1:val board exactly (all six official anchors and E060/E061/E062 LB components to
4 decimals): each stage is subsampled to 10% with np.sort(default_rng(0).choice(n, round(0.1 n), replace=False))
(E9.5 -> 1706 reference cells), and the target is the first half of split_half(2498, seed=0) (1249 cells);
the other half is the ceiling. --full scores against the whole released files instead (not the LB).

Memory-lean variant of veckit.score(task="T1"): target/reference are loaded once for all predictions;
the cell-type probe and constraint metrics are skipped (not part of the headline); Mann-Whitney runs in
gene chunks (column-wise independent, so p-values are identical) and target-vs-reference DE is cached.
The original veckit.score on the full E10.5 (24,979 cells) peaked at ~27 GB and OOM-killed WSL.

    uv run python -m src.scripts.score_e105_local --out-dir DIR name=path.h5ad [name=path.h5ad ...]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.stats

import score_h5ad as S
from common import core_metrics as cm

WEIGHTS = {"de_score": 0.25, "de_direction": 0.25, "mmd_u": 0.30, "variogram": 0.20}
# Official Task 1 anchors (virtualembryo.ai/challenge/evaluation?task=1&section=scoring): (floor, ceiling, lower_is_better)
ANCHORS = {"de_score": (0.0, 0.8464, False), "de_direction": (0.0, 0.7901, False),
           "mmd_u": (0.08359, 0.00406, True), "variogram": (0.005219, 0.000158, True)}
CHUNK = 500
_mwu = scipy.stats.mannwhitneyu


def _chunked_mwu(A, B, axis=0, alternative="two-sided"):
    parts = [_mwu(A[:, s:s + CHUNK], B[:, s:s + CHUNK], axis=0, alternative=alternative)
             for s in range(0, A.shape[1], CHUNK)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


scipy.stats.mannwhitneyu = _chunked_mwu  # de_genes imports it from scipy.stats at call time
_de_cache: dict = {}
_de_genes = cm.de_genes


def _cached_de_genes(X_cond, X_ref, *a, **k):
    key = (id(X_cond), id(X_ref))
    if key not in _de_cache:
        _de_cache[key] = _de_genes(X_cond, X_ref, *a, **k)
    return _de_cache[key]


cm.de_genes = _cached_de_genes


def server_subsample(n, frac=0.1, seed=0):
    """Server-side stage subsample (sorted 10% without replacement)."""
    return np.sort(np.random.default_rng(seed).choice(n, int(round(frac * n)), replace=False))


def lb_scale(metrics, anchors=ANCHORS):
    """Official skill per component (x100) and the weighted headline."""
    out = {k: 100 * cm.skill(metrics[k], f, c, lower_is_better=low) for k, (f, c, low) in anchors.items()}
    out["total"] = sum(WEIGHTS[k] * out[k] for k in WEIGHTS)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="data/E105.h5ad")
    parser.add_argument("--reference", default="data/E95.h5ad")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--full", action="store_true", help="score against the full released files (not the LB board)")
    parser.add_argument("jobs", nargs="+", help="name=path.h5ad")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ref_X, _, _, ref_A = S._prediction(Path(args.reference), None, need_coords=False, allow_reorder=False)
    genes = [str(g) for g in ref_A.var_names]
    del ref_A
    true_X, _, _, _ = S._prediction(Path(args.target), genes, need_coords=False, allow_reorder=False)
    if not args.full:
        ref_X = ref_X[server_subsample(ref_X.shape[0])]
        true_X = true_X[server_subsample(true_X.shape[0])]
        true_X = true_X[cm.split_half(true_X.shape[0], 0)[0]]
    print(f"loaded target {true_X.shape} reference {ref_X.shape} in {time.time() - t0:.0f}s", flush=True)

    for name, path in (j.split("=", 1) for j in args.jobs):
        t = time.time()
        same = Path(path).resolve() == Path(args.reference).resolve()  # copy_last = the (subsampled) reference
        pred_X = ref_X if same else S._prediction(Path(path), genes, need_coords=False, allow_reorder=False)[0]
        de = cm.de_score(pred_X, true_X, ref_X)
        m = {"de_score": round(de["score"], 4), "de_direction": round(cm.de_direction(pred_X, true_X, ref_X), 4),
             "mmd_u": round(cm.mmd_unbiased(pred_X, true_X, seed=args.seed), 5),
             "variogram": round(cm.variogram_score(pred_X, true_X, seed=args.seed), 6),
             "_de_raw": de["raw"], "_de_chance": de["chance"], "_n_up": de["n_up"], "_n_dn": de["n_dn"]}
        rec = {"name": name, "path": path, "target": args.target, "reference": args.reference, "seed": args.seed,
               "board": "full" if args.full else "server_T1_val", "ref_cells": int(ref_X.shape[0]),
               "truth_cells": int(true_X.shape[0]),
               "pred_cells": int(pred_X.shape[0]), "metrics": m, "lb_scale": lb_scale(m),
               "seconds": round(time.time() - t, 1)}
        (args.out_dir / f"{name}.json").write_text(json.dumps(rec, indent=1))
        print(name, m, {k: round(v, 2) for k, v in rec["lb_scale"].items()}, f"{rec['seconds']}s", flush=True)
        del pred_X


if __name__ == "__main__":
    main()
