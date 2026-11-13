"""E077: validação, diagnósticos e UMAP/PCA dos rollouts E12.5 (γ 3/3, 3/2, 3/1, 2/2). Só análise.

Embedding ajustado SOMENTE em células reais (E8.5/E9.5/E10.5, 3.000 de cada): log1p(CP10k) → 512 genes e
padronização de treino do E075 → PCA(50) → UMAP(random_state fixo). Células previstas entram só por .transform().

    uv run --no-sync python -m src.scripts.analyze_e077_rollout_umap
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import umap
from sklearn.decomposition import PCA

from src.m0_contract import validate_task1_output
from src.scripts.run_e028_official_only import read_partition
from src.scripts.run_e076_gamma_rollout_proxy import stored_max

P = Path("outputs/population_transformer")
OUT = P / "E077"
COMBOS = {"3/3": P / "E075/run", "3/2": OUT / "g3_g2", "3/1": OUT / "g3_g1", "2/2": OUT / "g2_g2"}
STAGES = {"E8.5": "data/E85.h5ad", "E9.5": "data/E95.h5ad", "E10.5": "data/E105.h5ad"}
SEED = 2077


def e075_gene_standardization(seed=42, train=1024, val=256, genes_n=512):
    """Mesma seleção de genes e padronização de treino do E075 (encoder-stages e85_e95_e105)."""
    parts = [read_partition(Path("data/E85.h5ad"), (train, val, 2048), seed)[0][0][0],
             read_partition(Path("data/E95.h5ad"), (train, val, 512), seed + 1)[0][0][0],
             read_partition(Path("data/E105.h5ad"), (train, val, 1), seed + 2)[0][0][0]]
    stacked = np.concatenate(parts); variance = stacked.var(0)
    sel = np.sort(np.argpartition(variance, -genes_n)[-genes_n:])
    return sel, stacked[:, sel].mean(0), stacked[:, sel].std(0) + 1e-4


def diag(X, real_max):
    counts = np.expm1(X.astype(np.float64)); share = counts.max(1) / counts.sum(1)
    return {"pct_cells_gene_above_E10.5_max": 100 * float((X.max(1) > real_max).mean()),
            "pct_zeros_matrix": 100 * float((X == 0).mean()),
            "median_pct_zeros_per_cell": 100 * float(np.median((X == 0).mean(1))),
            "top_gene_share_median_pct": 100 * float(np.median(share)),
            "top_gene_share_p90_pct": 100 * float(np.quantile(share, .9)),
            "nonzero_median": float(np.median(X[X > 0])), "mean_genes_detected": float((X > 0).sum(1).mean()),
            "cells": int(X.shape[0])}


def main() -> None:
    real_max = stored_max("data/E105.h5ad")
    genes = ad.read_h5ad("data/E85.h5ad", backed="r").var_names.to_numpy(str)
    rng = np.random.default_rng(SEED)
    real = {s: read_partition(Path(p), (5000, 1, 1), SEED)[0][0][0] for s, p in STAGES.items()}
    table = {f"{s} real": diag(X, real_max) for s, X in real.items()}
    validation, pred = {}, {}
    for combo, d in COMBOS.items():
        e115 = np.asarray(ad.read_h5ad(d / "e11_5_pred_5000.h5ad").X)
        a = ad.read_h5ad(d / "e12_5_rollout_small_zero_0_1500.h5ad"); e125 = np.asarray(a.X)
        contract = validate_task1_output(a, genes, min_cells=638, max_cells=5118)
        f = d / "e12_5_rollout_small_zero_0_1500.h5ad"
        validation[combo] = contract | {"path": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                                        "finite": bool(np.isfinite(e125).all()), "nonneg": bool((e125 >= 0).all()),
                                        "gene_order_official": bool(np.array_equal(a.var_names.to_numpy(str), genes))}
        table[f"E11.5 pred {combo}"] = diag(e115, real_max); table[f"E12.5 pred {combo}"] = diag(e125, real_max)
        pred[combo] = {"E11.5": e115[np.sort(rng.choice(len(e115), 1500, replace=False))], "E12.5": e125}
    # Igualdade das matrizes E11.5 com γ1=3 (3/3 do E075, 3/2, 3/1): o arquivo difere só no uns.
    full = {c: np.asarray(ad.read_h5ad(COMBOS[c] / "e11_5_pred_5000.h5ad").X) for c in ("3/3", "3/2", "3/1")}
    same = {c: bool(np.array_equal(full["3/3"], full[c])) for c in ("3/2", "3/1")}; del full

    sel, mean, scale = e075_gene_standardization()
    z = lambda X: ((X[:, sel] - mean) / scale).astype(np.float32)
    real_fit = {s: X[np.sort(rng.choice(len(X), 3000, replace=False))] for s, X in real.items()}
    pca = PCA(50, random_state=0).fit(np.concatenate([z(X) for X in real_fit.values()]))
    real_pc = {s: pca.transform(z(X)) for s, X in real_fit.items()}
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=0).fit(np.concatenate(list(real_pc.values())))
    real_um = dict(zip(real_pc, np.split(reducer.embedding_, np.cumsum([len(v) for v in real_pc.values()])[:-1])))
    emb = {"umap": {"real": real_um, "pred": {}}, "pca": {"real": {s: v[:, :2] for s, v in real_pc.items()}, "pred": {}}}
    for combo, d in pred.items():
        for st, X in d.items():
            pc = pca.transform(z(X))
            emb["pca"]["pred"][(combo, st)] = pc[:, :2]; emb["umap"]["pred"][(combo, st)] = reducer.transform(pc)

    grays = {"E8.5": "#c8c8c8", "E9.5": "#8c8c8c", "E10.5": "#3c3c3c"}
    stage_cols = {"E8.5": "#1b9e77", "E9.5": "#7570b3", "E10.5": "#d95f02"}
    centroids = {}
    for kind, e in emb.items():
        fig, axes = plt.subplots(2, 2, figsize=(12, 11), sharex=True, sharey=True)
        for ax, combo in zip(axes.ravel(), COMBOS):
            for s, v in e["real"].items(): ax.scatter(v[:, 0], v[:, 1], s=2, c=grays[s], label=f"{s} real", rasterized=True)
            for st, col in (("E11.5", "#1f77ff"), ("E12.5", "#e3001b")):
                v = e["pred"][(combo, st)]; ax.scatter(v[:, 0], v[:, 1], s=3, c=col, alpha=.7, label=f"{st} prev.", rasterized=True)
            ax.set_title(f"γ passo1/passo2 = {combo}"); ax.legend(markerscale=4, fontsize=8, loc="best")
        fig.suptitle(f"E077 — {kind.upper()} ajustado só em células reais; previstas por transform()")
        fig.tight_layout(); fig.savefig(OUT / f"e077_{kind}_grid.png", dpi=130); plt.close(fig)
        fig, ax = plt.subplots(figsize=(6.5, 6))
        for s, v in e["real"].items(): ax.scatter(v[:, 0], v[:, 1], s=2, c=stage_cols[s], label=s, rasterized=True)
        ax.set_title(f"E077 — {kind.upper()}, só estágios reais"); ax.legend(markerscale=4)
        fig.tight_layout(); fig.savefig(OUT / f"e077_{kind}_real_only.png", dpi=130); plt.close(fig)
        centroids[kind] = {**{f"{s} real": v.mean(0).round(3).tolist() for s, v in e["real"].items()},
                           **{f"{st} {c}": v.mean(0).round(3).tolist() for (c, st), v in e["pred"].items()}}
    report = {"real_max_E10.5": real_max, "table": table, "validation_e125": validation,
              "e115_matrix_identical_to_e075_g3": same, "pca_explained_variance_2": pca.explained_variance_ratio_[:2].round(4).tolist(),
              "centroids": centroids, "seed": SEED}
    (OUT / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    rows = list(next(iter(table.values())))
    md = ["| Métrica | " + " | ".join(table) + " |", "|---" * (len(table) + 1) + "|"]
    md += [f"| {r} | " + " | ".join(f"{t[r]:.2f}" if isinstance(t[r], float) else str(t[r]) for t in table.values()) + " |" for r in rows]
    (OUT / "table.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); print(json.dumps({k: report[k] for k in ("validation_e125", "e115_matrix_identical_to_e075_g3", "pca_explained_variance_2", "centroids")}, indent=1))


if __name__ == "__main__":
    main()
