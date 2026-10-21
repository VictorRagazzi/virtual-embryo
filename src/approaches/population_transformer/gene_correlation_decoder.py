"""E049: per-gene slopes on top-k correlated input genes for non-input expressed entries."""

from __future__ import annotations

import time

import numpy as np


def _standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    centered = x - x.mean(0)
    std = centered.std(0)
    valid = std > 1e-12
    z = np.zeros_like(centered)
    z[:, valid] = centered[:, valid] / std[valid]
    return z, valid


def _topk_partners(train_sel: np.ndarray, train_other: np.ndarray, k: int, block: int = 2048) -> np.ndarray:
    """Indices (into the selected columns) of the k largest |Pearson| per other gene, shape (G, k).

    Genes with zero variance get -1 rows. Computed in gene blocks to bound memory.
    """
    zs, valid_s = _standardize(train_sel)
    n = len(train_sel)
    k = min(k, train_sel.shape[1])
    out = np.full((train_other.shape[1], k), -1, dtype=np.int64)
    for start in range(0, train_other.shape[1], block):
        zg, valid_g = _standardize(train_other[:, start:start + block])
        corr = np.abs(zs.T @ zg) / n  # (S, B)
        corr[~valid_s] = -1.0
        top = np.argpartition(-corr, k - 1, axis=0)[:k].T  # (B, k)
        out[start:start + block][valid_g] = top[valid_g]
    return out


def _ridge(x: np.ndarray, y: np.ndarray, ridge: float) -> tuple[np.ndarray, float]:
    xm, ym = x.mean(0), y.mean()
    xc = x - xm
    gram = xc.T @ xc
    gram.flat[:: gram.shape[0] + 1] += ridge
    coef = np.linalg.solve(gram, xc.T @ (y - ym))
    return coef, float(ym - xm @ coef)


def fit_correlation_slopes_full(train_expr, val_expr, selected, k=10, ridge=1.0, min_cells=20,
                                train_split: int | None = None):
    """See `fit_correlation_slopes`; also returns details (top-k partners, validation R2)."""
    start_time = time.time()
    selected = np.asarray(selected, dtype=np.int64)
    n_genes = train_expr.shape[1]
    other = np.setdiff1d(np.arange(n_genes), selected)
    train_sel = np.asarray(train_expr[:, selected], dtype=np.float64)
    val_sel = np.asarray(val_expr[:, selected], dtype=np.float64)
    partners = _topk_partners(train_sel, np.asarray(train_expr[:, other], dtype=np.float32), k)
    kk = partners.shape[1]
    W = np.zeros((len(selected), n_genes), dtype=np.float32)
    r2 = np.zeros(n_genes, dtype=np.float64)
    topk = np.full((n_genes, kk), -1, dtype=np.int64)
    raw = {name: np.zeros((n_genes, kk)) for name in ("all", "e85", "e95")}
    raw_ok = {name: np.zeros(n_genes, dtype=bool) for name in raw}
    splits = {"all": slice(None)}
    if train_split is not None:
        splits |= {"e85": slice(0, train_split), "e95": slice(train_split, None)}
    n_fit = 0
    for j, g in enumerate(other):
        idx = partners[j]
        if (idx < 0).any():
            continue
        topk[g] = idx
        y_all = np.asarray(train_expr[:, g], dtype=np.float64)
        for name, sl in splits.items():
            y = y_all[sl]
            pos = y > 0
            if pos.sum() < min_cells:
                continue
            coef, intercept = _ridge(train_sel[sl][pos][:, idx], y[pos], ridge)
            raw[name][g], raw_ok[name][g] = coef, True
            if name == "all":
                yv = np.asarray(val_expr[:, g], dtype=np.float64)
                vpos = yv > 0
                score = 0.0
                if vpos.sum() >= max(min_cells / 4, 1):
                    sst = float(((yv[vpos] - yv[vpos].mean()) ** 2).sum())
                    if sst > 0:
                        sse = float(((yv[vpos] - (val_sel[vpos][:, idx] @ coef + intercept)) ** 2).sum())
                        score = 1.0 - sse / sst
                r2[g] = score
                W[idx, g] = (coef * np.clip(score, 0, 1)).astype(np.float32)
                n_fit += 1
    fitted = raw_ok["all"]
    r2f = r2[fitted]
    report = {"n_genes_total": int(n_genes), "n_non_selected": int(len(other)), "n_fitted": int(n_fit),
              "k": int(kk), "ridge": float(ridge), "min_cells": int(min_cells),
              "r2_validation_quantiles": {f"q{int(q * 100):02d}": float(np.quantile(r2f, q)) if len(r2f) else 0.0
                                          for q in (.05, .25, .5, .75, .95)},
              "n_r2_gt_0.05": int((r2f > 0.05).sum()), "n_r2_gt_0.2": int((r2f > 0.2).sum())}
    if train_split is not None:
        both = raw_ok["e85"] & raw_ok["e95"] & (r2 > 0.05)
        if both.sum() > 1:
            a, b = raw["e85"][both].ravel(), raw["e95"][both].ravel()
            sa, sb = np.sign(a), np.sign(b)
            report["stability_e85_vs_e95"] = {
                "n_genes": int(both.sum()),
                "coefficient_correlation": float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None,
                "sign_agreement": float((sa == sb).mean())}
        else:
            report["stability_e85_vs_e95"] = {"n_genes": int(both.sum())}
    report["seconds"] = float(time.time() - start_time)
    return W, report, {"topk": topk, "r2": r2}


def fit_correlation_slopes(train_expr, val_expr, selected, k=10, ridge=1.0, min_cells=20,
                           train_split: int | None = None):
    """Return (W[len(selected), n_genes], report). `train_split` = n E8.5 rows, for stability only."""
    W, report, _ = fit_correlation_slopes_full(train_expr, val_expr, selected, k, ridge, min_cells, train_split)
    return W, report


def correlation_preservation(matrices: dict[str, np.ndarray], reference: np.ndarray, selected, details,
                             max_genes: int = 500, seed: int = 0) -> dict:
    """Median |corr_generated(g, A) - corr_reference(g, A)| over top-k partners A, per mode."""
    selected = np.asarray(selected, dtype=np.int64)
    candidates = np.flatnonzero((details["r2"] > 0.05) & (details["topk"][:, 0] >= 0))
    rng = np.random.default_rng(seed)
    if len(candidates) > max_genes:
        candidates = np.sort(rng.choice(candidates, max_genes, replace=False))
    def corr(matrix, g, partners):
        y = np.asarray(matrix[:, g], dtype=np.float64)
        x = np.asarray(matrix[:, selected[partners]], dtype=np.float64)
        yc, xc = y - y.mean(), x - x.mean(0)
        den = np.sqrt((yc ** 2).sum() * (xc ** 2).sum(0))
        with np.errstate(invalid="ignore", divide="ignore"):
            return (yc @ xc) / den
    result = {"n_genes": int(len(candidates))}
    for name, matrix in matrices.items():
        diffs = [np.abs(corr(matrix, g, details["topk"][g]) - corr(reference, g, details["topk"][g])) for g in candidates]
        result[name] = {"median_abs_delta_corr": float(np.nanmedian(np.concatenate(diffs))) if diffs else None}
    return result
