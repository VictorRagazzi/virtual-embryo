"""E053: per-gene predicted marginals and quantile mapping of the generator output (post-processing).

The Transformer is untouched. For each gene, a target marginal (mixture over groups of expressed fraction and
expressed values, optionally shifted by the predicted mean change) is built and the values of the generator output
are replaced by the quantiles of that marginal, preserving the cell rank of the output at each gene.
"""

from __future__ import annotations

import numpy as np

EPS = np.float32(1e-6)


def _group_stats(x: np.ndarray, rows: np.ndarray):
    sub = np.asarray(x[rows], dtype=np.float64)
    pos = sub > 0
    n_pos = pos.sum(0)
    pi = pos.mean(0)
    m = np.where(n_pos > 0, sub.sum(0) / np.maximum(n_pos, 1), 0.0)
    return pi, m, pi * m


def calibrate_split_alpha(x85, labels85, x95, labels95, n_groups, n_bins=5, min_cells=10) -> dict:
    """alpha per quintile of mu85: share of the mean change carried by the expressed fraction."""
    labels85 = np.asarray(labels85); labels95 = np.asarray(labels95)
    frac, total, mu85s = [], [], []
    for g in range(n_groups):
        r85, r95 = np.flatnonzero(labels85 == g), np.flatnonzero(labels95 == g)
        if len(r85) < min_cells or len(r95) < min_cells:
            continue
        p85, m85, mu85 = _group_stats(x85, r85)
        p95, _, mu95 = _group_stats(x95, r95)
        frac.append((p95 - p85) * m85); total.append(mu95 - mu85); mu85s.append(mu85)
    if not frac:
        raise ValueError("no group with enough cells in both stages")
    frac, total, mu85 = (np.concatenate(a) for a in (frac, total, mu85s))
    pos = mu85 > 0
    edges = np.quantile(mu85[pos], np.linspace(0, 1, n_bins + 1)) if pos.any() else np.zeros(n_bins + 1)
    index = np.clip(np.searchsorted(edges[1:-1], mu85[pos], side="right"), 0, n_bins - 1)
    alphas, counts = [], []
    f_p, t_p = frac[pos], total[pos]
    for b in range(n_bins):
        sel = index == b
        denom = float((t_p[sel] ** 2).sum())
        alphas.append(float(np.clip((f_p[sel] * t_p[sel]).sum() / denom, 0, 1)) if denom > 0 else 1.0)
        counts.append(int(sel.sum()))
    return {"bin_edges": [float(e) for e in edges], "alpha": alphas, "bin_counts": counts,
            "alpha_zero_mu": 1.0, "n_pairs_mu_zero": int((~pos).sum()), "n_pairs": int(len(mu85)),
            "n_bins": n_bins, "min_cells": min_cells}


def predict_group_marginals(source, source_labels, groups, delta_mu=None, alpha=None, eps=EPS):
    """Per supported group: dict(pi, m, pi_new, m_new, m_base). delta_mu: {group: (genes,)} or None (composition only)."""
    source = np.asarray(source)
    n_genes = source.shape[1]
    pos_all = source > 0
    n_pos_all = pos_all.sum(0)
    glob_mean = np.where(n_pos_all > 0, np.where(pos_all, source, 0).sum(0, dtype=np.float64) / np.maximum(n_pos_all, 1), 0.0)
    m_ref = np.zeros(n_genes)
    for start in range(0, n_genes, 4096):  # median of expressed values per gene
        block = np.where(pos_all[:, start:start + 4096], source[:, start:start + 4096], np.nan).astype(np.float64)
        with np.errstate(all="ignore"):
            med = np.nanmedian(block, axis=0) if block.size else block
        m_ref[start:start + 4096] = np.nan_to_num(med, nan=0.0)
    out = {}
    for g in groups:
        rows = np.flatnonzero(np.asarray(source_labels) == g)
        pi, m, mu = _group_stats(source, rows)
        m_base = np.where(pi > 0, m, glob_mean)
        if delta_mu is None:
            out[int(g)] = dict(pi=pi, m=m, pi_new=pi.copy(), m_new=m_base.copy(), m_base=m_base)
            continue
        d = np.asarray(delta_mu[g], dtype=np.float64)
        a = np.ones(n_genes)
        posmu = mu > 0
        if alpha is not None and posmu.any():
            edges = np.asarray(alpha["bin_edges"])
            b = np.clip(np.searchsorted(edges[1:-1], mu[posmu], side="right"), 0, len(alpha["alpha"]) - 1)
            a[posmu] = np.asarray(alpha["alpha"])[b]
        pi_new = np.clip(pi + a * d / np.maximum(m, eps), 0, 1)
        zero_m = m == 0
        with np.errstate(all="ignore"):
            fill = np.where(m_ref > 0, np.clip(d / np.where(m_ref > 0, m_ref, 1), 0, 1), 0.0)
        pi_new = np.where(zero_m, np.where(d > 0, fill, 0.0), pi_new)
        with np.errstate(all="ignore"):
            m_new = np.where(pi_new > 0, np.maximum((pi * m + d) / np.where(pi_new > 0, pi_new, 1), 0), m_base)
        out[int(g)] = dict(pi=pi, m=m, pi_new=pi_new, m_new=m_new, m_base=m_base)
    return out


def _sorted_expressed(block: np.ndarray):
    """Column-sorted expressed values (zeros pushed to the end as +inf) and per-column counts."""
    pos = block > 0
    s = np.sort(np.where(pos, block, np.inf).astype(np.float32), axis=0)
    return s, pos.sum(0)


def _quantile_rows(s, k, n_e, n_rows):
    """(n_rows, genes): row i < n_e[j] holds the interpolated quantile i of column j of s; others 0."""
    n_genes = s.shape[1]
    i = np.arange(n_rows, dtype=np.float64)[:, None]
    ne = np.maximum(n_e, 1)[None, :].astype(np.float64)
    kk = k[None, :].astype(np.float64)
    pos = np.clip((i + 0.5) / ne * kk - 0.5, 0, np.maximum(kk - 1, 0))
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, np.maximum(k[None, :] - 1, 0))
    lo = np.minimum(lo, s.shape[0] - 1); hi = np.minimum(hi, s.shape[0] - 1)
    v_lo = np.take_along_axis(s, lo, 0); v_hi = np.take_along_axis(s, hi, 0)
    frac = (pos - lo).astype(np.float32)
    with np.errstate(invalid="ignore"):
        vals = np.where(np.isfinite(v_hi), v_lo + (v_hi - v_lo) * frac, v_lo)
    vals = np.where(np.isfinite(vals), vals, 0).astype(np.float32)
    valid = (i < n_e[None, :]) & (k[None, :] > 0)
    return np.where(valid, vals, np.float32(0))


def build_target_marginal_block(block_source, source_labels, marginals, group_counts, cols, n_out):
    """Sorted (ascending) target marginal (n_out, len(cols)); also returns (n_e_total)."""
    sg, kg = _sorted_expressed(block_source)
    parts = []
    for g, n_g in group_counts.items():
        if n_g <= 0:
            continue
        mg = marginals[g]
        rows = np.flatnonzero(source_labels == g)
        s, k = _sorted_expressed(block_source[rows])
        n_e = np.rint(mg["pi_new"][cols] * n_g).astype(np.int64)
        shift = (mg["m_new"][cols] - mg["m_base"][cols]).astype(np.float32)
        # group without expressed values but pi' > 0 -> expressed values of the gene in the whole source
        use_glob = (k == 0)
        if use_glob.any():
            width = max(s.shape[0], sg.shape[0])
            s_use = np.full((width, s.shape[1]), np.inf, dtype=np.float32)
            s_use[:s.shape[0]] = s
            s_use[:, use_glob] = np.inf
            s_use[:sg.shape[0], use_glob] = sg[:, use_glob]
            k_use = np.where(use_glob, kg, k)
        else:
            s_use, k_use = s, k
        n_e = np.where(k_use > 0, np.minimum(n_e, n_g), 0)
        vals = _quantile_rows(s_use, k_use, n_e, n_g)
        vals = np.where(np.arange(n_g)[:, None] < n_e[None, :], np.maximum(vals + shift[None, :], 0), 0).astype(np.float32)
        parts.append(vals)
    target = np.concatenate(parts, 0)
    if target.shape[0] != n_out:
        raise ValueError("group counts do not add up to n_out")
    return np.sort(target, axis=0)


def map_marginals(output, group_of_cells, source, source_labels, marginals, seed, keep_floor_mask=None,
                  block_size=2048):
    """Replace each gene of `output` by the quantiles of its target marginal, keeping the cell ranking.

    Ties in `output` are broken by a seeded random permutation of the cells (same permutation inside a block).
    keep_floor_mask: where mapped == 0, output > 0 and mask is True, keep the original output value.
    Returns (mapped float32, diagnostics).
    """
    output = np.asarray(output, dtype=np.float32)
    n_out, n_genes = output.shape
    source = np.asarray(source); source_labels = np.asarray(source_labels)
    ids, counts = np.unique(np.asarray(group_of_cells), return_counts=True)
    group_counts = {int(g): int(c) for g, c in zip(ids, counts)}
    missing = [g for g in group_counts if g not in marginals]
    if missing:
        raise ValueError(f"missing marginals for groups {missing}")
    rng = np.random.default_rng(seed)
    mapped = np.zeros_like(output)
    skipped = 0
    floor_kept = 0
    for start in range(0, n_genes, block_size):
        cols = np.arange(start, min(start + block_size, n_genes))
        a0 = output[:, cols]
        src = source[:, cols]
        live = (a0 > 0).any(0) | (src > 0).any(0)
        skipped += int((~live).sum())
        if not live.any():
            continue
        idx = cols[live]
        target = build_target_marginal_block(source[:, idx], source_labels, marginals, group_counts, idx, n_out)
        perm = rng.permutation(n_out)
        order = np.argsort(a0[perm][:, live], axis=0, kind="stable")
        rows = perm[order]
        res = np.zeros((n_out, len(idx)), dtype=np.float32)
        np.put_along_axis(res, rows, target, axis=0)
        if keep_floor_mask is not None:
            keep = keep_floor_mask[:, idx] & (res == 0) & (a0[:, live] > 0)
            floor_kept += int(keep.sum())
            res = np.where(keep, a0[:, live], res)
        mapped[:, idx] = res
    diag = {"zero_fraction_before": float((output == 0).mean()), "zero_fraction_after": float((mapped == 0).mean()),
            "genes_skipped_all_zero": skipped, "floor_entries_kept": floor_kept}
    return mapped, diag
