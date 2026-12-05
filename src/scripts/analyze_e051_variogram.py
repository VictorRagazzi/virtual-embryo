"""E051: decomposição do variogram score oficial (pares x categorias de gene x tipo de entrada) e contrafactuais."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np

P_EXP = 0.5
BIN_NAMES = ["zero", "q1", "q2", "q3", "q4", "q5"]


def dense(x) -> np.ndarray:
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def sample_pairs(n_pred: int, n_true: int, n_genes: int, n_pairs=20000, n_cells=1500, seed=0):
    """Replica exatamente a ordem de chamadas do rng de common.core_metrics.variogram_score."""
    rng = np.random.default_rng(seed)
    ia = rng.choice(n_pred, min(n_cells, n_pred), replace=False)
    ib = rng.choice(n_true, min(n_cells, n_true), replace=False)
    i = rng.integers(0, n_genes, n_pairs); j = rng.integers(0, n_genes, n_pairs)
    keep = i != j
    return ia, ib, i[keep], j[keep]


def pair_terms(X, i, j, p=P_EXP):
    """Retorna (D, zi, zj) com D = |X_i - X_j|^p (células x pares)."""
    Xi, Xj = X[:, i], X[:, j]
    return np.abs(Xi - Xj) ** p, Xi == 0, Xj == 0


def variogram_replica(pred, true, n_pairs=20000, n_cells=1500, p=P_EXP, seed=0):
    ia, ib, i, j = sample_pairs(pred.shape[0], true.shape[0], pred.shape[1], n_pairs, n_cells, seed)
    A, B = pred[ia], true[ib]
    va = (np.abs(A[:, i] - A[:, j]) ** p).mean(0)
    vb = (np.abs(B[:, i] - B[:, j]) ** p).mean(0)
    return float(((va - vb) ** 2).mean()), (A, B, i, j, va, vb)


def type_contribs(X, i, j, p=P_EXP):
    """Contribuição de cada tipo (ambos zero, um zero, ambos >0) a va; e fração de entradas por tipo."""
    D, zi, zj = pair_terms(X, i, j, p)
    n = X.shape[0]
    masks = [zi & zj, zi ^ zj, ~zi & ~zj]
    contrib = np.stack([(D * m).sum(0, dtype=np.float64) / n for m in masks])
    frac = np.stack([m.mean(0) for m in masks])
    return contrib, frac


def gene_bins(target):
    """0=zero (nunca expresso no alvo), 1..5 = quintis da média entre os expressos."""
    mean = target.mean(0)
    bins = np.zeros(target.shape[1], dtype=np.int8)
    expr = mean > 0
    edges = np.quantile(mean[expr], [0.2, 0.4, 0.6, 0.8])
    bins[expr] = 1 + np.searchsorted(edges, mean[expr], side="right")
    return bins


def oracle_marginals(pred, target):
    """Substitui, por gene, os valores da predição pelos quantis do alvo mantendo o posto das células."""
    n = pred.shape[0]
    out = np.empty_like(pred)
    order = np.argsort(pred, axis=0, kind="stable")
    if target.shape[0] == n:
        ts = np.sort(target, axis=0)
    else:  # interpola os quantis do alvo para n posições
        q = (np.arange(n) + 0.5) / n
        ts = np.quantile(target, q, axis=0, method="linear")
    np.put_along_axis(out, order, ts.astype(pred.dtype), axis=0)
    return out


def match_zero_fraction(pred, target):
    """Iguala, por gene, o número de zeros da predição ao do alvo, sem tocar nos demais níveis:
    zeros a mais -> preenchidos com o menor valor não nulo do gene na predição (ou 0 se não houver);
    zeros a menos -> as menores entradas não nulas viram 0. Escolha própria (ambígua no pedido)."""
    out = pred.copy()
    n = pred.shape[0]
    nz_t = (target == 0).sum(0)
    nz_p = (pred == 0).sum(0)
    for g in np.nonzero(nz_t != nz_p)[0]:
        col = out[:, g]
        if nz_p[g] < nz_t[g]:
            idx = np.argsort(np.where(col == 0, np.inf, col), kind="stable")[: nz_t[g] - nz_p[g]]
            col[idx] = 0
        else:
            pos = col[col > 0]
            fill = pos.min() if pos.size else 0.0
            zidx = np.nonzero(col == 0)[0][: nz_p[g] - nz_t[g]]
            col[zidx] = fill
    return out


def hvg_indices(e85: Path, e95: Path, n_sel=512, seed=42):
    """Mesma seleção de genes do encoder (E050): maiores variâncias em E85+E95 (amostra de seed/seed+1)."""
    from src.scripts.run_e028_official_only import read_partition
    a, genes = read_partition(e85, (1024, 256, 2048), seed)
    b, _ = read_partition(e95, (1024, 256, 512), seed + 1)
    stacked = np.concatenate([a[0][0], b[0][0]])
    var = stacked.var(0)
    return np.sort(np.argpartition(var, -n_sel)[-n_sel:]), genes


def analyze(pred, true, bins, hvg, names, seed=0, p=P_EXP):
    vs, (A, B, i, j, va, vb) = variogram_replica(pred, true, seed=seed, p=p)
    d = va.astype(np.float64) - vb
    d2 = d ** 2
    res = {"vs": vs, "n_pairs": int(len(i))}
    # 2. categorias
    bi, bj = bins[i], bins[j]
    lo, hi = np.minimum(bi, bj), np.maximum(bi, bj)
    cats = {}
    for a in range(6):
        for b in range(a, 6):
            m = (lo == a) & (hi == b)
            if m.any():
                cats[f"{BIN_NAMES[a]}|{BIN_NAMES[b]}"] = {"n": int(m.sum()), "sum_d2": float(d2[m].sum()),
                    "frac_vs": float(d2[m].sum() / d2.sum()), "mean_d": float(d[m].mean())}
    res["bin_pairs"] = cats
    h = hvg[i].astype(int) + hvg[j].astype(int)
    res["hvg_pairs"] = {str(k): {"n": int((h == k).sum()), "sum_d2": float(d2[h == k].sum()),
        "frac_vs": float(d2[h == k].sum() / d2.sum()), "mean_d": float(d[h == k].mean()), "mean_d2": float(d2[h == k].mean())}
        for k in range(3) if (h == k).any()}
    # 3. tipos
    cp, fp = type_contribs(A, i, j, p)
    ct, ft = type_contribs(B, i, j, p)
    assert np.allclose(cp.sum(0), va, rtol=1e-4, atol=1e-6), "tipos não somam va (pred)"
    assert np.allclose(ct.sum(0), vb, rtol=1e-4, atol=1e-6), "tipos não somam vb (alvo)"
    dt = cp - ct
    tn = ["ambos_zero", "um_zero", "ambos_pos"]
    res["types"] = {tn[k]: {"mean_d": float(dt[k].mean()), "mean_abs_d": float(np.abs(dt[k]).mean()),
        "vs_if_only_this": float((dt[k] ** 2).mean()), "contrib_pred": float(cp[k].mean()), "contrib_true": float(ct[k].mean()),
        "frac_entries_pred": float(fp[k].mean()), "frac_entries_true": float(ft[k].mean())} for k in range(3)}
    # 4. zeros e níveis por bin
    zb = {}
    for k in range(6):
        m = bins == k
        if not m.any():
            continue
        Pk, Tk = pred[:, m], true[:, m]
        nzp, nzt = Pk > 0, Tk > 0
        zb[BIN_NAMES[k]] = {"n_genes": int(m.sum()), "zero_frac_pred": float((~nzp).mean()), "zero_frac_true": float((~nzt).mean()),
            "mean_sqrt_nonzero_pred": float(np.sqrt(Pk[nzp]).mean()) if nzp.any() else None,
            "mean_sqrt_nonzero_true": float(np.sqrt(Tk[nzt]).mean()) if nzt.any() else None}
    res["zeros_by_bin"] = zb
    res["zero_frac_total"] = {"pred": float((pred == 0).mean()), "true": float((true == 0).mean())}
    # 5. contrafactuais
    res["counterfactual"] = {"vs_original": vs,
        "vs_oracle_marginals": variogram_replica(oracle_marginals(pred, true), true, seed=seed, p=p)[0],
        "vs_match_zero_fraction": variogram_replica(match_zero_fraction(pred, true), true, seed=seed, p=p)[0]}
    # 6. top pares
    top = np.argsort(-d2)[:20]
    res["top_pairs"] = [{"gene_i": str(names[i[t]]), "gene_j": str(names[j[t]]), "bin_i": BIN_NAMES[bi[t]], "bin_j": BIN_NAMES[bj[t]],
        "hvg_i": bool(hvg[i[t]]), "hvg_j": bool(hvg[j[t]]), "va": float(va[t]), "vb": float(vb[t]), "d2": float(d2[t]),
        "frac_vs": float(d2[t] / d2.sum())} for t in top]
    return res


def main() -> None:
    root = "outputs/population_transformer/"
    preds = {
        "A0": root + "E049/local/A0_beta_decoder/small_zero_0.01.h5ad",
        "copy_last": root + "E035/pca32_k32_seed42/train/reference.h5ad",
        "beta0.1": root + "E040/local/seed43_g1_beta0.01/small_zero_0.1.h5ad",
        "beta0": root + "E040/local/seed43_g1_beta0/small_zero_0.h5ad",
        "A1": root + "E049/local/A1_beta_copy/small_zero_0.01_ecopy.h5ad",
    }
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default=root + "E035/pca32_k32_seed42/train/target.h5ad")
    ap.add_argument("--e85", type=Path, default=Path("data/E85.h5ad"))
    ap.add_argument("--e95", type=Path, default=Path("data/E95.h5ad"))
    ap.add_argument("--output", type=Path, default=Path(root + "E051/analysis.json"))
    ap.add_argument("--seed", type=int, default=0, help="seed do variogram_score (default do scorer)")
    ap.add_argument("--hvg-seed", type=int, default=42)
    args = ap.parse_args()
    from common.core_metrics import variogram_score
    sel, genes = hvg_indices(args.e85, args.e95, 512, args.hvg_seed)
    tgt = ad.read_h5ad(args.target)
    names = np.asarray(genes).astype(str)
    assert np.array_equal(tgt.var_names.astype(str), names), "var_names do alvo difere"
    T = dense(tgt.X).astype(np.float32)
    hvg = np.zeros(T.shape[1], bool); hvg[sel] = True
    bins = gene_bins(T)
    out = {"seed": args.seed, "hvg_seed": args.hvg_seed, "bin_counts": {BIN_NAMES[k]: int((bins == k).sum()) for k in range(6)}, "preds": {}}
    for tag, path in preds.items():
        a = ad.read_h5ad(path)
        assert np.array_equal(a.var_names.astype(str), names), f"{tag}: var_names difere"
        P = dense(a.X).astype(np.float32)
        r = analyze(P, T, bins, hvg, names, seed=args.seed)
        off = float(variogram_score(P, T, seed=args.seed))
        assert abs(off - r["vs"]) < 1e-12, (tag, off, r["vs"])
        r["vs_official"] = off
        out["preds"][tag] = r
        print_summary(tag, r)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1))


def print_summary(tag, r):
    print(f"\n=== {tag}: VS={r['vs']:.6f} (oficial {r['vs_official']:.6f}) pares={r['n_pairs']}")
    print("  bin_i|bin_j      n   sum_d2  frac    mean_d")
    for k, v in sorted(r["bin_pairs"].items(), key=lambda kv: -kv[1]["frac_vs"])[:10]:
        print(f"  {k:12s} {v['n']:6d} {v['sum_d2']:8.3f} {v['frac_vs']:6.3f} {v['mean_d']:+8.4f}")
    for k, v in r["hvg_pairs"].items():
        print(f"  HVG={k}: n={v['n']} frac_vs={v['frac_vs']:.3f} mean_d={v['mean_d']:+.4f} mean_d2={v['mean_d2']:.5f}")
    print("  tipo         mean_d   mean|d|  VS_only  frac_pred frac_true")
    for k, v in r["types"].items():
        print(f"  {k:11s} {v['mean_d']:+8.4f} {v['mean_abs_d']:8.4f} {v['vs_if_only_this']:8.5f} {v['frac_entries_pred']:8.3f} {v['frac_entries_true']:8.3f}")
    print("  bin   ngenes zero_p zero_t sqrtnz_p sqrtnz_t")
    for k, v in r["zeros_by_bin"].items():
        f = lambda x: "  nan" if x is None else f"{x:.3f}"
        print(f"  {k:5s} {v['n_genes']:6d} {v['zero_frac_pred']:.3f} {v['zero_frac_true']:.3f} {f(v['mean_sqrt_nonzero_pred']):>8s} {f(v['mean_sqrt_nonzero_true']):>8s}")
    c = r["counterfactual"]
    print(f"  contrafactual: orig={c['vs_original']:.6f} oraculo_marginais={c['vs_oracle_marginals']:.6f} so_fracao_zeros={c['vs_match_zero_fraction']:.6f}")
    print("  top5:", "; ".join(f"{t['gene_i']}({t['bin_i']}{'*' if t['hvg_i'] else ''})-{t['gene_j']}({t['bin_j']}{'*' if t['hvg_j'] else ''}) va={t['va']:.2f} vb={t['vb']:.2f}" for t in r["top_pairs"][:5]))


if __name__ == "__main__":
    main()
