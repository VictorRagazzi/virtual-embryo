"""E050: estabilidade entre estágios da correlação gene-vs-genes selecionados e sua preservação na predição A0."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from src.approaches.population_transformer.gene_correlation_decoder import fit_correlation_slopes_full
from src.approaches.population_transformer.nonlinear_pca import ApproximateKernelPCA
from src.scripts.run_e028_official_only import read_partition, seed_all


def corr_matrix(other: np.ndarray, selected: np.ndarray, block: int = 4096) -> np.ndarray:
    """Pearson de cada coluna de `other` (n x G) com cada coluna de `selected` (n x S) -> (G x S).
    Colunas de variância zero em qualquer lado resultam em NaN."""
    n = other.shape[0]

    def z(x):
        x = np.asarray(x, dtype=np.float64)
        c = x - x.mean(0)
        norm = np.sqrt((c ** 2).sum(0))
        with np.errstate(divide="ignore", invalid="ignore"):
            out = c / norm
        out[:, norm <= 1e-12 * max(1.0, np.abs(x).max() if x.size else 1.0)] = np.nan
        return out

    zs = z(selected)
    out = np.empty((other.shape[1], selected.shape[1]), dtype=np.float32)
    for i in range(0, other.shape[1], block):
        out[i:i + block] = (z(other[:, i:i + block]).T @ zs).astype(np.float32)
    return out if n > 1 else np.full_like(out, np.nan)


def nan_pearson(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    a, b = a[m].astype(np.float64), b[m].astype(np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def jaccard_top(a: np.ndarray, b: np.ndarray, k: int = 10) -> float:
    ia = set(np.argsort(-np.nan_to_num(np.abs(a), nan=-1))[:k].tolist())
    ib = set(np.argsort(-np.nan_to_num(np.abs(b), nan=-1))[:k].tolist())
    return len(ia & ib) / len(ia | ib)


def sign_agree(a: np.ndarray, b: np.ndarray, thr: float = 0.2) -> float:
    m = np.isfinite(a) & np.isfinite(b) & ((np.abs(a) > thr) | (np.abs(b) > thr))
    if not m.any():
        return float("nan")
    return float((np.sign(a[m]) == np.sign(b[m])).mean())


def rowwise(fn, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.array([fn(A[i], B[i]) for i in range(A.shape[0])])


def rowwise_pearson(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return rowwise(nan_pearson, A, B)


def dense(x) -> np.ndarray:
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def strat(df: pd.DataFrame, by: str, cols=("stage_r", "pred_r", "copy_r")) -> dict:
    out = {}
    for key, sub in df.groupby(by, observed=True):
        out[str(key)] = {"n": int(len(sub))} | {c: (float(sub[c].median()) if sub[c].notna().any() else None) for c in cols}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e85", type=Path, default=Path("data/E85.h5ad"))
    p.add_argument("--e95", type=Path, default=Path("data/E95.h5ad"))
    p.add_argument("--pred", type=Path, default=Path("outputs/population_transformer/E049/local/A0_beta_decoder/small_zero_0.01.h5ad"))
    p.add_argument("--target", type=Path, default=Path("outputs/population_transformer/E035/pca32_k32_seed42/train/target.h5ad"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/population_transformer/E050"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--input-genes", type=int, default=512)
    p.add_argument("--groups", type=int, default=32)
    args = p.parse_args()
    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads)

    e85, genes = read_partition(args.e85, (1024, 256, 2048), args.seed)
    e95, g2 = read_partition(args.e95, (1024, 256, 512), args.seed + 1)
    if not np.array_equal(genes, g2):
        raise ValueError("Gene order mismatch")
    x85, x95 = e85[0][0], e95[0][0]
    stacked = np.concatenate([x85, x95])
    variance = stacked.var(0)
    selected = np.sort(np.argpartition(variance, -args.input_genes)[-args.input_genes:])
    mean = stacked[:, selected].mean(0)
    scale = stacked[:, selected].std(0) + 1e-4
    normalize = lambda v: ((v[:, selected] - mean) / scale).astype(np.float32)
    encoder = ApproximateKernelPCA(256, 32, 0.002, 0.01, args.seed)
    encoder.fit_embedding(np.concatenate([normalize(x85), normalize(x95)]))
    l85, l95 = encoder.transform(normalize(x85)), encoder.transform(normalize(x95))
    clusterer = MiniBatchKMeans(args.groups, random_state=args.seed, n_init=5, batch_size=512).fit(np.concatenate([l85, l95]))
    lab85, lab95 = clusterer.predict(l85), clusterer.predict(l95)
    print("grupos: contagens E85", np.bincount(lab85, minlength=args.groups).tolist(), "E95", np.bincount(lab95, minlength=args.groups).tolist(), flush=True)

    _, _, details = fit_correlation_slopes_full(stacked, np.concatenate([e85[1][0], e95[1][0]]), selected,
                                                k=10, ridge=1.0, min_cells=20, train_split=len(x85))
    r2 = details["r2"]

    pred = ad.read_h5ad(args.pred)
    targ = ad.read_h5ad(args.target)
    names = np.asarray(genes).astype(str)
    reindexed = []
    for tag, a in (("pred", pred), ("target", targ)):
        if not np.array_equal(a.var_names.astype(str), names):
            reindexed.append(tag)
    P = dense(pred[:, names].X if "pred" in reindexed else pred.X).astype(np.float32)
    T = dense(targ[:, names].X if "target" in reindexed else targ.X).astype(np.float32)
    print("pred", P.shape, "target", T.shape, "reindexados:", reindexed, flush=True)

    other = np.setdiff1d(np.arange(x85.shape[1]), selected)
    n85, n95 = (x85[:, other] > 0).sum(0), (x95[:, other] > 0).sum(0)
    cand = other[(n85 >= 20) & (n95 >= 20)]
    print("genes candidatos", len(cand), "de", len(other), flush=True)

    S85, S95 = x85[:, selected], x95[:, selected]
    C85 = corr_matrix(x85[:, cand], S85)
    C95 = corr_matrix(x95[:, cand], S95)
    stage_r = rowwise_pearson(C85, C95)
    jac = rowwise(jaccard_top, C85, C95)
    sga = rowwise(sign_agree, C85, C95)

    # intra-grupo
    intra = np.full((args.groups, len(cand)), np.nan, dtype=np.float32)
    abs_intra_sum, abs_intra_n = 0.0, 0
    for grp in range(args.groups):
        m85, m95 = lab85 == grp, lab95 == grp
        if m85.sum() < 30 or m95.sum() < 30:
            continue
        a, b = x85[m85], x95[m95]
        ok = ((a[:, cand] > 0).sum(0) >= 10) & ((b[:, cand] > 0).sum(0) >= 10)
        if ok.sum() < 3:
            continue
        ci = cand[ok]
        Ga, Gb = corr_matrix(a[:, ci], a[:, selected]), corr_matrix(b[:, ci], b[:, selected])
        intra[grp, ok] = rowwise_pearson(Ga, Gb)
        for G in (Ga, Gb):
            abs_intra_sum += float(np.nansum(np.abs(G))); abs_intra_n += int(np.isfinite(G).sum())
    with np.errstate(all="ignore"):
        intra_gene = np.nanmedian(intra, axis=0)
    per_group = {}
    for grp in range(args.groups):
        v = intra[grp][np.isfinite(intra[grp])]
        if len(v):
            per_group[str(grp)] = {"n_genes": int(len(v)), "n85": int((lab85 == grp).sum()), "n95": int((lab95 == grp).sum()),
                                   "median_stage_r": float(np.median(v))}
    mean_abs_global = float(np.nanmean(np.abs(np.concatenate([C85.ravel(), C95.ravel()]))))
    mean_abs_intra = abs_intra_sum / max(abs_intra_n, 1)

    # predição
    ok_p = ((P[:, cand] > 0).sum(0) >= 10) & ((T[:, cand] > 0).sum(0) >= 10)
    Cp = corr_matrix(P[:, cand], P[:, selected])
    Ct = corr_matrix(T[:, cand], T[:, selected])
    pred_r = np.where(ok_p, rowwise_pearson(Cp, Ct), np.nan)
    copy_r = np.where(ok_p, rowwise_pearson(C95, Ct), np.nan)
    # reaproveita ok_p também para copy_r (mesmas condições de definição)

    df = pd.DataFrame({
        "gene_index": cand, "gene": names[cand],
        "mean_expr": stacked[:, cand].mean(0), "frac_expressed": (stacked[:, cand] > 0).mean(0),
        "r2_e049": r2[cand], "stage_r": stage_r, "jaccard_top10": jac, "sign_agree": sga,
        "intra_stage_r_median": intra_gene, "pred_r": pred_r, "copy_r": copy_r,
    })
    df.to_csv(args.output_dir / "per_gene.csv", index=False)

    stable = df.stage_r >= 0.5
    keep = df.pred_r.notna()
    preserved = df.pred_r >= 0.5
    counts = {
        "n_candidates": int(len(df)), "n_with_pred": int(keep.sum()),
        "estavel_preservado": int((stable & preserved & keep).sum()),
        "estavel_quebrado": int((stable & ~preserved & keep).sum()),
        "instavel": int((~stable & keep).sum()),
        "estavel_total_candidatos": int(stable.sum()), "stage_r_nan": int(df.stage_r.isna().sum()),
    }
    broken = df[stable & ~preserved & keep].copy()
    broken["gap"] = broken.copy_r - broken.pred_r
    top30 = broken.sort_values("gap", ascending=False).head(30)

    def q(s):
        s = s.dropna()
        return {f"q{int(x * 100):02d}": float(s.quantile(x)) for x in (.05, .25, .5, .75, .95)} | {"n": int(len(s))}

    df["expr_quintile"] = pd.qcut(df.mean_expr, 5, labels=[f"Q{i}" for i in range(1, 6)])
    df["r2_bin"] = pd.cut(df.r2_e049, [-np.inf, 0, 0.05, 0.2, np.inf], labels=["<=0", "0-0.05", "0.05-0.2", ">0.2"])
    result = {
        "config": {"seed": args.seed, "partition_seeds": {"e85": args.seed, "e95": args.seed + 1}, "input_genes": args.input_genes,
                   "groups": args.groups, "encoder": "ApproximateKernelPCA(256,32,0.002,0.01)", "paths": {k: str(v) for k, v in vars(args).items() if isinstance(v, Path)},
                   "reindexed": reindexed, "seconds": time.time() - t0},
        "counts": counts,
        "quantiles": {c: q(df[c]) for c in ("stage_r", "jaccard_top10", "sign_agree", "intra_stage_r_median", "pred_r", "copy_r")},
        "mean_abs_corr": {"global": mean_abs_global, "intra_group": mean_abs_intra},
        "intra_per_group": per_group,
        "stratified_expr_quintile": strat(df, "expr_quintile"),
        "stratified_r2": strat(df, "r2_bin"),
        "top30_estavel_quebrado": top30[["gene", "stage_r", "pred_r", "copy_r", "gap", "mean_expr", "frac_expressed", "r2_e049"]].to_dict("records"),
    }
    (args.output_dir / "analysis.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps({k: result[k] for k in ("counts", "quantiles", "mean_abs_corr", "stratified_expr_quintile", "stratified_r2")}, indent=1))
    print(top30[["gene", "stage_r", "pred_r", "copy_r", "mean_expr", "frac_expressed", "r2_e049"]].head(10).to_string())
    print("segundos", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
