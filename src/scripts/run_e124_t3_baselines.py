"""E124 (Task 3): baselines e modelo de ganho no quadro local do Gata4.

Desenho em docs/E124_T3_BASELINES.md. Fonte = gata4_1 (rep1), gabarito = gata4_2 (rep2),
WT = wt875. Clusterizacao ajustada sem a rep2. Toda previsao parte de celulas reais.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from src.scripts.run_e120_t3_floor_decomp import (
    ANCHORS_GATA4, FILES, cluster_stats, load, log, metrics_panel, sha256_file, total_score)
from src.scripts.run_e123_t3_common_delta import cluster_lineage, common_delta, cos, r2_fe  # noqa: F401

MESO = ("meso_card", "meso_outro")
ARMS_ALL = ("B0", "B1", "B3c", "B3w", "B3", "B2", "B2c", "B2x")
USED = ("wt875", "gata4_1", "gata4_2")
RAW = ("de_score", "de_direction", "severity_slope", "mmd_u", "variogram")


# --------------------------------------------------------------- composicao
def largest_remainder_counts(p, n: int) -> np.ndarray:
    """Contagens inteiras que somam exatamente n, proporcionais a p (maior resto)."""
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, 0, None)
    if p.sum() <= 0:
        raise ValueError("vetor de probabilidades nulo")
    q = p / p.sum() * n
    c = np.floor(q).astype(np.int64)
    rem = int(n - c.sum())
    if rem > 0:
        order = np.argsort(-(q - c), kind="stable")
        c[order[:rem]] += 1
    return c


def sample_by_cluster(X_src, labels_src, target_counts, rng) -> np.ndarray:
    """Para cada cluster k sorteia target_counts[k] celulas (com reposicao) de X_src no cluster k."""
    parts = []
    for k, cnt in enumerate(target_counts):
        if cnt <= 0:
            continue
        idx = np.where(labels_src == k)[0]
        if len(idx) == 0:
            raise ValueError(f"cluster {k} sem celulas na fonte")
        parts.append(X_src[rng.choice(idx, int(cnt), replace=True)])
    return np.vstack(parts)


def b2_composition(p1, pW, shared, ko_only, lin) -> np.ndarray:
    """B2: p1 em shared U ko_only; clusters meso compartilhados usam pW reescalada para a massa p1."""
    p = np.where(shared | ko_only, p1, 0.0).astype(np.float64)
    meso = shared & np.isin(lin, MESO)
    if meso.any() and pW[meso].sum() > 0:
        mass = p1[meso].sum()
        p[meso] = pW[meso] / pW[meso].sum() * mass
    return p / p.sum()


def assemble(XW, lW, X1, l1, p, source_w, shift, n, draw_seed) -> np.ndarray:
    """Sorteia n celulas com composicao p; clusters source_w vem do WT, os demais da rep1; soma shift[k]."""
    rng = np.random.default_rng(draw_seed)
    counts = largest_remainder_counts(p, n)
    parts = []
    for k, cnt in enumerate(counts):
        if cnt <= 0:
            continue
        src, lab = (XW, lW) if source_w[k] else (X1, l1)
        idx = np.where(lab == k)[0]
        x = src[rng.choice(idx, int(cnt), replace=True)].astype(np.float32)
        if shift is not None and shift[k] is not None:
            x = x + np.asarray(shift[k], dtype=np.float32)
        parts.append(x)
    X = np.vstack(parts)
    assert len(X) == n
    return np.maximum(X, 0).astype(np.float32)


# ------------------------------------------------------------ modelo de ganho
def fit_gain(d, muW, w, fit_mask, lam: float = 1.0):
    """Por gene: ridge ponderado de d ~ a + b*muW com penalidade lam*(a^2 + (b-bbar)^2)."""
    m = np.asarray(fit_mask, bool)
    D = np.asarray(d, dtype=np.float64)[m]
    M = np.asarray(muW, dtype=np.float64)[m]
    W = np.asarray(w, dtype=np.float64)[m]
    sw = W.sum()
    dc = D - (W[:, None] * D).sum(0) / sw
    mc = M - (W[:, None] * M).sum(0) / sw
    den = float((W[:, None] * mc ** 2).sum())
    bbar = float((W[:, None] * mc * dc).sum() / den) if den > 0 else 0.0
    Sw = sw
    Sm = (W[:, None] * M).sum(0)
    Smm = (W[:, None] * M ** 2).sum(0)
    Sd = (W[:, None] * D).sum(0)
    Smd = (W[:, None] * M * D).sum(0)
    A11, A12, A22 = Sw + lam, Sm, Smm + lam
    r1, r2 = Sd, Smd + lam * bbar
    det = A11 * A22 - A12 ** 2
    a = (r1 * A22 - A12 * r2) / det
    b = (A11 * r2 - A12 * r1) / det
    return a, b, bbar


def predict_gain(a, b, muW_rows):
    return a[None, :] + b[None, :] * np.asarray(muW_rows, dtype=np.float64)


def fe_weighted(d, w, dhat) -> float:
    d = np.asarray(d, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if len(d) == 0 or w.sum() == 0:
        return float("nan")
    sse = float((w * ((d - dhat) ** 2).sum(1)).sum())
    en = float((w * (d ** 2).sum(1)).sum())
    return float(1 - sse / en) if en > 0 else float("nan")


# --------------------------------------------------------------------- arms
def build_arms(ctx: dict, arms, n: int, draw_seed: int) -> dict:
    """Retorna {arm: pred (n,500)} para um sorteio."""
    XW, lW, X1, l1 = ctx["XW"], ctx["lW"], ctx["X1"], ctx["l1"]
    K = len(ctx["nW"])
    shared, ko_only, lin = ctx["shared"], ctx["ko_only"], ctx["lin"]
    p1, pW, d = ctx["p1"], ctx["pW"], ctx["d"]
    rng = np.random.default_rng(draw_seed)
    out = {}

    def rows(sel_fn):
        return [d[k] if sel_fn(k) else None for k in range(K)]

    src_c = shared.copy()  # True -> WT; ko_only -> rep1
    p_c = np.where(shared | ko_only, p1, 0.0)
    p_c = p_c / p_c.sum()
    pw_all = np.where(ctx["nW"] > 0, pW, 0.0)
    src_all_w = np.ones(K, bool)

    for arm in arms:
        if arm == "B0":
            out[arm] = XW[rng.choice(len(XW), n, replace=len(XW) < n)].astype(np.float32)
        elif arm == "B1":
            out[arm] = X1[rng.choice(len(X1), n, replace=len(X1) < n)].astype(np.float32)
        elif arm == "B3c":
            out[arm] = assemble(XW, lW, X1, l1, p_c, src_c, None, n, draw_seed)
        elif arm == "B3w":
            out[arm] = assemble(XW, lW, X1, l1, pw_all, src_all_w, rows(lambda k: shared[k]), n, draw_seed)
        elif arm == "B3":
            out[arm] = assemble(XW, lW, X1, l1, p_c, src_c, rows(lambda k: shared[k]), n, draw_seed)
        elif arm in ("B2", "B2c", "B2x"):
            p2 = b2_composition(p1, pW, shared, ko_only, lin)
            if arm == "B2":
                own = shared & (lin == "nao_meso")
                dh = ctx["dhat"]
                shift = [d[k] if own[k] else (dh[k] if shared[k] else None) for k in range(K)]
            elif arm == "B2c":
                own = shared & (lin == "nao_meso")
                c = ctx["c"]
                shift = [d[k] if own[k] else (c if shared[k] else None) for k in range(K)]
            else:
                own = shared & np.isin(lin, ("nao_meso", "excl"))
                dh = ctx["dhat_x"]
                shift = [d[k] if own[k] else (dh[k] if shared[k] else None) for k in range(K)]
            out[arm] = assemble(XW, lW, X1, l1, p2, src_c, shift, n, draw_seed)
        else:
            raise ValueError(arm)
    return out


# -------------------------------------------------------------------- main
def mean_sd(vals):
    v = np.asarray(vals, dtype=np.float64)
    return float(np.nanmean(v)), (float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0)


def main() -> None:
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=7000)
    ap.add_argument("--draw-seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--min-cells", type=int, default=20)
    ap.add_argument("--max-fit", type=int, default=20000)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.n, args.draw_seeds, args.max_fit = 1500, args.draw_seeds[:1], 5000
        arms = ("B0", "B2")
        out = Path(args.out_dir or "outputs/t3/E124_quick")
    else:
        arms = ARMS_ALL
        out = Path(args.out_dir or "outputs/t3/E124")
    out.mkdir(parents=True, exist_ok=True)
    root = Path.cwd()
    K, mc_ = args.k, args.min_cells
    t0 = time.time()
    res = {"config": {**vars(args), "arms": list(arms), "files": {k: FILES[k] for k in USED},
                      "anchors": ANCHORS_GATA4},
           "sha256": {k: sha256_file(root / FILES[k]) for k in USED}}
    log("sha256 ok")

    Xs, cts, genes0 = {}, {}, None
    for key in USED:
        Xs[key], cts[key], g = load(root, key)
        genes0 = genes0 or g
        assert g == genes0 and len(g) == 500, f"genes diferem em {key}"
        log(f"carregado {key} {Xs[key].shape}")
    XW, X1, X2 = Xs["wt875"], Xs["gata4_1"], Xs["gata4_2"]

    # clusterizacao: so wt875 + gata4_1
    rng = np.random.default_rng(args.seed)
    sub = np.vstack([Xs[k][rng.choice(len(Xs[k]), min(args.max_fit, len(Xs[k])), replace=False)]
                     for k in ("wt875", "gata4_1")])
    scaler = StandardScaler().fit(sub)
    pca = PCA(30, random_state=args.seed).fit(scaler.transform(sub))
    km = MiniBatchKMeans(K, random_state=args.seed, n_init=3, batch_size=4096).fit(pca.transform(scaler.transform(sub)))
    log(f"kmeans ok (fit em {len(sub)} celulas, sem rep2)")
    del sub

    def predict(X):
        return np.concatenate([km.predict(pca.transform(scaler.transform(X[i:i + 20000])))
                               for i in range(0, len(X), 20000)])

    lW, l1 = predict(XW), predict(X1)
    l2 = predict(X2)  # so para a tabela diagnostica de composicao
    nW, muW = cluster_stats(XW, lW, K)
    n1, mu1 = cluster_stats(X1, l1, K)
    lin, maj, frac = cluster_lineage(cts["wt875"], lW, K)
    pW, p1 = nW / nW.sum(), n1 / n1.sum()
    shared = (nW >= mc_) & (n1 >= mc_)
    ko_only = (nW < mc_) & (n1 >= mc_)
    d = np.where(shared[:, None], mu1 - muW, 0.0)
    log(f"shared={int(shared.sum())} ko_only={int(ko_only.sum())} "
        f"nao_meso={int((shared & (lin == 'nao_meso')).sum())}")

    # modelo de ganho
    fit_mask = shared & (lin == "nao_meso")
    fit_mask_x = shared & np.isin(lin, ("nao_meso", "excl"))
    a, b, bbar = fit_gain(d, muW, n1, fit_mask, args.lam)
    ax, bx, bbar_x = fit_gain(d, muW, n1, fit_mask_x, args.lam)
    dhat = predict_gain(a, b, muW)
    dhat_x = predict_gain(ax, bx, muW)
    c = common_delta(d, n1, lin, shared)
    mcard = shared & (lin == "meso_card")
    fe_gain = fe_weighted(d[mcard], n1[mcard], dhat[mcard])
    fe_gain_x = fe_weighted(d[mcard], n1[mcard], dhat_x[mcard])
    fe_c = fe_weighted(d[mcard], n1[mcard], np.broadcast_to(c, d[mcard].shape))
    log(f"FE meso_card: gain={fe_gain:.3f} gain_x={fe_gain_x:.3f} c={fe_c:.3f} bbar={bbar:.3f}")
    gain = {"FE_gain_meso_card": fe_gain, "FE_gain_x_meso_card": fe_gain_x, "FE_c_meso_card": fe_c,
            "bbar": bbar, "bbar_x": bbar_x, "n_meso_card_shared": int(mcard.sum()),
            "n_fit_clusters": int(fit_mask.sum()), "n_fit_clusters_x": int(fit_mask_x.sum()), "lam": args.lam}
    res["gain"] = gain

    p2c = np.bincount(l2, minlength=K) / len(l2)
    res["clusters"] = [{"k": k, "lineage": str(lin[k]), "majority": maj[k], "frac": frac[k],
                        "nW": int(nW[k]), "n1": int(n1[k]), "shared": bool(shared[k]),
                        "ko_only": bool(ko_only[k]), "p2_diagnostic": float(p2c[k])} for k in range(K)]
    res["truth_composition_diagnostic"] = {
        L: {"wt": float(pW[lin == L].sum()), "rep1": float(p1[lin == L].sum()), "rep2": float(p2c[lin == L].sum())}
        for L in ("meso_card", "meso_outro", "nao_meso", "excl")}

    ctx = dict(XW=XW, lW=lW, X1=X1, l1=l1, nW=nW, shared=shared, ko_only=ko_only, lin=lin,
               p1=p1, pW=pW, d=d, dhat=dhat, dhat_x=dhat_x, c=c)
    res["arms"] = {arm: {} for arm in arms}
    for ds in args.draw_seeds:
        preds = build_arms(ctx, arms, args.n, ds)
        for arm, P in preds.items():
            assert P.dtype == np.float32 and P.shape == (args.n, 500) and (P >= 0).all() and np.isfinite(P).all()
            m = metrics_panel(P, X2, XW, seed=args.seed)
            tot, sk = total_score(m, ANCHORS_GATA4)
            res["arms"][arm][str(ds)] = {"metrics": m, "total": tot, "skills": sk}
            log(f"{arm} draw={ds} total={tot:.2f}")
        del preds
        gc.collect()
    res["elapsed_s"] = time.time() - t0

    # ------------------------------------------------------------- markdown
    md = ["# E124: T3 baselines e modelo de ganho\n",
          f"seed={args.seed} K={K} n={args.n} draws={args.draw_seeds} min_cells={mc_} lam={args.lam} "
          f"quick={args.quick}\n",
          "| braco | total (media ± dp) | de_score | de_direction | severity_slope | mmd_u | variogram |",
          "|---|---|---|---|---|---|---|"]
    res["summary"] = {}
    for arm in arms:
        runs = list(res["arms"][arm].values())
        tm, ts = mean_sd([r["total"] for r in runs])
        raw = {k: mean_sd([r["metrics"][k] for r in runs]) for k in RAW}
        skl = {k: mean_sd([r["skills"][k] for r in runs]) for k in runs[0]["skills"]}
        res["summary"][arm] = {"total": [tm, ts], "raw": raw, "skills": skl}
        md.append(f"| {arm} | {tm:.2f} ± {ts:.2f} | " + " | ".join(
            f"{raw[k][0]:.4f} ± {raw[k][1]:.4f}" if k != "variogram" and k != "mmd_u"
            else f"{raw[k][0]:.6f} ± {raw[k][1]:.6f}" for k in RAW) + " |")
    md += ["\n## Skills (media ± dp)\n", "| braco | de_score | de_direction | pss | mmd | variogram |", "|---|---|---|---|---|---|"]
    for arm in arms:
        s = res["summary"][arm]["skills"]
        md.append(f"| {arm} | " + " | ".join(f"{s[k][0]:.3f} ± {s[k][1]:.3f}" for k in
                                             ("de_score", "de_direction", "pss", "mmd", "variogram")) + " |")
    md += ["\n## Modelo de ganho\n",
           f"FE(d_hat vs d, meso_card compartilhados, peso n1) = {fe_gain:.3f}; "
           f"variante B2x = {fe_gain_x:.3f}; FE(c vetor comum) = {fe_c:.3f} (referencia E123: 0,06). "
           f"bbar = {bbar:.4f} (B2x: {bbar_x:.4f}); clusters meso_card = {int(mcard.sum())}; "
           f"clusters de ajuste = {int(fit_mask.sum())} (B2x: {int(fit_mask_x.sum())}).\n",
           "## Composicao por linhagem (DIAGNOSTICO: rep2 e o gabarito, nao entra em nenhuma previsao)\n",
           "| linhagem | WT | rep1 | rep2 |", "|---|---|---|---|"]
    for L, v in res["truth_composition_diagnostic"].items():
        md.append(f"| {L} | {v['wt']:.3f} | {v['rep1']:.3f} | {v['rep2']:.3f} |")
    md.append(f"\nTempo: {res['elapsed_s']:.0f}s")
    text = "\n".join(md)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    (out / "summary.md").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
