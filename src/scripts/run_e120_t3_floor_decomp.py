"""E120 (Task 3): reproducao de floor/ceiling e decomposicao do delta pseudobulk.

Parte A: floor (WT identidade) e ceiling (metade vs metade da verdade) para os
tres tipos de verdade do board Gata4 e para o board Mab21l2, comparados com os
ancoras publicados.
Parte B: decomposicao exata do delta pseudobulk em composicao (mudanca de
proporcoes de clusters compartilhados), efeito intra-estado e clusters
exclusivos; predicoes oraculo.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ANCHORS_GATA4 = {
    "de_score": (0.0, 0.8696),
    "de_direction": (0.0, 0.9247),
    "severity_slope": (-6.9078, -0.0088),
    "mmd_u": (0.03141, 0.00039),
    "variogram": (0.032212, 0.000737),
}

FILES = {
    "wt875": "data/T2/E8.75.h5ad",
    "gata4_1": "data/T3/E8.75_gata4_ko_1.h5ad",
    "gata4_2": "data/T3/E8.75_gata4_ko_2.h5ad",
    "wt95": "data/T2/E9.5.h5ad",
    "mab": "data/T3/E9.5_mab21l2_ko.h5ad",
}

WEIGHTS = {"de_score": 0.30, "de_direction": 0.25, "pss": 0.25, "mmd": 0.12, "variogram": 0.08}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- metricas
def metrics_panel(pred_X, true_X, wt_X, seed: int = 0) -> dict:
    """Calcula o painel de metricas oficiais (ref = WT)."""
    from common.core_metrics import de_direction, de_score, mmd_unbiased, severity_slope, variogram_score

    pred_X = np.asarray(pred_X, dtype=np.float32)
    true_X = np.asarray(true_X, dtype=np.float32)
    wt_X = np.asarray(wt_X, dtype=np.float32)
    d = de_score(pred_X, true_X, wt_X)
    slope, r2 = severity_slope(pred_X, true_X, wt_X)
    return {
        "de_score": float(d["score"]),
        "de_direction": float(de_direction(pred_X, true_X, wt_X)),
        "severity_slope": float(slope),
        "mmd_u": float(mmd_unbiased(pred_X, true_X, seed=seed)),
        "variogram": float(variogram_score(pred_X, true_X, seed=seed)),
        "_n_up": int(d.get("n_up", -1)),
        "_n_dn": int(d.get("n_dn", -1)),
        "_slope_r2": float(r2),
    }


def total_score(m: dict, anchors: dict) -> tuple[float, dict]:
    """Score total (pesos do site). Retorna NaN se qualquer skill for NaN."""
    from common.core_metrics import skill

    f, c = anchors["de_score"]
    s_de = skill(m["de_score"], f, c)
    f, c = anchors["de_direction"]
    s_dir = skill(m["de_direction"], f, c)
    f, c = anchors["severity_slope"]
    s_pss = skill(abs(m["severity_slope"]), abs(f), abs(c), lower_is_better=True)
    f, c = anchors["mmd_u"]
    s_mmd = skill(m["mmd_u"], f, c, lower_is_better=True)
    f, c = anchors["variogram"]
    s_var = skill(m["variogram"], f, c, lower_is_better=True)
    skills = {"de_score": float(s_de), "de_direction": float(s_dir), "pss": float(s_pss),
              "mmd": float(s_mmd), "variogram": float(s_var)}
    if any(np.isnan(v) for v in skills.values()):
        return float("nan"), skills
    total = 100.0 * sum(WEIGHTS[k] * v for k, v in skills.items())
    return float(total), skills


def anchors_from(floor: dict, ceiling: dict) -> dict:
    return {k: (floor[k], ceiling[k]) for k in ANCHORS_GATA4}


# ----------------------------------------------------------- decomposicao
def cluster_stats(X, labels, K: int):
    """Contagens e medias por cluster (zeros quando vazio)."""
    n = np.bincount(labels, minlength=K).astype(np.int64)
    mu = np.zeros((K, X.shape[1]), dtype=np.float64)
    for k in range(K):
        if n[k] > 0:
            mu[k] = X[labels == k].mean(axis=0, dtype=np.float64)
    return n, mu


def decompose_delta(nW, muW, nK, muK, min_cells: int = 20):
    """Decompoe pseudobulk(KO)-pseudobulk(WT) em comp + within + excl (exato)."""
    pW = nW / nW.sum()
    pK = nK / nK.sum()
    shared = (nW >= min_cells) & (nK >= min_cells)
    ns = ~shared
    comp = ((pK[shared] - pW[shared])[:, None] * muW[shared]).sum(0)
    within = (pK[shared][:, None] * (muK[shared] - muW[shared])).sum(0)
    excl = (pK[ns][:, None] * muK[ns] - pW[ns][:, None] * muW[ns]).sum(0)
    dt = (pK[:, None] * muK).sum(0) - (pW[:, None] * muW).sum(0)
    assert np.allclose(comp + within + excl, dt, atol=1e-4), "decomposicao nao fecha"
    return {"comp": comp, "within": within, "excl": excl, "dt": dt, "shared": shared, "pW": pW, "pK": pK}


def decomp_report(parts: dict, idx=None) -> dict:
    """Normas, R2 e Pearson (opcionalmente restrito a genes idx)."""
    sl = slice(None) if idx is None else idx
    dt = parts["dt"][sl]
    comps = {"comp": parts["comp"][sl], "within": parts["within"][sl], "excl": parts["excl"][sl]}
    comps["comp+excl"] = comps["comp"] + comps["excl"]
    den = float((dt ** 2).sum())
    out = {"norm_dt": float(np.linalg.norm(dt))}
    for name, x in comps.items():
        out[f"norm_{name}"] = float(np.linalg.norm(x))
        out[f"R2_{name}"] = float(1 - ((dt - x) ** 2).sum() / den) if den > 0 else float("nan")
        out[f"pearson_{name}"] = (float(np.corrcoef(x, dt)[0, 1])
                                  if x.std() > 0 and dt.std() > 0 else float("nan"))
    return out


def oracle_weights(labels_wt, pW, pK, shared, nK):
    """Pesos por celula WT: pK/pW em compartilhados, 0 sem KO, 1 no resto."""
    wk = np.ones(len(pW), dtype=np.float64)
    ratio = np.divide(pK, pW, out=np.zeros_like(pK, dtype=np.float64), where=pW > 0)
    wk[shared] = ratio[shared]
    wk[nK == 0] = 0.0
    return wk[labels_wt]


def within_shift(X_wt, labels_wt, muW, muK, shared):
    """Soma (muK-muW) das celulas em clusters compartilhados; clip >= 0."""
    shift = np.zeros_like(muW)
    shift[shared] = muK[shared] - muW[shared]
    return np.maximum(X_wt + shift[labels_wt].astype(np.float32), 0).astype(np.float32)


# ------------------------------------------------------------------- E/S
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load(root: Path, key: str):
    import anndata as ad
    import scipy.sparse as sp

    a = ad.read_h5ad(root / FILES[key])
    X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
    ct = a.obs["celltype"].astype(str).to_numpy() if "celltype" in a.obs else np.array(["?"] * a.n_obs)
    genes = list(a.var_names)
    del a
    return X.astype(np.float32), ct, genes


def top_label(ct, mask):
    if mask.sum() == 0:
        return "—", float("nan")
    u, c = np.unique(ct[mask], return_counts=True)
    i = c.argmax()
    return str(u[i]), float(c[i] / c.sum())


def fmt_metrics_row(name, m, total):
    return (f"| {name} | {m['de_score']:.4f} | {m['de_direction']:.4f} | {m['severity_slope']:.4f} | "
            f"{m['mmd_u']:.5f} | {m['variogram']:.6f} | {total:.2f} |")


HDR = "| variante | de_score | de_direction | sev_slope | mmd_u | variogram | total |\n|---|---|---|---|---|---|---|"


def part_a(truths: dict, wt, seed, res, md):
    from common.core_metrics import split_half

    md.append("## Parte A: floor e ceiling\n")
    md.append("Ancora publicada Gata4 (floor, ceiling): " + json.dumps(ANCHORS_GATA4) + "\n")
    md.append(HDR)
    res["A"] = {}
    for tname, T in truths.items():
        board = "mab" if tname == "mab" else "gata4"
        fl = metrics_panel(wt[board], T, wt[board], seed)
        iA, iB = split_half(len(T), seed=seed)
        ce = metrics_panel(T[iA], T[iB], wt[board], seed)
        tf, _ = total_score(fl, ANCHORS_GATA4) if board == "gata4" else (float("nan"), None)
        tc, _ = total_score(ce, ANCHORS_GATA4) if board == "gata4" else (float("nan"), None)
        res["A"][tname] = {"floor": fl, "ceiling": ce, "floor_total_gata4": tf, "ceiling_total_gata4": tc}
        md.append(fmt_metrics_row(f"{tname} floor", fl, tf))
        md.append(fmt_metrics_row(f"{tname} ceiling", ce, tc))
        log(f"A {tname} floor total={tf:.2f} ceiling total={tc:.2f}")
    if "rep1" in truths:
        res["A"]["replicate_oracle"] = {}
        for a, b in (("rep1", "rep2"), ("rep2", "rep1")):
            m = metrics_panel(truths[a], truths[b], wt["gata4"], seed)
            t, _ = total_score(m, ANCHORS_GATA4)
            res["A"]["replicate_oracle"][f"{a}_pred_{b}_true"] = {"metrics": m, "total": t}
            md.append(fmt_metrics_row(f"oracle {a}->{b}", m, t))
    md.append("")


def part_b(board, WT, KO, ct_wt, ct_ko, seed, K, anchors, res, md):
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    from common.core_metrics import de_genes

    rng = np.random.default_rng(seed)
    sub = np.vstack([WT[rng.choice(len(WT), min(20000, len(WT)), replace=False)],
                     KO[rng.choice(len(KO), min(20000, len(KO)), replace=False)]])
    pca = PCA(30, random_state=seed).fit(sub)
    km = MiniBatchKMeans(K, random_state=seed, n_init=3, batch_size=4096).fit(pca.transform(sub))
    lW = km.predict(pca.transform(WT))
    lK = km.predict(pca.transform(KO))
    nW, muW = cluster_stats(WT, lW, K)
    nK, muK = cluster_stats(KO, lK, K)
    parts = decompose_delta(nW, muW, nK, muK)
    up, dn, _ = de_genes(KO, WT)
    de_idx = np.concatenate([np.asarray(up, int), np.asarray(dn, int)])
    rep_all = decomp_report(parts)
    rep_de = decomp_report(parts, de_idx) if len(de_idx) else {}
    res[board] = {"decomp_all": rep_all, "decomp_de_genes": rep_de, "n_de_genes": int(len(de_idx))}

    md.append(f"## Parte B: {board}\n")
    md.append("| genes | ||dt|| | ||comp|| | ||within|| | ||excl|| | R2 comp | R2 within | R2 excl | R2 comp+excl | r comp | r within |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for name, r in (("todos", rep_all), ("DE verdade", rep_de)):
        if r:
            md.append(f"| {name} | {r['norm_dt']:.4f} | {r['norm_comp']:.4f} | {r['norm_within']:.4f} | "
                      f"{r['norm_excl']:.4f} | {r['R2_comp']:.3f} | {r['R2_within']:.3f} | {r['R2_excl']:.3f} | "
                      f"{r['R2_comp+excl']:.3f} | {r['pearson_comp']:.3f} | {r['pearson_within']:.3f} |")
    md.append("\n| k | nW | nK | pW | pK | log2 fc | top WT | frac | top KO | frac | ||muK-muW|| |\n|---|---|---|---|---|---|---|---|---|---|---|")
    pW, pK, shared = parts["pW"], parts["pK"], parts["shared"]
    table = []
    for k in np.argsort(-np.abs(pK - pW)):
        tw, fw = top_label(ct_wt, lW == k)
        tk, fk = top_label(ct_ko, lK == k)
        dn_k = float(np.linalg.norm(muK[k] - muW[k])) if shared[k] else float("nan")
        lfc = float(np.log2((pK[k] + 1e-4) / (pW[k] + 1e-4)))
        table.append({"k": int(k), "nW": int(nW[k]), "nK": int(nK[k]), "pW": float(pW[k]), "pK": float(pK[k]),
                      "log2fc": lfc, "top_wt": tw, "frac_wt": fw, "top_ko": tk, "frac_ko": fk, "dmu": dn_k})
        md.append(f"| {k} | {nW[k]} | {nK[k]} | {pW[k]:.4f} | {pK[k]:.4f} | {lfc:.2f} | {tw} | {fw:.2f} | {tk} | {fk:.2f} | {dn_k:.3f} |")
    res[board]["clusters"] = table

    w = oracle_weights(lW, pW, pK, shared, nK)
    idx = rng.choice(len(WT), len(WT), replace=True, p=w / w.sum())
    comp_X = WT[idx]
    preds = {
        "wt_identity": WT,
        "oracle_comp": comp_X,
        "oracle_within": within_shift(WT, lW, muW, muK, shared),
        "oracle_both": within_shift(comp_X, lW[idx], muW, muK, shared),
    }
    md.append("\n" + HDR)
    res[board]["oracles"] = {}
    for name, P in preds.items():
        m = metrics_panel(P.astype(np.float32), KO, WT, seed)
        t, sk = total_score(m, anchors)
        res[board]["oracles"][name] = {"metrics": m, "total": t, "skills": sk}
        md.append(fmt_metrics_row(name, m, t))
        log(f"B {board} {name} total={t:.2f}")
    md.append("")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="outputs/t3/E120")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--parts", default="A,B")
    args = ap.parse_args()
    parts = {p.strip().upper() for p in args.parts.split(",")}
    root = Path.cwd()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"config": {"seed": args.seed, "k": args.k, "parts": sorted(parts), "files": FILES,
                      "anchors_gata4": ANCHORS_GATA4},
           "sha256": {k: sha256_file(root / v) for k, v in FILES.items()}}
    md = ["# E120: T3 floor/ceiling e decomposicao\n", f"seed={args.seed} K={args.k}\n"]
    log("sha256 ok")

    Xs, cts, genes0 = {}, {}, None
    for key in FILES:
        Xs[key], cts[key], g = load(root, key)
        genes0 = genes0 or g
        assert g == genes0 and len(g) == 500, f"genes diferem em {key}"
        log(f"carregado {key} {Xs[key].shape}")
    gata_ko = np.vstack([Xs["gata4_1"], Xs["gata4_2"]])
    ct_gata = np.concatenate([cts["gata4_1"], cts["gata4_2"]])

    if "A" in parts:
        truths = {"rep1": Xs["gata4_1"], "rep2": Xs["gata4_2"], "both": gata_ko, "mab": Xs["mab"]}
        wts = {"gata4": Xs["wt875"], "mab": Xs["wt95"]}
        part_a(truths, wts, args.seed, res, md)
        mab_floor = res["A"]["mab"]["floor"]
        mab_ceil = res["A"]["mab"]["ceiling"]
    else:
        mab_floor = mab_ceil = None
    anchors_mab = anchors_from(mab_floor, mab_ceil) if mab_floor else ANCHORS_GATA4
    res["anchors_mab_local"] = {k: list(v) for k, v in anchors_mab.items()}

    if "B" in parts:
        part_b("gata4", Xs["wt875"], gata_ko, cts["wt875"], ct_gata, args.seed, args.k,
               ANCHORS_GATA4, res, md)
        gc.collect()
        part_b("mab21l2", Xs["wt95"], Xs["mab"], cts["wt95"], cts["mab"], args.seed, args.k,
               anchors_mab, res, md)
    del Xs, gata_ko
    gc.collect()

    res["elapsed_s"] = time.time() - t0
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    text = "\n".join(md)
    (out / "summary.md").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
