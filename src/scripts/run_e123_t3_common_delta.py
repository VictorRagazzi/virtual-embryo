"""E123 (Task 3): existe um delta comum (efeito de experimento) separavel do especifico?

Diagnostico apenas. Desenho em docs/E123_T3_COMMON_DELTA.md.
d_k = mu_KO,k - mu_WT,k por cluster compartilhado; c = media ponderada de d_k nos
clusters nao_meso (onde o Mesp1-Cre nao age). Q1..Q6 conforme o desenho.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from src.scripts.run_e120_t3_floor_decomp import FILES, cluster_stats, load, log, sha256_file

LINEAGES = ("meso_card", "meso_outro", "nao_meso", "excl")

_MESO_CARD = {
    "V-CM", "IFT-CM", "A-CM", "SV-CM", "OFT-CM", "CM",
    "aPHM", "pPHM", "PHM", "Dorsal-PAM", "Lateral-PAM",
    "Endo", "Endoth", "HEM-Endoth", "Chamber-Endo", "early-VEC", "Great Artery Endoth",
    "Cush-EndoMT-Endo", "BEC",
    "Peri", "JCF", "Proepi", "ST", "DMP",
}
_MESO_OUTRO = {"SOM", "LPM", "Allantois"}
_NAO_MESO = {
    "Neural Tube", "Forebrain", "NCC", "d-CSE", "V-CSE", "pSE", "SE", "Branch Arch",
    "a-FG", "D-FG", "Lateral FG", "Foregut", "Gut Endoderm", "Hindgut", "EXE-Endoderm",
    "Caudal Epiblast", "Hepatocytes",
}


def lineage_of(label: str) -> str:
    """Mapeia rotulo de tipo celular para linhagem; nao mapeado/Unknown -> excl."""
    label = str(label)
    if label in _MESO_CARD:
        return "meso_card"
    if label in _MESO_OUTRO:
        return "meso_outro"
    if label in _NAO_MESO:
        return "nao_meso"
    if label.startswith("Intra-Endoth-"):
        return "meso_card"
    if label.startswith("PAM-") or label.startswith("ExEM-"):
        return "meso_outro"
    return "excl"


# ---------------------------------------------------------------- metricas
def cos(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0 or not np.isfinite(na) or not np.isfinite(nb):
        return float("nan")
    return float(a @ b / (na * nb))


def common_delta(d, nK, lineage, shared):
    """Media dos d_k ponderada pelas celulas KO, so clusters nao_meso compartilhados."""
    sel = np.asarray(shared, bool) & (np.asarray(lineage) == "nao_meso")
    w = np.asarray(nK, dtype=np.float64)[sel]
    if sel.sum() == 0 or w.sum() == 0:
        return np.full(d.shape[1], np.nan)
    return (w[:, None] * d[sel]).sum(0) / w.sum()


def r2_fe(d, w, c):
    """R2 (referencia = media ponderada de d) e FE (referencia = zero) de c explicando d_k."""
    d = np.asarray(d, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if len(d) == 0 or w.sum() == 0:
        return float("nan"), float("nan")
    sse = float((w * ((d - c) ** 2).sum(1)).sum())
    dbar = (w[:, None] * d).sum(0) / w.sum()
    sst = float((w * ((d - dbar) ** 2).sum(1)).sum())
    en = float((w * (d ** 2).sum(1)).sum())
    r2 = 1 - sse / sst if sst > 0 else float("nan")
    fe = 1 - sse / en if en > 0 else float("nan")
    return float(r2), float(fe)


def mean_norms_by_lineage(d, w, lineage, shared, c):
    """Media ponderada de ||d_k - c|| e ||d_k|| por linhagem (clusters compartilhados)."""
    out = {}
    for lin in LINEAGES:
        sel = shared & (lineage == lin)
        if sel.sum() == 0:
            out[lin] = {"n_clusters": 0, "resid": float("nan"), "norm_d": float("nan")}
            continue
        ww = w[sel].astype(np.float64)
        out[lin] = {"n_clusters": int(sel.sum()),
                    "resid": float((ww * np.linalg.norm(d[sel] - c, axis=1)).sum() / ww.sum()),
                    "norm_d": float((ww * np.linalg.norm(d[sel], axis=1)).sum() / ww.sum())}
    return out


def perm_null_cos(a, b, seed: int, n: int = 100) -> float:
    rng = np.random.default_rng(seed)
    return float(np.mean([cos(a, b[rng.permutation(len(b))]) for _ in range(n)]))


def cluster_lineage(ct_wt, labels_wt, K: int):
    """Linhagem por cluster a partir do rotulo majoritario do WT (frac < 0.5 -> excl)."""
    lin, maj, frac = [], [], []
    for k in range(K):
        m = labels_wt == k
        if m.sum() == 0:
            lin.append("excl"); maj.append("—"); frac.append(float("nan"))
            continue
        u, c = np.unique(ct_wt[m], return_counts=True)
        i = c.argmax()
        f = float(c[i] / c.sum())
        lab = str(u[i])
        maj.append(lab); frac.append(f)
        lin.append("excl" if f < 0.5 else lineage_of(lab))
    return np.array(lin), maj, frac


def spatial_stats(path: Path) -> dict:
    import anndata as ad

    a = ad.read_h5ad(path, backed="r")
    try:
        if "spatial_3D" not in a.obsm:
            return {}
        xyz = np.asarray(a.obsm["spatial_3D"], dtype=np.float64)
    finally:
        a.file.close()
    c = xyz - xyz.mean(0)
    return {"n": int(len(xyz)), "rms": float(np.sqrt((c ** 2).sum(1).mean())),
            "ptp": [float(x) for x in np.ptp(xyz, axis=0)]}


# -------------------------------------------------------------------- main
def ko_block(name, nW, muW, nK, muK, lin, maj, frac, min_cells):
    shared = (nW >= min_cells) & (nK >= min_cells)
    d = muK - muW
    c = common_delta(d, nK, lin, shared)
    mc = shared & (lin == "meso_card")
    r2, fe = r2_fe(d[mc], nK[mc], c)
    rows = []
    for k in np.where(shared)[0]:
        rows.append({"ko": name, "k": int(k), "lineage": str(lin[k]), "majority": maj[k],
                     "frac": frac[k], "nW": int(nW[k]), "nK": int(nK[k]),
                     "norm_d": float(np.linalg.norm(d[k])), "cos_dk_c": cos(d[k], c)})
    return {"d": d, "c": c, "shared": shared, "R2_meso_card": r2, "FE_meso_card": fe,
            "n_shared": int(shared.sum()), "n_shared_nao_meso": int((shared & (lin == "nao_meso")).sum()),
            "n_shared_meso_card": int(mc.sum()), "rows": rows}


def main() -> None:
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="outputs/t3/E123")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--max-fit", type=int, default=20000)
    ap.add_argument("--min-cells", type=int, default=20)
    args = ap.parse_args()
    root = Path.cwd()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    K, mc_ = args.k, args.min_cells
    res = {"config": {"seed": args.seed, "k": K, "max_fit": args.max_fit, "min_cells": mc_,
                      "pca": 30, "files": FILES},
           "sha256": {k: sha256_file(root / v) for k, v in FILES.items()}}
    log("sha256 ok")

    Xs, cts, genes0 = {}, {}, None
    for key in FILES:
        Xs[key], cts[key], g = load(root, key)
        genes0 = genes0 or g
        assert g == genes0 and len(g) == 500, f"genes diferem em {key}"
        log(f"carregado {key} {Xs[key].shape}")

    # clusterizacao conjunta
    rng = np.random.default_rng(args.seed)
    sub = np.vstack([Xs[k][rng.choice(len(Xs[k]), min(args.max_fit, len(Xs[k])), replace=False)] for k in FILES])
    scaler = StandardScaler().fit(sub)
    pca = PCA(30, random_state=args.seed).fit(scaler.transform(sub))
    km = MiniBatchKMeans(K, random_state=args.seed, n_init=3, batch_size=4096).fit(pca.transform(scaler.transform(sub)))
    log(f"kmeans ok (fit em {len(sub)} celulas)")
    del sub
    labels, n, mu, pb = {}, {}, {}, {}
    for key in FILES:
        X = Xs[key]
        lab = np.concatenate([km.predict(pca.transform(scaler.transform(X[i:i + 20000])))
                              for i in range(0, len(X), 20000)])
        labels[key] = lab
        n[key], mu[key] = cluster_stats(X, lab, K)
        pb[key] = X.mean(0, dtype=np.float64)
    del Xs
    gc.collect()

    lin875, maj875, fr875 = cluster_lineage(cts["wt875"], labels["wt875"], K)
    lin95, maj95, fr95 = cluster_lineage(cts["wt95"], labels["wt95"], K)
    res["cluster_lineage"] = {
        "E8.75": [{"k": k, "lineage": str(lin875[k]), "majority": maj875[k], "frac": fr875[k]} for k in range(K)],
        "E9.5": [{"k": k, "lineage": str(lin95[k]), "majority": maj95[k], "frac": fr95[k]} for k in range(K)],
    }

    # g pooled
    n["g"] = n["gata4_1"] + n["gata4_2"]
    mu["g"] = (n["gata4_1"][:, None] * mu["gata4_1"] + n["gata4_2"][:, None] * mu["gata4_2"]) / np.maximum(n["g"], 1)[:, None]
    ng1, ng2 = len(labels["gata4_1"]), len(labels["gata4_2"])
    pb["g"] = (ng1 * pb["gata4_1"] + ng2 * pb["gata4_2"]) / (ng1 + ng2)

    spec = {"g1": ("gata4_1", "wt875", lin875, maj875, fr875), "g2": ("gata4_2", "wt875", lin875, maj875, fr875),
            "g": ("g", "wt875", lin875, maj875, fr875), "mab": ("mab", "wt95", lin95, maj95, fr95)}
    B = {}
    for name, (kk, wk, lin, maj, fr) in spec.items():
        B[name] = ko_block(name, n[wk], mu[wk], n[kk], mu[kk], lin, maj, fr, mc_)
        log(f"{name}: shared={B[name]['n_shared']} nao_meso={B[name]['n_shared_nao_meso']} "
            f"R2={B[name]['R2_meso_card']:.3f} FE={B[name]['FE_meso_card']:.3f}")

    q = {}
    q["Q1"] = {"cos_g1_g2": cos(B["g1"]["c"], B["g2"]["c"]),
               "null_perm_cos": perm_null_cos(B["g1"]["c"], B["g2"]["c"], args.seed, 100),
               "norm_c_g1": float(np.linalg.norm(B["g1"]["c"])), "norm_c_g2": float(np.linalg.norm(B["g2"]["c"]))}
    q["Q2"] = {nm: {"R2": B[nm]["R2_meso_card"], "FE": B[nm]["FE_meso_card"],
                    "n_meso_card": B[nm]["n_shared_meso_card"], "norm_c": float(np.linalg.norm(B[nm]["c"]))}
               for nm in B}
    q["Q3"] = {"cos_g_mab": cos(B["g"]["c"], B["mab"]["c"]), "cos_g1_mab": cos(B["g1"]["c"], B["mab"]["c"]),
               "cos_g2_mab": cos(B["g2"]["c"], B["mab"]["c"])}
    q["Q4"] = {}
    for nm in B:
        kk, wk, lin, _, _ = spec[nm]
        q["Q4"][nm] = mean_norms_by_lineage(B[nm]["d"], n[kk], lin, B[nm]["shared"], B[nm]["c"])
    comp = {}
    for key, lin in (("wt875", lin875), ("gata4_1", lin875), ("gata4_2", lin875), ("wt95", lin95), ("mab", lin95)):
        cl = lin[labels[key]]
        comp[key] = {L: float((cl == L).mean()) for L in LINEAGES}
    q["Q5"] = comp
    q["Q6"] = {k: spatial_stats(root / v) for k, v in FILES.items()}
    dt_g = pb["g"] - pb["wt875"]
    dt_m = pb["mab"] - pb["wt95"]
    q["total_pb"] = {"cos_dtotal_cg": cos(dt_g, B["g"]["c"]), "cos_dtotal_cmab": cos(dt_m, B["mab"]["c"]),
                     "norm_dtotal_g": float(np.linalg.norm(dt_g)), "norm_dtotal_mab": float(np.linalg.norm(dt_m))}
    res["Q"] = q
    rows = [r for nm in B for r in B[nm]["rows"]]
    rows.sort(key=lambda r: (r["ko"], LINEAGES.index(r["lineage"]), -r["norm_d"]))
    res["clusters"] = rows
    res["elapsed_s"] = time.time() - t0

    # ------------------------------------------------------------ markdown
    f = lambda x: "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
    md = ["# E123: T3 delta comum vs especifico\n",
          f"seed={args.seed} K={K} min_cells={mc_} max_fit={args.max_fit}\n",
          "## Q1 reprodutibilidade (criterio >= 0,7)\n",
          f"cos(c_g1, c_g2) = {f(q['Q1']['cos_g1_g2'])}; nulo (permutacao de genes, 100x) = {f(q['Q1']['null_perm_cos'])}; "
          f"||c_g1||={f(q['Q1']['norm_c_g1'])} ||c_g2||={f(q['Q1']['norm_c_g2'])}\n",
          "## Q2 variancia explicada em meso_card (criterio R2 >= 0,3)\n",
          "| KO | R2 | FE | clusters meso_card | ||c|| |\n|---|---|---|---|---|"]
    for nm, v in q["Q2"].items():
        md.append(f"| {nm} | {f(v['R2'])} | {f(v['FE'])} | {v['n_meso_card']} | {f(v['norm_c'])} |")
    md += ["\n## Q3 generalidade (>= 0,5 generico; < 0,3 proprio do Gata4)\n",
           f"cos(c_g, c_mab) = {f(q['Q3']['cos_g_mab'])}; cos(c_g1, c_mab) = {f(q['Q3']['cos_g1_mab'])}; "
           f"cos(c_g2, c_mab) = {f(q['Q3']['cos_g2_mab'])}\n",
           "## Q4 residuo ||d_k - c|| e ||d_k|| medios por linhagem\n",
           "| KO | linhagem | clusters | ||d_k - c|| | ||d_k|| |\n|---|---|---|---|---|"]
    for nm, dd in q["Q4"].items():
        for L, v in dd.items():
            md.append(f"| {nm} | {L} | {v['n_clusters']} | {f(v['resid'])} | {f(v['norm_d'])} |")
    md += ["\n## Q5 composicao (fracao de celulas por linhagem)\n",
           "| arquivo | " + " | ".join(LINEAGES) + " |\n|---|---|---|---|---|"]
    for key, v in comp.items():
        md.append(f"| {key} | " + " | ".join(f"{v[L]:.3f}" for L in LINEAGES) + " |")
    md += ["\n## Q6 espacial (spatial_3D)\n", "| arquivo | n | RMS centrado | ptp x | ptp y | ptp z |\n|---|---|---|---|---|---|"]
    for key, v in q["Q6"].items():
        if v:
            md.append(f"| {key} | {v['n']} | {v['rms']:.1f} | {v['ptp'][0]:.1f} | {v['ptp'][1]:.1f} | {v['ptp'][2]:.1f} |")
        else:
            md.append(f"| {key} | — | — | — | — | — |")
    md += ["\n## Delta total pseudobulk vs c\n",
           f"cos(Delta_total_g, c_g) = {f(q['total_pb']['cos_dtotal_cg'])}; "
           f"cos(Delta_total_mab, c_mab) = {f(q['total_pb']['cos_dtotal_cmab'])}; "
           f"||Delta_g||={f(q['total_pb']['norm_dtotal_g'])} ||Delta_mab||={f(q['total_pb']['norm_dtotal_mab'])}\n",
           "## Clusters compartilhados (ordenado por KO, linhagem, ||d_k||)\n",
           "| KO | k | linhagem | rotulo WT | frac | nW | nKO | ||d_k|| | cos(d_k, c) |\n|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['ko']} | {r['k']} | {r['lineage']} | {r['majority']} | {f(r['frac'])} | {r['nW']} | "
                  f"{r['nK']} | {f(r['norm_d'])} | {f(r['cos_dk_c'])} |")
    text = "\n".join(md)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    (out / "summary.md").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
