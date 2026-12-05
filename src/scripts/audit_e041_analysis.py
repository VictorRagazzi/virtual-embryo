"""E041 etapa 2: harmonização, QC e diagnóstico exploratório de D012 vs E8.5/E9.5 oficiais."""

from __future__ import annotations

import hashlib
import itertools
import json
import resource
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data" / "external" / "GSE150817"
RAW = EXT / "derived" / "gse150817_raw.h5ad"
OUT = ROOT / "outputs" / "analysis" / "E041"
SEED = 0
STAGES = ["E14.5", "E16.5", "E18.5", "P0", "P4", "P7"]
DAYS = {"E14.5": 14.5, "E16.5": 16.5, "E18.5": 18.5, "P0": 19.5, "P4": 23.5, "P7": 26.5}
HOUSEKEEPING = ["Actb", "Gapdh", "B2m", "Pgk1", "Ppia", "Rpl13a", "Rplp0", "Tbp", "Hprt", "Ubc", "Gusb",
                "Tfrc", "Sdha", "Hmbs", "Ywhaz", "Eef1a1", "Rpl4", "Rps18", "Rpl32", "Rpl19"]


def log_cp10k(x: sp.csr_matrix) -> sp.csr_matrix:
    x = x.tocsr().astype(np.float32)
    tot = np.asarray(x.sum(1)).ravel()
    x = sp.diags((1e4 / np.maximum(tot, 1)).astype(np.float32)) @ x
    x = x.tocsr()
    x.data = np.log1p(x.data)
    return x


def col_mean(x: sp.spmatrix) -> np.ndarray:
    return np.asarray(x.mean(0)).ravel()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_official(name: str):
    a = ad.read_h5ad(ROOT / "data" / f"{name}.h5ad")
    return a


def qc_row(label, x_log, x_raw_total, nfeat, genes, mt_mask):
    """x_log: log1p(CP10k) sobre genes compartilhados; devolve linha de QC."""
    nnz_shared = np.diff(x_log.tocsr().indptr)
    frac_zero = 1 - nnz_shared.sum() / (x_log.shape[0] * x_log.shape[1])
    q = lambda v: [float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))]
    return {"group": label, "n_cells": x_log.shape[0],
            "umi_median": q(x_raw_total)[0] if x_raw_total is not None else None,
            "umi_q25": q(x_raw_total)[1] if x_raw_total is not None else None,
            "umi_q75": q(x_raw_total)[2] if x_raw_total is not None else None,
            "genes_detected_median_allgenes": float(np.median(nfeat)) if nfeat is not None else None,
            "genes_detected_median_shared": float(np.median(nnz_shared)),
            "zero_fraction_shared": float(frac_zero)}


def topk_overlap(d1, d2, k, rng_n):
    a_idx = np.argsort(-np.abs(d1))[:k]
    b_idx = np.argsort(-np.abs(d2))[:k]
    a, b = set(a_idx), set(b_idx)
    inter = a & b
    same_sign = sum(np.sign(d1[i]) == np.sign(d2[i]) for i in inter)
    sa = {(i, int(np.sign(d1[i]))) for i in a}
    sb = {(i, int(np.sign(d2[i]))) for i in b}
    return {"k": k, "intersection": len(inter), "jaccard": len(inter) / len(a | b),
            "same_sign_in_intersection": int(same_sign),
            "signed_jaccard": len(sa & sb) / len(sa | sb),
            "expected_intersection_random": k * k / rng_n}


def corr_pair(x, y, mask=None):
    if mask is not None:
        x, y = x[mask], y[mask]
    return float(pearsonr(x, y)[0]), float(spearmanr(x, y)[0])


def run_analysis():
    OUT.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    summary: dict = {}
    # ---------- oficial
    off = {}
    for n in ("E85", "E95"):
        a = load_official(n)
        off[n] = a
    genes_off = off["E85"].var_names.astype(str).tolist()
    assert genes_off == off["E95"].var_names.astype(str).tolist()
    summary["official"] = {"n_genes": len(genes_off), "gene_order_sha256": hashlib.sha256("\n".join(genes_off).encode()).hexdigest(),
                           "layers": {n: list(off[n].layers.keys()) for n in off}, "raw_present": {n: off[n].raw is not None for n in off},
                           "obs_columns": list(off["E85"].obs.columns), "unique_symbols": len(set(genes_off))}
    xo = {n: off[n].X.tocsr().astype(np.float32) for n in off}
    osum = {}
    for n, x in xo.items():
        tot = np.asarray(x.expm1().sum(1)).ravel() if True else None
        osum[n] = tot
        d = x.data
        summary["official"][n] = {"shape": list(x.shape), "max": float(d.max()), "min": float(d.min()),
                                  "expm1_row_sum_median": float(np.median(tot)),
                                  "expm1_row_sum_q05_q95": [float(np.percentile(tot, 5)), float(np.percentile(tot, 95))],
                                  "raw_integer_like": bool(np.allclose(d[:100000], np.round(d[:100000])))}
    # ---------- D012
    d = ad.read_h5ad(RAW)
    obs = d.obs
    gid = d.var_names.astype(str).tolist()
    summary["d012"] = {"shape": list(d.shape), "n_unique_ids": len(set(gid)), "first_ids": gid[:5],
                       "starts_with_ENSMUSG": int(sum(g.startswith("ENSMUSG") for g in gid)),
                       "x_integer": bool(np.all(d.X.data == np.round(d.X.data)))}
    # ---------- reconciliação 49.769
    rec = []
    target = 49769
    filters = {"none": np.ones(len(obs), bool), "is_doublet==False": ~obs["is_doublet"].astype(bool).values}
    for t in (0.1, 0.15, 0.2, 0.25):
        filters[f"scrublet<{t}"] = (obs["scrublet_scores"] < t).values
    for t in (5, 8, 10, 12):
        filters[f"percent.mt<{t}"] = (obs["percent.mt"] < t).values
    for t in (500, 600, 700, 800, 1000):
        filters[f"nFeature>={t}"] = (obs["nFeature_RNA"] >= t).values
    for t in (1000, 1500, 2000, 3000):
        filters[f"nCount>={t}"] = (obs["nCount_RNA"] >= t).values
    for t in (5000, 8000):
        filters[f"nCount<{t}"] = (obs["nCount_RNA"] < t).values
    for k, m in filters.items():
        rec.append({"filter": k, "n": int(m.sum()), "diff_to_49769": int(m.sum()) - target})
    for r in (1, 2, 3):  # combinações pares simples
        pass
    names = [k for k in filters if k != "none"]
    for a_, b_ in itertools.combinations(names, 2):
        m = filters[a_] & filters[b_]
        rec.append({"filter": f"{a_} & {b_}", "n": int(m.sum()), "diff_to_49769": int(m.sum()) - target})
    rec = pd.DataFrame(rec)
    rec["abs_diff"] = rec["diff_to_49769"].abs()
    rec.sort_values("abs_diff").to_csv(OUT / "cell_count_reconciliation.csv", index=False)
    stage_n = obs.groupby("Age", observed=True).size()
    subset_hits = []
    for r in range(1, 7):
        for c in itertools.combinations(STAGES, r):
            if int(stage_n[list(c)].sum()) == target:
                subset_hits.append(c)
    # E14.5 sem réplicas etc.
    rep_n = obs.groupby(["Age", "Biological_replicate"], observed=True).size()
    summary["reconciliation"] = {"file_cells": int(len(obs)), "geo_summary": target,
                                 "is_doublet_true": int(obs["is_doublet"].astype(bool).sum()),
                                 "percent_mt_max": float(obs["percent.mt"].max()), "nFeature_min": int(obs["nFeature_RNA"].min()),
                                 "nCount_min": int(obs["nCount_RNA"].min()), "nCount_max": int(obs["nCount_RNA"].max()),
                                 "closest_filters": rec.sort_values("abs_diff").head(5)[["filter", "n"]].to_dict("records"),
                                 "stage_subset_sums_equal_target": [list(c) for c in subset_hits],
                                 "n_by_stage": {k: int(v) for k, v in stage_n.items()},
                                 "n_by_stage_replicate": {f"{a}_{b}": int(v) for (a, b), v in rep_n.items()}}
    # ---------- harmonização de genes
    off_set = set(genes_off)
    exact = [g for g in gid if g in off_set]
    low_map = {}
    for g in genes_off:
        low_map.setdefault(g.lower(), []).append(g)
    case_only = [g for g in gid if g not in off_set and g.lower() in low_map]
    dup_d = pd.Series(gid).duplicated().sum()
    dup_low_d = pd.Series([g.lower() for g in gid]).duplicated().sum()
    dup_low_o = sum(len(v) > 1 for v in low_map.values())
    pos = {g: i for i, g in enumerate(genes_off)}
    shared = [g for g in genes_off if g in set(gid)]
    shared_idx_off = np.array([pos[g] for g in shared])
    gpos = {g: i for i, g in enumerate(gid)}
    shared_idx_d = np.array([gpos[g] for g in shared])
    # ---------- normalização
    x_d_all = log_cp10k(d.X)  # todos os genes de D012
    x_d = x_d_all[:, shared_idx_d]
    xs = {n: xo[n][:, shared_idx_off] for n in xo}
    # pseudobulks (oficial já log1p CP10k)
    pb = {"E8.5": col_mean(xs["E85"]), "E9.5": col_mean(xs["E95"])}
    stage_vals = obs["Age"].astype(str).values
    for s in STAGES:
        pb[s] = col_mean(x_d[stage_vals == s])
    # HVG (E8.5+E9.5 oficial, genes completos) e top changing
    import scanpy as sc

    comb = ad.AnnData(sp.vstack([xo["E85"], xo["E95"]], format="csr"))
    comb.var_names = genes_off
    sc.pp.highly_variable_genes(comb, flavor="seurat", n_top_genes=2000)
    hvg = set(np.array(genes_off)[comb.var["highly_variable"].values])
    m85, m95 = col_mean(xo["E85"]), col_mean(xo["E95"])
    delta_full = m95 - m85
    top500 = set(np.array(genes_off)[np.argsort(-np.abs(delta_full))[:500]])
    sh = set(shared)
    missing_hvg = sorted(hvg - sh)
    missing_top = sorted(top500 - sh)
    gene_stats = {
        "ids_d012": len(gid), "duplicates_exact": int(dup_d), "duplicates_case_insensitive": int(dup_low_d),
        "official_case_insensitive_collisions": int(dup_low_o),
        "overlap_exact": len(exact), "overlap_fraction_of_official": len(exact) / len(genes_off),
        "overlap_fraction_of_d012": len(exact) / len(gid),
        "case_only_matches_not_exact": len(case_only), "case_only_examples": case_only[:20],
        "hvg2000_in_d012": len(hvg & sh), "top500_changing_in_d012": len(top500 & sh),
        "hvg_missing_examples": missing_hvg[:40], "top500_missing_all": missing_top,
        "official_genes_not_in_d012": len(genes_off) - len(shared),
        "d012_ids_not_in_official_examples": [g for g in gid if g not in off_set][:30],
        "d012_ids_not_in_official": len(gid) - len(exact),
        "ensembl_like_official": int(sum(g.startswith("ENSMUSG") for g in genes_off)),
        "gene_id_type": "símbolos de gene (MGI) em ambos",
    }
    missing_names = [g for g in genes_off if g not in set(gid)]
    # genes ausentes mais expressos no oficial
    me = (m85 + m95) / 2
    idx_sorted = np.argsort(-me)
    gene_stats["highest_expressed_official_genes_missing_in_d012"] = [genes_off[i] for i in idx_sorted if genes_off[i] not in set(gid)][:25]
    summary["genes"] = gene_stats
    pd.DataFrame({"gene": genes_off, "in_d012": [g in set(gid) for g in genes_off], "hvg2000": [g in hvg for g in genes_off],
                  "top500_changing": [g in top500 for g in genes_off], "mean_E85": m85, "mean_E95": m95}).to_csv(OUT / "gene_overlap_table.csv", index=False)
    # ---------- QC
    rows = []
    mt_off = np.array([g.lower().startswith("mt-") for g in genes_off])
    mt_d = np.array([g.lower().startswith("mt-") for g in gid])
    for n, lab in (("E85", "official E8.5"), ("E95", "official E9.5")):
        full = xo[n]
        nf = np.diff(full.indptr)
        r = qc_row(lab, xs[n], None, nf, shared, None)
        # UMI aproximado não recuperável: oficial normalizado; reportar soma expm1 (~CP10k) e fração mt em escala normalizada
        r["umi_median"] = None
        r["expm1_sum_median(normalized scale)"] = float(np.median(osum[n]))
        mt_frac = np.asarray(full[:, mt_off].expm1().sum(1)).ravel() / np.maximum(osum[n], 1)
        r["mito_fraction_median"] = float(np.median(mt_frac)); r["n_mt_genes"] = int(mt_off.sum())
        rows.append(r)
    raw_d = d.X.tocsr()
    umi_tot = np.asarray(raw_d.sum(1)).ravel()
    nf_all = np.diff(raw_d.indptr)
    mt_raw = np.asarray(raw_d[:, mt_d].sum(1)).ravel() / umi_tot
    for s in STAGES:
        m = stage_vals == s
        r = qc_row(f"D012 {s}", x_d[m], umi_tot[m], nf_all[m], shared, None)
        r["mito_fraction_median"] = float(np.median(mt_raw[m])); r["n_mt_genes"] = int(mt_d.sum())
        r["umi_median_metadata_nCount"] = float(np.median(obs["nCount_RNA"].values[m]))
        rows.append(r)
    qc = pd.DataFrame(rows)
    qc.to_csv(OUT / "qc_platform_comparison.csv", index=False)
    # ---------- composição
    comp = pd.crosstab(obs["cell_type"], obs["Age"])[STAGES]
    comp_frac = comp / comp.sum()
    comp.to_csv(OUT / "composition_counts.csv"); comp_frac.round(5).to_csv(OUT / "composition_fraction.csv")
    # ---------- pseudobulk e correlações
    pbdf = pd.DataFrame(pb, index=shared)
    pbdf.to_csv(OUT / "pseudobulk_shared_genes.csv.gz")
    C = pbdf.corr()
    C.to_csv(OUT / "pseudobulk_pearson_matrix.csv")
    Cs = pbdf.corr(method="spearman"); Cs.to_csv(OUT / "pseudobulk_spearman_matrix.csv")
    dist = []
    for s in ["E8.5"] + STAGES:
        e = pbdf[s].values - pbdf["E9.5"].values
        dist.append({"stage": s, "euclid_to_E9.5": float(np.linalg.norm(e)), "one_minus_pearson_to_E9.5": float(1 - C.loc[s, "E9.5"]),
                     "mean_abs_diff": float(np.mean(np.abs(e)))})
    dist = pd.DataFrame(dist); dist.to_csv(OUT / "distance_to_E9.5.csv", index=False)
    dd = dist[dist.stage.isin(STAGES)].reset_index(drop=True)
    mono = {}
    for col in ("euclid_to_E9.5", "one_minus_pearson_to_E9.5"):
        v = dd[col].values
        mono[col] = {"values": v.tolist(), "strictly_increasing": bool(np.all(np.diff(v) > 0)),
                     "spearman_vs_days": float(spearmanr([DAYS[s] for s in STAGES], v)[0])}
    # D012 interno: distância à E14.5
    pbd = {s: pbdf[s].values for s in STAGES}
    mono["within_d012_dist_to_E14.5_euclid"] = [float(np.linalg.norm(pbd[s] - pbd["E14.5"])) for s in STAGES]
    summary["distance"] = mono
    # ---------- Δ
    N = len(shared)
    d1 = pbdf["E9.5"].values - pbdf["E8.5"].values
    top500_sh = np.zeros(N, bool)
    top500_sh[np.argsort(-np.abs(d1))[:500]] = True
    hk = np.array([g in set(HOUSEKEEPING) for g in shared])
    results = []
    deltas = {}
    for s in STAGES:
        deltas[f"{s}-E9.5"] = pbdf[s].values - pbdf["E9.5"].values
    for a_, b_ in zip(STAGES[:-1], STAGES[1:]):
        deltas[f"{b_}-{a_}"] = pbdf[b_].values - pbdf[a_].values
    deltas["E16.5-E14.5"] = pbdf["E16.5"].values - pbdf["E14.5"].values
    for name, dl in deltas.items():
        pa, sa = corr_pair(d1, dl)
        pt, st = corr_pair(d1, dl, top500_sh)
        results.append({"delta2": name, "within_d012": "-E9.5" not in name, "pearson_all": pa, "spearman_all": sa,
                        "pearson_top500": pt, "spearman_top500": st, "sd_delta2": float(dl.std()),
                        "sd_delta2_housekeeping": float(dl[hk].std()), "mean_delta2_housekeeping": float(dl[hk].mean()),
                        "mean_delta2_all": float(dl.mean()),
                        "corr_delta2_vs_E9.5_level_spearman": float(spearmanr(dl, pbdf["E9.5"].values)[0])})
    # nulo por permutação (seed 0) para E14.5-E9.5
    rng = np.random.default_rng(SEED)
    base = deltas["E14.5-E9.5"]
    perm = [pearsonr(d1, rng.permutation(base))[0] for _ in range(1000)]
    res = pd.DataFrame(results)
    res.to_csv(OUT / "delta_correlations.csv", index=False)
    # Fracção de variância de Δ(E14.5−E9.5) que é componente "de plataforma": projeção em nível (média E9.5 vs D012)
    # Proxy: regressão de Δ2 sobre o nível de expressão E9.5 e o nível D012 E14.5 (efeito de captura, independente do tempo)
    from numpy.linalg import lstsq

    plat = {}
    for s in STAGES:
        dl = deltas[f"{s}-E9.5"]
        X = np.c_[np.ones(N), pbdf["E9.5"].values, pbdf["E9.5"].values ** 2]
        beta = lstsq(X, dl, rcond=None)[0]
        plat[s] = float(1 - ((dl - X @ beta).var() / dl.var()))
    # componente comum a todos os estágios D012 vs E9.5 (offset de plataforma + biologia comum)
    dm = np.mean([deltas[f"{s}-E9.5"] for s in STAGES], axis=0)
    common_frac = {s: float(np.dot(deltas[f"{s}-E9.5"] - deltas[f"{s}-E9.5"].mean(), dm - dm.mean()) ** 2 /
                            (np.sum((deltas[f"{s}-E9.5"] - deltas[f"{s}-E9.5"].mean()) ** 2) * np.sum((dm - dm.mean()) ** 2))) for s in STAGES}
    # Δ2 corrigido: remove o componente ao nível comum (D012 médio − E9.5) projetando fora; mede o resíduo específico do estágio
    corrected = {}
    for s in ("E14.5", "E16.5", "E18.5", "P0"):
        dl = deltas[f"{s}-E9.5"]
        dc = dl - (np.dot(dl - dl.mean(), dm - dm.mean()) / np.dot(dm - dm.mean(), dm - dm.mean())) * (dm - dm.mean())
        corrected[s] = {"pearson_all_after_projecting_out_common": float(pearsonr(d1, dc)[0]),
                        "spearman_all_after_projecting_out_common": float(spearmanr(d1, dc)[0])}
    summary["delta"] = {"n_shared": N, "perm_null_pearson_E14.5-E9.5": {"mean": float(np.mean(perm)), "sd": float(np.std(perm))},
                        "level_dependence_R2_delta2_on_E9.5_level": plat,
                        "fraction_of_variance_shared_with_mean_d012_offset_r2": common_frac,
                        "corr_after_projecting_out_common_offset": corrected, "n_housekeeping_found": int(hk.sum()),
                        "housekeeping_mean_abs_delta1": float(np.abs(d1[hk]).mean()), "all_mean_abs_delta1": float(np.abs(d1).mean())}
    # ---------- top-k
    tk = []
    for name in ("E14.5-E9.5", "E16.5-E9.5", "E16.5-E14.5", "E18.5-E9.5", "P0-E9.5"):
        for k in (50, 100, 250, 500):
            r = topk_overlap(d1, deltas[name], k, N); r["delta2"] = name
            # recortado apenas aos genes que mudam em D012 no nível comum
            tk.append(r)
    tkdf = pd.DataFrame(tk); tkdf.to_csv(OUT / "topk_overlap.csv", index=False)
    # estabilidade intra-D012: Δ(E16.5−E14.5) vs Δ(E18.5−E16.5) (nível de reprodutibilidade biológica sem plataforma)
    summary["delta"]["within_d012_consecutive_corr"] = {
        f"{a}->{b}|{b}->{c}": corr_pair(deltas[f"{b}-{a}"], deltas[f"{c}-{b}"]) for a, b, c in zip(STAGES[:-2], STAGES[1:-1], STAGES[2:])}
    # reprodutibilidade técnica de Δ1 entre réplicas D012 (split-half de réplicas E14.5) como teto
    reps = obs["Biological_replicate"].astype(str).values
    m14 = stage_vals == "E14.5"
    ra = np.isin(reps, ["r1", "r3", "r5"]) & m14
    rb = np.isin(reps, ["r2", "r4", "r6"]) & m14
    pa_, pb_ = col_mean(x_d[ra]), col_mean(x_d[rb])
    summary["delta"]["E14.5_replicate_split_pseudobulk_pearson"] = float(pearsonr(pa_, pb_)[0])
    # E14.5 vs E9.5: diferença com split de réplicas (efeito plataforma vs ruído de réplica)
    summary["delta"]["E14.5_replicate_split_delta_corr_vs_E9.5"] = [float(pearsonr(d1, pa_ - pbdf["E9.5"].values)[0]), float(pearsonr(d1, pb_ - pbdf["E9.5"].values)[0])]
    # E14.5 normalizado usando só genes compartilhados (sensibilidade de normalização)
    xsh = log_cp10k(d.X[:, shared_idx_d])
    pb_sh = {s: col_mean(xsh[stage_vals == s]) for s in ("E14.5", "E16.5")}
    summary["delta"]["sensitivity_norm_shared_only_pearson_E14.5-E9.5"] = float(pearsonr(d1, pb_sh["E14.5"] - pbdf["E9.5"].values)[0])
    summary["delta"]["sensitivity_norm_shared_only_pearson_E16.5-E9.5"] = float(pearsonr(d1, pb_sh["E16.5"] - pbdf["E9.5"].values)[0])
    summary["tables"] = {"qc": qc.to_dict("records"), "delta_corr": res.to_dict("records"), "topk": tk}
    summary["composition_top_by_stage"] = {s: comp_frac[s].sort_values(ascending=False).head(5).round(4).to_dict() for s in STAGES}
    summary["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    cfg = {"experiment": "E041", "seed": SEED, "date_utc": datetime.now(timezone.utc).isoformat(),
           "sources": {"E85.h5ad": sha(ROOT / "data/E85.h5ad"), "E95.h5ad": sha(ROOT / "data/E95.h5ad"),
                       "gse150817_raw.h5ad (derived)": sha(RAW),
                       **{p.name: sha(p) for p in EXT.glob("*.tsv.gz")}},
           "normalization": "log1p(CP10k), CP10k sobre todos os genes de D012 (antes de restringir aos compartilhados)",
           "hvg": "scanpy highly_variable_genes flavor=seurat n_top_genes=2000 sobre E8.5+E9.5 oficiais (32.285 genes)",
           "top_changing": "500 maiores |mean_log1p(E9.5) - mean_log1p(E8.5)| sobre os 32.285 genes",
           "stages_days": DAYS, "housekeeping_list": HOUSEKEEPING}
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps({k: summary[k] for k in ("genes", "reconciliation", "distance", "delta")}, indent=1, default=str)[:6000])
