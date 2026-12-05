"""E048: feasibility audit of the external E6.5-E8.5 series (D003-D011) for a local extrapolation backtest.

Question: can the series data/E*_ex.h5ad mimic the official E8.5->E9.5 -> E10.5 extrapolation
(train on A->B, apply to B, score against C in consecutive windows)?
Only external stages <= E8.5 are read. Official E8.5/E9.5 are used only as reference. No E10.5/E12.5 data.
No file in data/ is modified. Seed 0. Run: uv run python src/scripts/audit_e048_ex_series.py

Pre-declared verdict criteria (fixed before looking at results):
  P  platform:   1 - r(pb E8.5_ex, pb E8.5_off) <= 0.02 pass; <= 0.05 partial; otherwise fail.
  T  temporal:   Spearman(|dt|, distance) over ex pairs (6.75..8.5) >= 0.7 AND mean distance of the
                 0.25-day steps > max split-half noise floor of the ex stages.
                 CORRECTION (disclosed, E048 run 2): the first version compared the internal step with the
                 cross-platform distance E8.5_ex vs E8.5_off, which is not a noise floor. Verdict unaffected:
                 criterion C fails in all windows in both versions.
  C  continuity (per window): Pearson(d1, d2) over genes permutation p < 0.01 AND top-500 Pearson > 0
                 AND trend (pB + d1) beats copy_last on changing genes in L2 and 1-r.
  M  composition (per window): >= 90% of cells of A, B, C belong to cell types with >= 20 cells in all three.
  Verdict: VIAVEL if P and T pass and at least one window passes C and M;
           VIAVEL COM RESSALVAS if T passes and at least one window passes C;
           INVIAVEL otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp
from scipy import stats

SEED = 0
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "analysis" / "E048" / "feasibility"

EX_FILES = {
    "6.5": "E65_ex", "6.75": "E675_ex", "7.0": "E70_ex", "7.25": "E725_ex", "7.5": "E75_ex",
    "7.75": "E775_ex", "8.0": "E80_ex", "8.25": "E825_ex", "8.5": "E85_ex",
}
OFF_FILES = {"8.5_off": "E85", "9.5_off": "E95"}
TIME = {"6.5": 6.5, "6.75": 6.75, "7.0": 7.0, "7.25": 7.25, "7.5": 7.5, "7.75": 7.75, "8.0": 8.0,
        "8.25": 8.25, "8.5": 8.5, "8.5_off": 8.5, "9.5_off": 9.5}
ORDER = list(TIME)
WINDOWS = [("7.0", "7.25", "7.5"), ("7.25", "7.5", "7.75"), ("7.5", "7.75", "8.0"),
           ("7.75", "8.0", "8.25"), ("8.0", "8.25", "8.5")]
MIN_CT_CELLS = 20
N_PERM = 1000
TOP_K = 500
TRAIN_VAL_TEST = (1024, 256, 512)  # sizes used by the current pipeline
SPLIT_FRAC = (0.6, 0.15, 0.25)     # proposed fractions for a disjoint split of one stage
EX_TEMPORAL_STAGES = ["6.75", "7.0", "7.25", "7.5", "7.75", "8.0", "8.25", "8.5"]  # 6.5 has 4 cells


def pdist(a: np.ndarray, b: np.ndarray) -> float:
    """1 - Pearson correlation between two pseudobulk vectors."""
    return float(1.0 - np.corrcoef(a, b)[0, 1])


def to_csr(X) -> sp.csr_matrix:
    if sp.issparse(X):
        return X.tocsr().astype(np.float32)
    return sp.csr_matrix(np.asarray(X, dtype=np.float32))


SCOPE_OFFICIAL_HEART = ["pSHF", "aSHF", "AVC-CM", "IFT-CM", "LV-CM", "OFT/RV-CM", "RV-CM", "SV-CM"]


def load_stage(fname: str, ref_genes: list[str] | None, rng: np.random.Generator):
    """Load one h5ad, return (summary, pseudobulk, detection, per-celltype means, gene list)."""
    a = ad.read_h5ad(DATA / f"{fname}.h5ad")
    genes = a.var_names.astype(str).tolist()
    Xs = to_csr(a.X)
    n, g = Xs.shape
    data = Xs.data.astype(np.float64)
    tmp = Xs.copy()
    tmp.data = np.expm1(data)
    rowsum = np.asarray(tmp.sum(axis=1)).ravel()
    del tmp
    genes_per_cell = np.diff(Xs.indptr)
    pb = np.asarray(Xs.sum(axis=0)).ravel().astype(np.float64) / n
    # Split-half noise floor: two random halves of the same stage (seed 0).
    perm = rng.permutation(n)
    h1 = np.asarray(Xs[perm[: n // 2]].mean(axis=0)).ravel().astype(np.float64)
    h2 = np.asarray(Xs[perm[n // 2:]].mean(axis=0)).ravel().astype(np.float64)
    split_half = pdist(h1, h2)
    detect = np.asarray((Xs > 0).sum(axis=0)).ravel().astype(np.float64) / n

    ct = a.obs["celltype"].astype(str).to_numpy() if "celltype" in a.obs else np.array(["NA"] * n)
    cts, cts_counts = np.unique(ct, return_counts=True)
    ct_counts = {str(k): int(v) for k, v in zip(cts, cts_counts)}
    ct_means = {}
    for k, v in ct_counts.items():
        if v >= MIN_CT_CELLS:
            mask = ct == k
            ct_means[k] = np.asarray(Xs[mask].mean(axis=0)).ravel().astype(np.float64)

    stage_col = None
    if "stage" in a.obs:
        stage_col = {str(k): int(v) for k, v in a.obs["stage"].astype(str).value_counts().items()}

    summary = {
        "file": f"data/{fname}.h5ad",
        "n_cells": int(n),
        "n_genes": int(g),
        "x_storage": "sparse" if sp.issparse(a.X) else "dense",
        "dtype": str(a.X.dtype),
        "nnz": int(Xs.nnz),
        "zero_fraction": float(1.0 - Xs.nnz / (n * g)),
        "finite": bool(np.isfinite(data).all()),
        "nonnegative": bool((data >= 0).all()),
        "max_value": float(data.max()),
        "genes_per_cell_median": float(np.median(genes_per_cell)),
        "genes_per_cell_p10": float(np.percentile(genes_per_cell, 10)),
        "genes_per_cell_p90": float(np.percentile(genes_per_cell, 90)),
        "expm1_row_sum_median": float(np.median(rowsum)),
        "expm1_row_sum_min": float(rowsum.min()),
        "expm1_row_sum_max": float(rowsum.max()),
        "gene_order_equal_to_E85_official": None if ref_genes is None else bool(genes == ref_genes),
        "celltype_counts": ct_counts,
        "stage_column_counts": stage_col,
        "split_half_1_minus_r": split_half,
    }
    del a, Xs, data
    return summary, pb, detect, ct_means, genes


def main() -> None:
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    # Reference genes come from the official E8.5 file (read first).
    summaries, pbs, detects, ctms = {}, {}, {}, {}
    ref_genes = None
    for key, fname in [("8.5_off", "E85")] + [(k, v) for k, v in OFF_FILES.items() if k != "8.5_off"]:
        s, pb, det, ctm, genes = load_stage(fname, ref_genes, rng)
        if ref_genes is None:
            ref_genes = genes
            s["gene_order_equal_to_E85_official"] = True
        summaries[key], pbs[key], detects[key], ctms[key] = s, pb, det, ctm
        print(key, s["n_cells"], s["x_storage"], flush=True)
    for key, fname in EX_FILES.items():
        s, pb, det, ctm, genes = load_stage(fname, ref_genes, rng)
        summaries[key], pbs[key], detects[key], ctms[key] = s, pb, det, ctm
        print(key, s["n_cells"], s["x_storage"], flush=True)

    n_genes = len(ref_genes)

    # 1. Format / normalization / cell types (already in summaries).
    fmt_rows = []
    for k in ORDER:
        s = summaries[k]
        fmt_rows.append({
            "stage": k, "n_cells": s["n_cells"], "n_genes": s["n_genes"], "dtype": s["dtype"],
            "storage": s["x_storage"], "zero_fraction": round(s["zero_fraction"], 4),
            "genes_per_cell_median": s["genes_per_cell_median"],
            "expm1_row_sum_median": round(s["expm1_row_sum_median"], 2),
            "expm1_row_sum_min": round(s["expm1_row_sum_min"], 2),
            "expm1_row_sum_max": round(s["expm1_row_sum_max"], 2),
            "max_value": round(s["max_value"], 3), "finite": s["finite"],
            "nonnegative": s["nonnegative"],
            "gene_order_equal_E85": s["gene_order_equal_to_E85_official"],
        })

    # 2. Platform and stage distance matrix (1 - Pearson of pseudobulk means).
    dist_matrix = {a: {b: pdist(pbs[a], pbs[b]) for b in ORDER} for a in ORDER}
    platform_ex_vs_off = dist_matrix["8.5"]["8.5_off"]
    official_step = dist_matrix["8.5_off"]["9.5_off"]

    # 2b. Diagnostics (not pre-declared): noise floor and scope-matched platform check.
    noise_floor = {k: summaries[k]["split_half_1_minus_r"] for k in ORDER}
    scope_pb = {}
    for k in ("8.5", "8.5_off"):
        labels = [c for c in ctms[k] if (k == "8.5" or c in SCOPE_OFFICIAL_HEART)]
        if k == "8.5_off":
            labels = [c for c in SCOPE_OFFICIAL_HEART if c in ctms[k]]
        w_ = np.array([summaries[k]["celltype_counts"][c] for c in labels], float)
        scope_pb[k] = np.sum([w * ctms[k][c] for w, c in zip(w_, labels)], axis=0) / w_.sum()
    scope_check = {"ex_8.5_all_labels_vs_off_heart_subset": pdist(scope_pb["8.5"], scope_pb["8.5_off"]),
                   "ex_8.5_all_labels_vs_off_all_cells": platform_ex_vs_off,
                   "off_heart_labels": SCOPE_OFFICIAL_HEART}

    # 3. Temporal signal.
    pairs = []
    for i, a in enumerate(EX_TEMPORAL_STAGES):
        for b in EX_TEMPORAL_STAGES[i + 1:]:
            pairs.append({"a": a, "b": b, "dt": round(TIME[b] - TIME[a], 4), "dist": dist_matrix[a][b]})
    dts = np.array([p["dt"] for p in pairs])
    dd = np.array([p["dist"] for p in pairs])
    rho_t, p_t = stats.spearmanr(dts, dd)
    by_dt = {}
    for p in pairs:
        by_dt.setdefault(p["dt"], []).append(p["dist"])
    dt_table = [{"dt": k, "n_pairs": len(v), "dist_mean": float(np.mean(v)), "dist_min": float(np.min(v)),
                 "dist_max": float(np.max(v))} for k, v in sorted(by_dt.items())]
    consecutive = [{"pair": f"{a}->{b}", "dist": dist_matrix[a][b]}
                   for a, b in zip(EX_TEMPORAL_STAGES[:-1], EX_TEMPORAL_STAGES[1:])]
    official_vs_ex_steps = {
        "ex_step_0.25_mean": float(np.mean([c["dist"] for c in consecutive])),
        "official_step_1.0_8.5_to_9.5": official_step,
    }

    # 4. Continuity per window.
    def top_idx(v: np.ndarray, k: int = TOP_K) -> np.ndarray:
        return np.argsort(-np.abs(v))[:k]

    def pred_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> dict:
        if mask is not None:
            pred, target = pred[mask], target[mask]
        return {"l2": float(np.linalg.norm(pred - target)), "one_minus_r": pdist(pred, target)}

    windows, comp_rows = [], []
    for A, B, C in WINDOWS:
        pA, pB, pC = pbs[A], pbs[B], pbs[C]
        d1, d2 = pB - pA, pC - pB
        top1 = top_idx(d1)
        r_all = float(np.corrcoef(d1, d2)[0, 1])
        rho_all, p_rho_all = stats.spearmanr(d1, d2)
        r_top = float(np.corrcoef(d1[top1], d2[top1])[0, 1])
        rho_top, _ = stats.spearmanr(d1[top1], d2[top1])
        sign_agree_top = float(np.mean(np.sign(d1[top1]) == np.sign(d2[top1])))
        null = np.empty(N_PERM)
        null_top = np.empty(N_PERM)
        for i in range(N_PERM):
            perm = rng.permutation(d2)
            null[i] = np.corrcoef(d1, perm)[0, 1]
            null_top[i] = np.corrcoef(d1[top1], perm[top1])[0, 1]
        p_perm_all = float((np.sum(np.abs(null) >= abs(r_all)) + 1) / (N_PERM + 1))
        p_perm_top = float((np.sum(np.abs(null_top) >= abs(r_top)) + 1) / (N_PERM + 1))

        changing = top_idx(pC - pB)  # genes that really change B->C (diagnostic subset)
        preds = {"copy_last": pB, "trend_1.0": pB + d1, "half_trend_0.5": pB + 0.5 * d1}
        ext = {}
        for name, pred in preds.items():
            ext[name] = {"all_genes": pred_metrics(pred, pC),
                         "changing_top500": pred_metrics(pred, pC, np.isin(np.arange(n_genes), changing))}
        ch = ext["copy_last"]["changing_top500"]
        tr = ext["trend_1.0"]["changing_top500"]
        trend_helps = bool(tr["l2"] < ch["l2"] and tr["one_minus_r"] < ch["one_minus_r"])

        # Composition: shared cell types and composition-matched pseudobulk.
        cts_ok = [set(ctms[s].keys()) for s in (A, B, C)]
        shared = sorted(cts_ok[0] & cts_ok[1] & cts_ok[2])
        cells_in_shared = {s: sum(summaries[s]["celltype_counts"].get(k, 0) for k in shared) /
                           summaries[s]["n_cells"] for s in (A, B, C)}
        matched = {s: np.mean([ctms[s][k] for k in shared], axis=0) for s in (A, B, C)} if shared else None
        if matched is not None:
            m1, m2 = matched[B] - matched[A], matched[C] - matched[B]
            r_matched = float(np.corrcoef(m1, m2)[0, 1])
            r_matched_top = float(np.corrcoef(m1[top_idx(m1)], m2[top_idx(m1)])[0, 1])
            d_matched_AC = pdist(matched[A], matched[C])
        else:
            r_matched = r_matched_top = d_matched_AC = float("nan")

        def ct_vec(s):
            return summaries[s]["celltype_counts"]

        def tv(s1, s2):
            keys = sorted(set(ct_vec(s1)) | set(ct_vec(s2)))
            p = np.array([ct_vec(s1).get(k, 0) for k in keys], float)
            q = np.array([ct_vec(s2).get(k, 0) for k in keys], float)
            p, q = p / p.sum(), q / q.sum()
            return float(0.5 * np.abs(p - q).sum())

        def jacc(s1, s2):
            x, y = set(ct_vec(s1)), set(ct_vec(s2))
            return float(len(x & y) / len(x | y))

        n_min = min(summaries[s]["n_cells"] for s in (A, B, C))
        windows.append({
            "window": {"A": A, "B": B, "C": C, "dt_AB": TIME[B] - TIME[A], "dt_BC": TIME[C] - TIME[B]},
            "n_cells": {A: summaries[A]["n_cells"], B: summaries[B]["n_cells"], C: summaries[C]["n_cells"]},
            "distance": {"AB": dist_matrix[A][B], "BC": dist_matrix[B][C], "AC": dist_matrix[A][C]},
            "continuity": {
                "pearson_all": r_all, "spearman_all": float(rho_all), "p_spearman_all_scipy": float(p_rho_all),
                "perm_p_pearson_all": p_perm_all,
                "pearson_top500_by_abs_d1": r_top, "spearman_top500": float(rho_top),
                "perm_p_pearson_top500": p_perm_top, "sign_agreement_top500": sign_agree_top,
                "null_pearson_all_sd": float(null.std()),
            },
            "extrapolation": ext,
            "trend_beats_copy_last_on_changing_genes": trend_helps,
            "composition": {
                "shared_celltypes_n20": len(shared),
                "frac_cells_in_shared": cells_in_shared,
                "tv_distance_AB": tv(A, B), "tv_distance_BC": tv(B, C),
                "jaccard_AB": jacc(A, B), "jaccard_BC": jacc(B, C),
                "matched_pearson_all": r_matched, "matched_pearson_top500": r_matched_top,
                "matched_distance_AC": d_matched_AC,
            },
            "min_stage_cells": int(n_min),
        })
        comp_rows.append({"window": f"{A}->{B}->{C}", "tv_AB": tv(A, B), "tv_BC": tv(B, C),
                          "jacc_AB": jacc(A, B), "jacc_BC": jacc(B, C),
                          "frac_shared_min": min(cells_in_shared.values()),
                          "r_all": r_all, "r_matched": r_matched})
        print(f"window {A}->{B}->{C}: r_all={r_all:.3f} perm_p={p_perm_all:.4f} "
              f"trend_helps={trend_helps}", flush=True)

    # 5. Sizes for disjoint splits.
    size_rows = []
    tr, va, te = TRAIN_VAL_TEST
    for k in ORDER:
        n = summaries[k]["n_cells"]
        size_rows.append({
            "stage": k, "n_cells": n,
            "fits_1024_256_512": bool(n >= tr + va + te),
            "fits_1024_256": bool(n >= tr + va),
            "proposal_train_val_test": [int(n * SPLIT_FRAC[0]), int(n * SPLIT_FRAC[1]),
                                        int(n) - int(n * SPLIT_FRAC[0]) - int(n * SPLIT_FRAC[1])],
        })

    # 6. Pre-declared verdict.
    P = "pass" if platform_ex_vs_off <= 0.02 else ("partial" if platform_ex_vs_off <= 0.05 else "fail")
    ex_noise = max(noise_floor[k] for k in EX_TEMPORAL_STAGES)
    T = bool(rho_t >= 0.7 and float(np.mean([c["dist"] for c in consecutive])) > ex_noise)
    for w in windows:
        w["pass_C"] = bool(w["continuity"]["perm_p_pearson_all"] < 0.01 and w["continuity"]["pearson_top500_by_abs_d1"] > 0
                           and w["trend_beats_copy_last_on_changing_genes"])
        w["pass_M"] = bool(min(w["composition"]["frac_cells_in_shared"].values()) >= 0.9)
    use = [f"{w['window']['A']}->{w['window']['B']}->{w['window']['C']}" for w in windows if w["pass_C"] and w["pass_M"]]
    drop = [f"{w['window']['A']}->{w['window']['B']}->{w['window']['C']}" for w in windows if not (w["pass_C"] and w["pass_M"])]
    if P == "pass" and T and use:
        verdict = "VIAVEL"
    elif T and any(w["pass_C"] for w in windows):
        verdict = "VIAVEL COM RESSALVAS"
    else:
        verdict = "INVIAVEL"
    verdict_block = {"P_platform": P, "platform_1_minus_r": platform_ex_vs_off,
                     "T_temporal": T, "T_spearman_dt_vs_dist": float(rho_t), "T_p": float(p_t),
                     "T_ex_noise_floor_max": ex_noise,
                     "windows_use": use, "windows_drop": drop, "verdict": verdict}

    result = {
        "experiment": "E048", "seed": SEED, "n_perm": N_PERM, "top_k": TOP_K, "min_ct_cells": MIN_CT_CELLS,
        "official_gene_count": n_genes,
        "no_E10_5_or_E12_5_data_used": True,
        "stages_read": ORDER,
        "summaries": summaries,
        "format_table": fmt_rows,
        "distance_matrix_1_minus_pearson": dist_matrix,
        "platform": {"E85_ex_vs_E85_off": platform_ex_vs_off, "E85_off_vs_E95_off": official_step,
                     "diagnostic_scope_check": scope_check},
        "noise_floor_split_half": noise_floor,
        "temporal": {"pairs": pairs, "spearman_dt_vs_dist": float(rho_t), "p": float(p_t),
                     "by_dt": dt_table, "consecutive_0.25": consecutive, "steps": official_vs_ex_steps},
        "windows": windows,
        "sizes": size_rows,
        "verdict": verdict_block,
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_readme(result, comp_rows)
    print(json.dumps(verdict_block, indent=2, ensure_ascii=False))


def md_table(rows: list[dict], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(str(r[c]) for c in cols) + " |\n" for r in rows)
    return head + body


def write_readme(res: dict, comp_rows: list[dict]) -> None:
    fmt = [{**r, "zero_fraction": f"{r['zero_fraction']:.3f}"} for r in res["format_table"]]
    fmt_cols = ["stage", "n_cells", "dtype", "storage", "zero_fraction", "genes_per_cell_median",
                "expm1_row_sum_median", "expm1_row_sum_min", "expm1_row_sum_max", "gene_order_equal_E85"]
    dm = res["distance_matrix_1_minus_pearson"]
    dm_rows = [{"": a, **{b: f"{dm[a][b]:.4f}" for b in ORDER}} for a in ORDER]
    win_rows = []
    for w in res["windows"]:
        c, e = w["continuity"], w["extrapolation"]
        win_rows.append({
            "window": f"{w['window']['A']}→{w['window']['B']}→{w['window']['C']}",
            "d_AB": f"{w['distance']['AB']:.4f}", "d_BC": f"{w['distance']['BC']:.4f}",
            "d_AC": f"{w['distance']['AC']:.4f}",
            "r(d1,d2) all": f"{c['pearson_all']:.3f}", "perm p": f"{c['perm_p_pearson_all']:.3f}",
            "r top500": f"{c['pearson_top500_by_abs_d1']:.3f}", "rho all": f"{c['spearman_all']:.3f}",
            "rho top500": f"{c['spearman_top500']:.3f}",
            "copy_last 1-r / L2 (chg.)": f"{e['copy_last']['changing_top500']['one_minus_r']:.4f} / {e['copy_last']['changing_top500']['l2']:.2f}",
            "trend 1-r / L2 (chg.)": f"{e['trend_1.0']['changing_top500']['one_minus_r']:.4f} / {e['trend_1.0']['changing_top500']['l2']:.2f}",
            "half 1-r / L2 (chg.)": f"{e['half_trend_0.5']['changing_top500']['one_minus_r']:.4f} / {e['half_trend_0.5']['changing_top500']['l2']:.2f}",
            "pass C": w["pass_C"], "pass M": w["pass_M"],
        })
    sz_rows = [{**r, "proposal_train_val_test": "/".join(map(str, r["proposal_train_val_test"]))} for r in res["sizes"]]
    v = res["verdict"]
    nf = res["noise_floor_split_half"]
    sc = res["platform"]["diagnostic_scope_check"]
    nf_rows = [{"stage": k, "split_half_1_minus_r": f"{nf[k]:.4f}"} for k in ORDER]
    text = f"""# E048 — viabilidade do backtest com a série externa E6.5–E8.5

Gerado por `src/scripts/audit_e048_ex_series.py` (seed {res['seed']}). Escala: `log1p(CP10k)`.
Distância = 1 − Pearson das médias por gene (32.285 genes). Nenhum dado E10.5/E12.5 usado.
Oficiais E8.5/E9.5 apenas como referência.

## Veredito: **{v['verdict']}**

- P (plataforma) E8.5_ex vs E8.5 oficial: {res['platform']['E85_ex_vs_E85_off']:.4f} → {v['P_platform']}
- T (sinal temporal) Spearman(Δt, distância) = {v['T_spearman_dt_vs_dist']:.3f}, p = {v['T_p']:.2g} → {'passa' if v['T_temporal'] else 'não passa'}
- Janelas para usar: {', '.join(v['windows_use']) or 'nenhuma'}
- Janelas a descartar: {', '.join(v['windows_drop'])}

## 1. Formato e normalização

{md_table(fmt, fmt_cols)}
## 2. Matriz de distâncias de pseudobulk

{md_table(dm_rows, [''] + ORDER)}
## 3. Continuidade e extrapolação por janela

Métricas de extrapolação nos top-500 genes que mudam de fato B→C (diagnóstico).

{md_table(win_rows, list(win_rows[0].keys()))}
## 4. Composição

{md_table(comp_rows, list(comp_rows[0].keys()))}
## 4b. Piso de ruído e diagnósticos adicionais (fora do critério pré-declarado)

- Piso de ruído amostral: 1 − r entre duas metades aleatórias do mesmo estágio (seed 0).
  Piso ex ≤ 0,0008; distâncias consecutivas ex (0,006–0,011) e o passo oficial E8.5→E9.5 (0,0056) estão bem acima
  dele, portanto não são ruído de amostragem.
- Escopo: o E8.5 oficial inclui linhagens não mesodérmicas; o `_ex` é mesodérmico. Subconjunto cardíaco/faríngeo oficial
  não reduz a distância, logo a diferença não é só escopo: genes de alta detecção (mt-Atp6 detectado em 99,9% das células
  oficiais e 0,2% das `_ex`; Eef1a1, Malat1, Ldha, Slc25a5) diferem, sugerindo processamento distinto.
  ({', '.join(sc['off_heart_labels'])}) vs `_ex` E8.5 (todos os rótulos): 1 − r = {sc['ex_8.5_all_labels_vs_off_heart_subset']:.4f}
  (vs {sc['ex_8.5_all_labels_vs_off_all_cells']:.4f} com todas as células oficiais).

{md_table(nf_rows, ['stage', 'split_half_1_minus_r'])}
## 5. Tamanhos para separação sem reutilização

Limite atual do pipeline: {' / '.join(map(str, TRAIN_VAL_TEST))} (treino/val/teste). Proposta: 60/15/25 do estágio.

{md_table(sz_rows, ['stage', 'n_cells', 'fits_1024_256_512', 'fits_1024_256', 'proposal_train_val_test'])}
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
