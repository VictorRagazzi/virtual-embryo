"""E042: interpolacao E8.5->E9.5->E10.5 com deslocamento gene a gene derivado de D012 (E14.5).

Parte 1 (local, sem leaderboard): preve E9.5 a partir de E8.5 (+ D012 E14.5). REGRA ANTI-VAZAMENTO:
`arm_shifts` so recebe medias de E8.5 e de D012; E9.5 so e lido em `true_delta_diagnostic`
e como alvo do scorer veckit.
Parte 2: submissao E10.5 (E9.5 + D012 E14.5, t=0.2).

    uv run python -m src.scripts.run_e042_d012_interpolation local
    uv run python -m src.scripts.run_e042_d012_interpolation submit
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "scripts"))
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "analysis" / "E042"
SUB = ROOT / "outputs" / "population_transformer" / "E042"
RAW = ROOT / "data/external/GSE150817/derived/gse150817_raw.h5ad"
E036 = ROOT / "outputs/population_transformer/E036/final_pca32_k32_seed42_n1500/e10_5_small_zero_0.1_1500.h5ad"
REF = ROOT / "outputs/population_transformer/E035/pca32_k32_seed42/train/reference.h5ad"
TGT = ROOT / "outputs/population_transformer/E035/pca32_k32_seed42/train/target.h5ad"
GEN_SEED, SCORE_SEED = 42, 0
T_LOCAL = (9.5 - 8.5) / (14.5 - 8.5)
T_SUBMIT = (10.5 - 9.5) / (14.5 - 9.5)
N_BINS = 50
ARMS = ["A0", "A1", "A2", "A3", "A4_k100", "A4_k500"]

CONFIG = {
    "experiment": "E042", "generation_seed": GEN_SEED, "scorer_seed": SCORE_SEED,
    "scorer": "uv run veckit --task T1 --input <arm> --target TGT --reference REF --seed 0 (convencao E039)",
    "reference_h5ad": str(REF.relative_to(ROOT)), "target_h5ad": str(TGT.relative_to(ROOT)),
    "t_local": T_LOCAL, "t_submit": T_SUBMIT, "external": "D012 GSE150817 estagio E14.5 (log1p CP10k proprio, genes compartilhados)",
    "arms": {
        "A0": "copy_last: celulas E8.5 (reference.h5ad, 512)",
        "A1": "d_g = t*(m14_g - m85_g) global",
        "A2": f"r_g = (m14-m85) - f(m85), f = mediana por {N_BINS} bins de quantil de m85 (interp. linear), shift t*r_g",
        "A3": "m14 mapeada por quantil (ranking entre genes) sobre a distribuicao de m85; shift t*(mapped-m85)",
        "A4": "base declarada A2 (regra fixada antes dos scores); somente top-k |r_g|, k em {100,500}; demais genes inalterados",
    },
    "leakage_rule": "nenhum braco usa E9.5; E9.5 so e alvo do scorer e diagnostico pos-hoc de correlacao",
    "selection_rule": ("vencedor = braco com maior de_direction local entre os que tem mmd_u <= mmd_u(A0) + 0.01 "
                       "(1 ponto na escala 0-1 do veckit) e de_direction > de_direction(A0); se nenhum, resultado negativo "
                       "e a submissao usa A2 rotulada 'negative-result arm'. DE/variograma/total reportados mas "
                       "nao preditivos (E039)."),
    "mmd_tolerance": 0.01,
    "clip": "max(X+shift, 0); sem renormalizacao CP10k",
}


# ----------------------------------------------------------------------------- nucleo puro
def binned_median_fit(m_src: np.ndarray, delta: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    edges = np.quantile(m_src, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, m_src, side="right") - 1, 0, n_bins - 1)
    centers, meds = [], []
    for b in range(n_bins):
        sel = idx == b
        if sel.any():
            centers.append(np.median(m_src[sel]))
            meds.append(np.median(delta[sel]))
    centers, meds = np.asarray(centers), np.asarray(meds)
    o = np.argsort(centers)
    return np.interp(m_src, centers[o], meds[o])


def quantile_map(m_src: np.ndarray, m_ext: np.ndarray) -> np.ndarray:
    mapped = np.empty_like(m_ext, dtype=np.float64)
    mapped[np.argsort(m_ext, kind="stable")] = np.sort(m_src)
    return mapped


def arm_shifts(m_src: np.ndarray, m_ext: np.ndarray, t: float) -> dict[str, np.ndarray]:
    """Deslocamentos por gene (genes compartilhados). Entradas: media do estagio-fonte e de D012. Nada mais."""
    m_src, m_ext = np.asarray(m_src, float), np.asarray(m_ext, float)
    delta = m_ext - m_src
    resid = delta - binned_median_fit(m_src, delta)
    out = {"A0": np.zeros_like(m_src), "A1": t * delta, "A2": t * resid,
           "A3": t * (quantile_map(m_src, m_ext) - m_src)}
    for k in (100, 500):
        gate = np.zeros_like(m_src)
        top = np.argsort(-np.abs(resid), kind="stable")[:k]
        gate[top] = (t * resid)[top]
        out[f"A4_k{k}"] = gate
    return out


def apply_shift(x: np.ndarray, shift_full: np.ndarray) -> np.ndarray:
    return np.maximum(x + shift_full[None, :].astype(np.float32), 0).astype(np.float32)


# ----------------------------------------------------------------------------- dados
def sha256(p: Path) -> str:
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def official_mean(name: str):
    a = ad.read_h5ad(ROOT / "data" / f"{name}.h5ad")
    return np.asarray(a.X.mean(0)).ravel().astype(np.float64), a.var_names.to_numpy(), a.n_obs


def d012_mean_e145(genes_official) -> tuple[np.ndarray, np.ndarray]:
    """Media log1p(CP10k) de D012 E14.5 nos genes oficiais; (vetor 32285 com NaN fora, mascara compartilhados)."""
    from audit_e041_analysis import log_cp10k
    d = ad.read_h5ad(RAW)
    d = d[(d.obs["Age"].astype(str) == "E14.5").to_numpy()].copy()
    x = log_cp10k(d.X)
    m = np.asarray(x.mean(0)).ravel()
    pos = pd.Index(d.var_names).get_indexer(genes_official)
    shared = pos >= 0
    full = np.full(len(genes_official), np.nan)
    full[shared] = m[pos[shared]]
    return full, shared


def full_shifts(m_src, m_ext_full, shared, t):
    sh = arm_shifts(m_src[shared], m_ext_full[shared], t)
    out = {}
    for k, v in sh.items():
        f = np.zeros(len(m_src), dtype=np.float32)
        f[shared] = v
        out[k] = f
    return out


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


# ----------------------------------------------------------------------------- Parte 1
def run_local():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "local").mkdir(exist_ok=True)
    cfg = dict(CONFIG)
    cfg["inputs_sha256"] = {"data/E85.h5ad": sha256(ROOT / "data/E85.h5ad"), "reference.h5ad": sha256(REF),
                            "target.h5ad": sha256(TGT), "gse150817_raw.h5ad": sha256(RAW)}
    cfg_path = OUT / "config.json"
    if cfg_path.exists():  # regra de selecao ja registrada antes de pontuar; nao reescrever
        old = json.loads(cfg_path.read_text())
        assert old["selection_rule"] == cfg["selection_rule"]
    else:
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    m85, genes, n85 = official_mean("E85")
    m14, shared = d012_mean_e145(genes)
    print("shared", int(shared.sum()), "rss", rss_gb())
    shifts = full_shifts(m85, m14, shared, T_LOCAL)
    ref = ad.read_h5ad(REF)
    assert np.array_equal(ref.var_names.to_numpy(), genes)
    X = np.asarray(ref.X, dtype=np.float32)
    rows = []
    for arm in ARMS:
        a = ad.AnnData(X=apply_shift(X, shifts[arm]), obs=ref.obs.copy(), var=ref.var.copy())
        p = OUT / "local" / f"{arm}.h5ad"
        a.write_h5ad(p)
        j = OUT / "local" / f"veckit_{arm}.json"
        subprocess.run(["uv", "run", "veckit", "--task", "T1", "--input", str(p), "--target", str(TGT),
                        "--reference", str(REF), "--seed", str(SCORE_SEED), "--out", str(j)], check=True,
                       capture_output=True, text=True, cwd=ROOT)
        met = json.loads(j.read_text())["metrics"]
        rows.append({"arm": arm, **{k: met[k] for k in ("de_score", "de_direction", "mmd_u", "variogram",
                                                           "energy_distance", "pb_rel_err", "composition_JSD",
                                                           "pseudobulk_pearson")}})
        print(arm, rows[-1], flush=True)
    df = pd.DataFrame(rows)
    # seleção pre-registrada
    a0 = df[df.arm == "A0"].iloc[0]
    ok = df[(df.arm != "A0") & (df.mmd_u <= a0.mmd_u + CONFIG["mmd_tolerance"]) & (df.de_direction > a0.de_direction)]
    winner = None if ok.empty else ok.sort_values("de_direction", ascending=False).iloc[0].arm
    df["mmd_delta_vs_A0"] = df.mmd_u - a0.mmd_u
    df["direction_delta_vs_A0"] = df.de_direction - a0.de_direction
    df.to_csv(OUT / "local_metrics.csv", index=False)
    # diagnostico pos-hoc (E9.5 so aqui)
    diag = true_delta_diagnostic(m85, shifts, shared)
    pd.DataFrame(diag).to_csv(OUT / "per_gene_diagnostics.csv", index=False)
    res = {"winner": winner, "negative_result": winner is None, "rule": CONFIG["selection_rule"],
           "n_shared_genes": int(shared.sum()), "wall_s": time.time() - t0, "peak_rss_gb": rss_gb(),
           "metrics": df.to_dict("records"), "per_gene_diagnostics": diag}
    (OUT / "local_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(df.to_string(), "\nwinner:", winner, "diag:", diag)


def true_delta_diagnostic(m85, shifts, shared):
    m95, _, _ = official_mean("E95")  # SOMENTE avaliacao
    true = (m95 - m85)[shared]
    top = np.argsort(-np.abs(true))[:500]
    rows = []
    for arm, s in shifts.items():
        if arm == "A0":
            continue
        d = s[shared].astype(float)
        r = {"arm": arm, "pearson_all": float(pearsonr(d, true)[0]) if d.std() > 0 else float("nan"),
             "spearman_all": float(spearmanr(d, true)[0]) if d.std() > 0 else float("nan"),
             "pearson_top500_true": float(pearsonr(d[top], true[top])[0]) if d[top].std() > 0 else float("nan"),
             "sign_agree_top500_true": float((np.sign(d[top]) == np.sign(true[top])).mean()),
             "shift_norm_over_true_norm": float(np.linalg.norm(d) / np.linalg.norm(true))}
        act = d != 0
        r["n_active_genes"] = int(act.sum())
        r["pearson_active"] = float(pearsonr(d[act], true[act])[0]) if act.sum() > 2 and d[act].std() > 0 else float("nan")
        rows.append(r)
    return rows


# ----------------------------------------------------------------------------- Parte 2
def validate(path: Path, genes, n):
    from src.m0_contract import validate_task1_output
    a = ad.read_h5ad(path)
    rep = validate_task1_output(a, genes, min_cells=n, max_cells=n)
    X = np.asarray(a.X)
    assert X.dtype == np.float32 and np.isfinite(X).all() and (X >= 0).all()
    cp = np.expm1(X).sum(1)
    rep.update({"unique_cells": int(len(np.unique(X, axis=0))), "zero_fraction": float((X == 0).mean()),
                "cp10k_sum_min": float(cp.min()), "cp10k_sum_max": float(cp.max()),
                "max_expr": float(X.max()), "genes_in_official_order": True})
    return rep


def run_submit():
    t0 = time.time()
    SUB.mkdir(parents=True, exist_ok=True)
    res = json.loads((OUT / "local_results.json").read_text())
    winner = res["winner"]
    arm = winner or "A2"
    label = ("winner of pre-registered local rule" if winner else
             "negative-result arm, submitted for leaderboard check")
    m95, genes, n95 = official_mean("E95")
    m14, shared = d012_mean_e145(genes)
    shift = full_shifts(m95, m14, shared, T_SUBMIT)[arm]
    prim = ad.read_h5ad(E036)
    assert np.array_equal(prim.var_names.to_numpy(), genes)
    files = {}
    a = ad.AnnData(X=apply_shift(np.asarray(prim.X, dtype=np.float32), shift), obs=prim.obs.copy(), var=prim.var.copy())
    p1 = SUB / f"e10_5_E036_beta0.1_plus_D012_{arm}_1500.h5ad"
    a.write_h5ad(p1)
    e95 = ad.read_h5ad(ROOT / "data/E95.h5ad")
    idx = np.sort(np.random.default_rng(GEN_SEED).choice(e95.n_obs, 1500, replace=False))
    x95 = np.asarray(e95.X[idx].todense() if hasattr(e95.X, "todense") else e95.X[idx], dtype=np.float32)
    b = ad.AnnData(X=apply_shift(x95, shift), var=e95.var.copy(),
                   obs=pd.DataFrame(index=e95.obs_names[idx].astype(str)))
    p2 = SUB / f"e10_5_copylast_E95_plus_D012_{arm}_1500.h5ad"
    b.write_h5ad(p2)
    for key, p in (("primary", p1), ("secondary", p2)):
        files[key] = {"file": str(p.relative_to(ROOT)), "sha256": sha256(p), "validator": validate(p, genes, 1500)}
    files["primary"]["source_e036"] = {"file": str(E036.relative_to(ROOT)), "sha256": sha256(E036)}
    # magnitude do deslocamento vs E036
    sh = shift[shared]
    cfg = {"experiment": "E042 part 2", "arm": arm, "label": label, "t": T_SUBMIT, "generation_seed": GEN_SEED,
           "mean_abs_shift": float(np.abs(sh).mean()), "max_abs_shift": float(np.abs(sh).max()),
           "n_shared_genes": int(shared.sum()), "n_nonzero_shift_genes": int((shift != 0).sum()),
           "secondary_subsample_seed": GEN_SEED, "secondary_n_source_cells": int(n95),
           "external_data_to_declare": ["GSE150817 (Feulner et al. 2024), estagio E14.5",
                                        "GSE109247 (fonte das replicatas E14.5, WT)"],
           "files": files, "wall_s": time.time() - t0, "peak_rss_gb": rss_gb()}
    (SUB / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["local", "submit"])
    st = ap.parse_args().stage
    np.random.seed(GEN_SEED)
    run_local() if st == "local" else run_submit()
