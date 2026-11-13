"""E079 (produção): validação estrutural, SHA-256, fração de células de sangue (globinas ≥5% e ≥20% das contagens
expm1), gene dominante e composição dos E11.5/E12.5 com γ_prop/teto. Só análise.

    uv run --no-sync python -m src.scripts.analyze_e079_production
    uv run --no-sync python -m src.scripts.analyze_e079_production E080 E079/prod_g3_g2_same_none   # E080: outro dir + braços extras
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np

from src.m0_contract import validate_task1_output
from src.scripts.e078_fixes import globin_diagnostics, globin_index
from src.scripts.e079_composition import top_groups
from src.scripts.run_e028_official_only import read_partition
from src.scripts.run_e076_gamma_rollout_proxy import stored_max
from src.scripts.run_e079_prop_proxy import blood

P = Path("outputs/population_transformer")
F115, F125 = "e11_5_pred_5000.h5ad", "e12_5_rollout_small_zero_0_1500.h5ad"
# Adendo do responsável: composição por marcadores (limiar fixo por linhagem = p90 da fração no E10.5 real,
# definido antes de olhar as previsões). A distância L1 ao E10.5 real só descreve a mudança; não é alvo.
LINEAGES = {"blood": ("Hbb-y", "Hba-x", "Hbb-bh1", "Hba-a1", "Hbb-bs", "Hbb-bt", "Hba-a2"),
            "neural": ("Sox2", "Pax6", "Sox1", "Tubb3", "Elavl4"),
            "mesenchyme": ("Prrx1", "Col1a1", "Col3a1", "Twist1"),
            "cardiac_muscle": ("Myl7", "Tnnt2", "Actc1", "Myl4"),
            "endoderm_liver": ("Afp", "Alb", "Apoa2", "Ttr"),
            "endothelium": ("Cdh5", "Pecam1", "Kdr"),
            "epithelium_ectoderm": ("Krt8", "Krt18", "Epcam")}


def lineage_shares(matrix, idx: dict) -> dict:
    counts = np.expm1(np.asarray(matrix, dtype=np.float64)); total = counts.sum(1)
    return {k: counts[:, v].sum(1) / total for k, v in idx.items()}


def lineage_pct(matrix, idx: dict, thr: dict) -> dict:
    return {k: 100 * float((s > thr[k]).mean()) for k, s in lineage_shares(matrix, idx).items()}


def diversity(proportion) -> dict:
    p = np.asarray(proportion, dtype=np.float64); nz = p[p > 0]
    return {"groups_gt_1pct": int((p > 0.01).sum()), "shannon_entropy_nats": float(-(nz * np.log(nz)).sum())}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(exp: str = "E079", extra: tuple = ()) -> None:
    genes = ad.read_h5ad("data/E105.h5ad", backed="r").var_names.to_numpy(str)
    gidx = globin_index(genes); real_max = stored_max("data/E105.h5ad")
    real = read_partition(Path("data/E105.h5ad"), (5000, 1, 1), 2077)[0][0][0]
    pos = {g: i for i, g in enumerate(genes)}
    lidx = {k: np.asarray([pos[g] for g in v if g in pos]) for k, v in LINEAGES.items()}
    thr = {k: float(np.quantile(v, 0.9)) for k, v in lineage_shares(real, lidx).items()}  # fixado no E10.5 real
    out = {"real_max_E10.5": real_max, "real_E10.5_5000_seed2077": globin_diagnostics(real, gidx, real_max) | blood(real, gidx),
           "lineage_markers_used": {k: [str(genes[i]) for i in v] for k, v in lidx.items()},
           "lineage_threshold_p90_E10.5_real": thr, "lineage_pct_real": {}, "runs": {}}
    out["lineage_pct_real"]["E10.5"] = lineage_pct(real, lidx, thr); del real
    for stage, path in (("E8.5", "data/E85.h5ad"), ("E9.5", "data/E95.h5ad")):
        x = read_partition(Path(path), (5000, 1, 1), 2077)[0][0][0]
        out["lineage_pct_real"][stage] = lineage_pct(x, lidx, thr); out[f"real_{stage}_5000_seed2077_blood"] = blood(x, gidx); del x
    ref_vec = np.array(list(out["lineage_pct_real"]["E10.5"].values()))
    l1 = lambda d: float(np.abs(np.array(list(d.values())) - ref_vec).sum())
    for stage in ("E8.5", "E9.5"): out["lineage_pct_real"][stage + "_L1_to_E10.5"] = l1(out["lineage_pct_real"][stage])
    print("limiares p90 E10.5:", {k: round(v, 5) for k, v in thr.items()}, flush=True)
    print("real:", json.dumps(out["lineage_pct_real"]), flush=True)
    runs = {d.name: d for d in [*sorted((P / exp).glob("prod_*")), *(P / e for e in extra)] if (d / F125).exists()}
    for name, d in runs.items():
        rep = json.loads((d / "report.json").read_text())
        out.setdefault("real_composition_E075_kmeans", {k: {"max": max(v["group_proportion"]), "top3": top_groups(v["group_proportion"])}
                                                        | diversity(v["group_proportion"])
                                                        for k, v in rep["stats"].items() if "real" in k})
        rec = {"dir": str(d)}
        for stage, f in (("E11.5", F115), ("E12.5", F125)):
            a = ad.read_h5ad(d / f); X = np.asarray(a.X)
            r = {"path": str(d / f), "sha256": sha(d / f)} | globin_diagnostics(X, gidx, real_max) | blood(X, gidx)
            r["median_cell_globin_share_pct"] = 100 * float(np.median(lineage_shares(X, {"g": lidx["blood"]})["g"]))
            r["lineage_pct"] = lineage_pct(X, lidx, thr); r["lineage_L1_to_E10.5_real"] = l1(r["lineage_pct"])
            if stage == "E12.5":
                r["contract"] = validate_task1_output(a, genes, min_cells=638, max_cells=5118) | {
                    "finite": bool(np.isfinite(X).all()), "nonneg": bool((X >= 0).all()), "float32": X.dtype == np.float32,
                    "shape": list(X.shape), "gene_order_official": bool(np.array_equal(a.var_names.to_numpy(str), genes))}
            key = "E11.5_pred" if stage == "E11.5" else "E12.5_pred"
            r["relabel_max"] = max(rep["stats"][key]["group_proportion"])
            r["relabel_top3"] = top_groups(rep["stats"][key]["group_proportion"])
            r["relabel_diversity"] = diversity(rep["stats"][key]["group_proportion"])
            comp = rep["steps"]["step1_e115" if stage == "E11.5" else "step2_e125"].get("composition")
            if comp: r["composition"] = comp
            rec[stage] = r; del X
        out["runs"][name] = rec
        print(name, {s: {k: round(rec[s][k], 2) for k in ("pct_blood_ge5", "pct_blood_ge20", "top_share_median_pct",
                                                            "top_share_p90_pct", "pct_cells_above_real_max")}
                     for s in ("E11.5", "E12.5")}, rec["E12.5"]["sha256"][:12], flush=True)
    (P / exp / "production_report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "E079", tuple(sys.argv[2:]))
