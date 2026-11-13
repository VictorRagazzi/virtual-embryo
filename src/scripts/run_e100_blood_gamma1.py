"""E100: γ=1 nos grupos eritroides (E078 B) + freio fator 0,2, para conter a inflação de hemoglobina dentro do sangue.

Motivo (E099): o sangue previsto no E12.5 tem hemoglobina mediana 99,6% e, depois do corte 0,3, ~20–26 genes por
célula (real E10.5: 17% e ~1.600). Pergunta: com γ=1 nos grupos eritroides o perfil do sangue fica plausível e o corte
0,3 pode ser mantido?
Critério biológico declarado antes (células de sangue, depois do corte): genes/célula mediana > 1.000 e hemoglobina
mediana ≤ 60%. Comparação: E099 f0.2 (mesma receita sem γ=1 no sangue) e E10.5 real.
Pool: run_e075_rollout_e125 --lineage-gate all --lineage-gate-factor 0.2 --erythroid-gamma per_step
--erythroid-step-gamma 1 (10k células, seed 42, modelo seed 53). Sorteio idêntico ao E099 (kNN do E094, ao redor 0,15,
peso do sangue por bisseção para natural/15%/20%, seed 42, corte 0,3).
Rodar: uv run --no-sync python -m src.scripts.run_e100_blood_gamma1
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import anndata as ad
import joblib
import numpy as np

from src.scripts.e086_celltype_knn import to_class
from src.scripts.run_e099_blood_weight import CUT, KNN, N_OUT, SURR_W, TARGETS, solve_blood_weight, stats

OUT = Path("outputs/population_transformer/E100")
POOLS = {"E099_f0.2": Path("outputs/population_transformer/E099/gen10k_f0.2/e12_5_rollout_small_zero_0_10000.h5ad"),
         "E100_f0.2_ery1": OUT / "gen10k_f0.2_ery1/e12_5_rollout_small_zero_0_10000.h5ad"}
E11 = {"E099_f0.2": Path("outputs/population_transformer/E099/gen10k_f0.2/e11_5_pred_10000.h5ad"),
       "E100_f0.2_ery1": OUT / "gen10k_f0.2_ery1/e11_5_pred_10000.h5ad"}


def blood_profile(M, mask, gidx):
    """Perfil das células de sangue: hemoglobina (fração expm1) e genes detectados, mediana e quantis."""
    if not mask.any(): return {"n": 0}
    u = np.expm1(M[mask].astype(np.float64)); glob = u[:, gidx].sum(1) / u.sum(1); ng = (M[mask] > 0).sum(1)
    return {"n": int(mask.sum()), "hemo_mediana": round(float(np.median(glob)), 3),
            "hemo_p10_p90": [round(float(q), 3) for q in np.quantile(glob, [.1, .9])],
            "genes_mediana": float(np.median(ng)), "genes_p10_p90": [float(q) for q in np.quantile(ng, [.1, .9])],
            "pct_lt200_genes": round(100 * float((ng < 200).mean()), 1)}


def main():
    from src.m0_contract import validate_task1_output
    from src.scripts.e078_fixes import globin_index
    clf = joblib.load(KNN)["classifier"]; res = {}
    # referência: E10.5 real (3.000 células, seed 0), rótulos oficiais
    real = ad.read_h5ad("data/E105.h5ad", backed="r"); rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(real.n_obs, 3000, replace=False)); R = real[rows].to_memory()
    XR = np.asarray(R.X.toarray() if hasattr(R.X, "toarray") else R.X, dtype=np.float32)
    genes = np.array([str(g) for g in R.var_names]); gidx = globin_index(genes)
    res["E10.5_real"] = blood_profile(XR, to_class(R.obs["celltype"].to_numpy(str)) == "blood", gidx)
    print("E10.5 real", res["E10.5_real"], flush=True)
    for tag, path in POOLS.items():
        if E11[tag].exists():
            e11 = ad.read_h5ad(E11[tag]); X11 = np.asarray(e11.X, dtype=np.float32)
            res[f"{tag}_E11.5"] = blood_profile(X11, to_class(clf.predict(X11)) == "blood", gidx); del X11
        src = ad.read_h5ad(path); X = np.asarray(src.X, dtype=np.float32)
        assert list(map(str, src.var_names)) == list(genes)
        cls = to_class(clf.predict(X)); blood = cls == "blood"
        res[f"{tag}_pool"] = stats(X, cls, gidx) | {"sangue_antes_corte": blood_profile(X, blood, gidx),
                                                     "sangue_depois_corte": blood_profile(np.where(X < CUT, 0, X), blood, gidx)}
        print(tag, json.dumps(res[f"{tag}_pool"], ensure_ascii=False), flush=True)
        if not tag.startswith("E100"): continue
        base = {"surrounding": SURR_W, "ambiguous": 1.0, "cardiac": 1.0}
        for t in TARGETS:
            name = f"f0.2_ery1_sangue{'nat' if t is None else int(round(100 * t))}"
            try:
                w, r = solve_blood_weight(cls, base, t)
            except ValueError as e:
                res[name] = {"erro": str(e)}; print(name, e); continue
            M = np.where(X[r] < CUT, 0, X[r]).astype(np.float32)
            a = ad.AnnData(M, obs=src.obs.iloc[r].copy()); a.var_names = src.var_names
            a.obs_names = [f"E12.5_{name}_{i}" for i in range(a.n_obs)]
            validate_task1_output(a, list(genes), min_cells=638, max_cells=5118)
            p = OUT / f"arms/{name}/e12_5_{name}_{N_OUT}.h5ad"; p.parent.mkdir(parents=True, exist_ok=True); a.write_h5ad(p)
            res[name] = {"peso_sangue": round(w["blood"], 3), "arquivo": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} \
                | stats(M, cls[r], gidx) | {"sangue": blood_profile(M, cls[r] == "blood", gidx)}
            print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
