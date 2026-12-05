"""E107/E108: freio em toda a mudança das células de sangue (E107) e γ 1,4 / 1,3 (E108), sobre a receita E106.

E107 (motivo): o freio do E101 só nas globinas desloca a inflação para outros genes eritroides (E106: Slc25a21 50×,
Slc25a37 28×, Mt1 16× vs E10.5 real). Braços: fator 0,3 e 0,5 em TODOS os genes das células de sangue
(`--blood-inside-all`); resto = E106 (gate all 0,2, âncora própria, γ 1,5/1,5, sangue 15%, corte 0,3 / 0,1 no sangue).
Critérios declarados antes: no sangue Slc25a21/Slc25a37/Mt1 ≤ 3× E10.5 real; hemoglobina mediana 0,17–0,45;
genes/célula de sangue ≥ 1.109; classes fora do sangue inalteradas; ensaio ≥ 59,41 − 0,3.
E108: γ 1,4/1,4 e 1,3/1,3 com o freio escolhido no E107 (sarcômero vs custo no ensaio; decisão do responsável).

    uv run --no-sync python -m src.scripts.run_e107_blood_all_genes run TAG
"""
from __future__ import annotations

import functools
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import anndata as ad
import joblib
import numpy as np
import scipy.sparse as sp

from src.scripts.run_e106_self_anchor import CKPT, SARC, twin_stats

OUT = Path("outputs/population_transformer/E107")
# tag -> (γ, fator dentro do sangue, freio em todos os genes)
ARMS = {"all0.3": (1.5, 0.3, True), "all0.5": (1.5, 0.5, True),
        "g1.4_all0.3": (1.4, 0.3, True), "g1.3_all0.3": (1.3, 0.3, True),
        "g1.4_all0.5": (1.4, 0.5, True), "g1.3_all0.5": (1.3, 0.5, True),
        "g1.4_glob0.3": (1.4, 0.3, False), "g1.3_glob0.3": (1.3, 0.3, False),  # receita E106 com γ menor
        # E107b: 0,3 em todos os genes do sangue + extra nas globinas (total 0,20 / 0,15); alvo hemoglobina 0,45–0,65
        "all0.3_ge0.667": (1.5, 0.3, True, 2 / 3), "all0.3_ge0.5": (1.5, 0.3, True, 0.5)}
WATCH = ("Slc25a21", "Slc25a37", "Mt1", "Slc4a1", "Hbb-y", "Mki67", "Vcan", "Foxp2")


def gen(tag):
    g, b, allg, ge = (*ARMS[tag], 1.0)[:4]; d = OUT / tag / "gen10k"; d.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "src.scripts.run_e075_rollout_e125", "--output-dir", str(d), "--load-checkpoint", str(CKPT),
           "--step-gammas", str(g), str(g), "--lineage-gate", "all", "--lineage-gate-factor", "0.2", "--blood-inside-factor", str(b),
           "--n-cells", "10000", "--e115-cells", "10000", "--final-source-pool-cells", "10000", "--composition-diag", "--self-anchor"]
    if allg: cmd.append("--blood-inside-all")
    if ge != 1.0: cmd += ["--blood-globin-extra", str(ge)]
    print(" ".join(cmd), flush=True); subprocess.run(cmd, check=True)


def proxy(tag):
    import src.scripts.e084_lineage_gate as gt
    import src.scripts.run_e075_rollout_e125 as r75
    import src.scripts.run_e099_blood_weight as e099
    g, b, allg, ge = (*ARMS[tag], 1.0)[:4]
    gt.make_gate = functools.partial(gt.make_gate, blood_inside_factor=b, **({"blood_inside_all": True} if allg else {}),
                                     **({"blood_globin_extra": ge} if ge != 1.0 else {}))
    r75.rollout_step = functools.partial(r75.rollout_step, self_anchor=True)
    e099.FACTORS = (0.2,); e099.PROXY_TARGETS = (0.15,); e099.BLOOD_CUT = 0.1; e099.PROXY_GAMMAS = (g, g)
    stats0 = e099.stats
    e099.stats = lambda M, cls, gidx: stats0(M, cls, gidx) | (twin_stats(M, cls) if len(M) <= 2000 else {})
    e099.OUT = OUT / tag / "proxy"; e099.OUT.mkdir(parents=True, exist_ok=True)
    e099.phase_proxy(lambda m: print(m, flush=True))


def mean_share(X):
    u = np.expm1(X.astype(np.float64)); return (u / u.sum(1, keepdims=True)).mean(0)


def profile(M, cls, fine, genes):
    from src.scripts.e078_fixes import globin_index
    from src.scripts.run_e099_blood_weight import stats
    from src.scripts.run_e100_blood_gamma1 import blood_profile
    pos = {x: i for i, x in enumerate(genes)}; gidx = globin_index(np.array(genes)); sidx = np.array([pos[x] for x in SARC])
    u = np.expm1(M.astype(np.float64)); cm = np.array([str(x).endswith("-CM") for x in fine]); b = cls == "blood"
    shares = {c: mean_share(M[cls == c]) for c in np.unique(cls)}
    return stats(M, cls, gidx) | twin_stats(M, cls) | {
        "sangue": blood_profile(M, b, gidx),
        "sarcomero_cm_media_cp10k": round(float(u[cm][:, sidx].sum(1).mean()), 1),
        "dominante_gt30_pct": round(100 * float(((u.max(1) / u.sum(1)) > 0.3).mean()), 2),
        "pct_medio_por_classe": {c: {gname: round(100 * float(s[pos[gname]]), 3) for gname in WATCH} for c, s in shares.items()}}


def arms(tag):
    from src.m0_contract import validate_task1_output
    from src.scripts.e086_celltype_knn import to_class
    import src.scripts.run_e099_blood_weight as e099
    e099.BLOOD_CUT = 0.1
    clf = joblib.load(e099.KNN)["classifier"]
    src = ad.read_h5ad(OUT / tag / "gen10k/e12_5_rollout_small_zero_0_10000.h5ad"); X = np.asarray(src.X, dtype=np.float32)
    genes = [str(x) for x in src.var_names]; fine = clf.predict(X); cls = to_class(fine)
    w, r = e099.solve_blood_weight(cls, {"surrounding": e099.SURR_W, "ambiguous": 1.0, "cardiac": 1.0}, 0.15)
    M = e099.apply_cut(X[r], cls[r])
    a = ad.AnnData(M, obs=src.obs.iloc[r].copy()); a.var_names = src.var_names
    a.obs_names = [f"E12.5_E107_{tag}_{i}" for i in range(a.n_obs)]
    res = {"peso_sangue": round(w["blood"], 3), "n_sangue_pool": int((cls == "blood").sum()),
           "contrato": validate_task1_output(a, genes, min_cells=638, max_cells=5118)}
    p = OUT / tag / f"e12_5_E107_{tag}_1500.h5ad"; a.write_h5ad(p)
    res |= {"arquivo": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} | profile(M, cls[r], fine[r], genes)
    (OUT / tag / "arm_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n")
    print(tag, json.dumps(res, ensure_ascii=False, default=str), flush=True)


def reference():
    """E106 (mesma análise) e E10.5 real (1.500 células, seed 0, rótulos oficiais)."""
    from src.scripts.e086_celltype_knn import to_class
    import src.scripts.run_e099_blood_weight as e099
    clf = joblib.load(e099.KNN)["classifier"]; res = {}
    a = ad.read_h5ad("outputs/population_transformer/E106/arms/self_sangue15_bc0.1/e12_5_E106_self_sangue15_bc0.1_1500.h5ad")
    X = np.asarray(a.X); fine = clf.predict(X); res["E106"] = profile(X, to_class(fine), fine, [str(x) for x in a.var_names])
    real = ad.read_h5ad("data/E105.h5ad", backed="r"); rows = np.sort(np.random.default_rng(0).choice(real.n_obs, 1500, replace=False))
    R = real.X[rows]; R = np.asarray(R.toarray() if sp.issparse(R) else R, dtype=np.float32); fine = real.obs["celltype"].to_numpy(str)[rows]
    res["E10.5_real"] = profile(R, to_class(fine), fine, real.var_names.to_numpy(str).tolist())
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "reference.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        for f in (gen, arms, proxy): f(a[1])
    elif a[0] == "reference": reference()
