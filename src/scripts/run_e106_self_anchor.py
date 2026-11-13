"""E106: âncora = própria célula sorteada (sem vizinho mais próximo) na receita E101b.

Motivo (revisão de 2026-11-12): com γ_center 1,5 o decoder escolhe como âncora a célula de origem mais próxima da
posição prevista; grupos que andam muito caem sobre poucas células de fronteira e geram famílias de células quase
idênticas (candidata E101b: 18,9% das células com gêmea, sangue 225 células de 101 âncoras).
Critério declarado antes (aprovado pelo responsável): no ensaio E8.5→E9.5→E10.5 (receita E101b, sangue 15%,
sorteios 42/43/44) a âncora própria não custa mais de 0,3 no total vs base, e a fração de células com gêmea
(Jaccard do suporte > 0,8 com outra célula do arquivo) cai abaixo de 5%.

    uv run --no-sync python -m src.scripts.run_e106_self_anchor proxy {base,self}
    uv run --no-sync python -m src.scripts.run_e106_self_anchor gen      # pool E12.5 10k com --self-anchor
    uv run --no-sync python -m src.scripts.run_e106_self_anchor arms     # sorteio igual à E101b + comparação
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

OUT = Path("outputs/population_transformer/E106")
CKPT = Path("outputs/population_transformer/E077/e075_small_checkpoint_used.pt")
E101B = Path("outputs/population_transformer/E101/gen10k_f0.2_in0.3")
E101B_ARM = Path("outputs/population_transformer/E101/arms/f0.2_in0.3_sangue15_bc0.1/e12_5_f0.2_in0.3_sangue15_bc0.1_1500.h5ad")
SARC = ("Myh6", "Myh7", "Myl7", "Myl2", "Tnnt2", "Actc1")
TWIN_J = 0.8


def twin_stats(M, cls=None):
    """Fração de células cujo vizinho mais parecido (Jaccard dos genes ligados) passa de TWIN_J."""
    B = sp.csr_matrix((np.asarray(M) > 0).astype(np.float32)); I = (B @ B.T).toarray()
    n = np.asarray(B.sum(1)).ravel(); J = I / np.maximum(n[:, None] + n[None, :] - I, 1); np.fill_diagonal(J, 0)
    j = J.max(1); out = {"gemeas_pct": round(100 * float((j > TWIN_J).mean()), 2), "jaccard_nn_mediana": round(float(np.median(j)), 3)}
    if cls is not None:
        cls = np.asarray(cls); out["gemeas_pct_por_classe"] = {c: round(100 * float((j[cls == c] > TWIN_J).mean()), 1)
                                                               for c in np.unique(cls)}
    return out


def proxy(mode: str):
    import src.scripts.e084_lineage_gate as g
    import src.scripts.run_e075_rollout_e125 as r75
    import src.scripts.run_e099_blood_weight as e099
    g.make_gate = functools.partial(g.make_gate, blood_inside_factor=0.3)
    if mode == "self":
        r75.rollout_step = functools.partial(r75.rollout_step, self_anchor=True)
    e099.FACTORS = (0.2,); e099.PROXY_TARGETS = (0.15,); e099.BLOOD_CUT = 0.1
    stats0 = e099.stats
    e099.stats = lambda M, cls, gidx: stats0(M, cls, gidx) | (twin_stats(M, cls) if len(M) <= 2000 else {})
    e099.OUT = OUT / f"proxy_{mode}"; e099.OUT.mkdir(parents=True, exist_ok=True)
    e099.phase_proxy(lambda m: print(m, flush=True))


def gen():
    d = OUT / "gen10k_self"; d.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "src.scripts.run_e075_rollout_e125", "--output-dir", str(d), "--load-checkpoint", str(CKPT),
           "--step-gammas", "1.5", "1.5", "--lineage-gate", "all", "--lineage-gate-factor", "0.2", "--blood-inside-factor", "0.3",
           "--n-cells", "10000", "--e115-cells", "10000", "--final-source-pool-cells", "10000", "--composition-diag", "--self-anchor"]
    print(" ".join(cmd), flush=True); subprocess.run(cmd, check=True)


def profile(M, cls, fine, gidx, sidx):
    from src.scripts.run_e099_blood_weight import stats
    from src.scripts.run_e100_blood_gamma1 import blood_profile
    u = np.expm1(M.astype(np.float64)); cm = np.array([str(x).endswith("-CM") for x in fine])
    return stats(M, cls, gidx) | twin_stats(M, cls) | {
        "sangue": blood_profile(M, cls == "blood", gidx),
        "sarcomero_cm_media_cp10k": round(float(u[cm][:, sidx].sum(1).mean()), 1) if cm.any() else None,
        "dominante_gt30_pct": round(100 * float(((u.max(1) / u.sum(1)) > 0.3).mean()), 2)}


def arms():
    from src.m0_contract import validate_task1_output
    from src.scripts.e078_fixes import globin_index
    from src.scripts.e086_celltype_knn import to_class
    import src.scripts.run_e099_blood_weight as e099
    e099.BLOOD_CUT = 0.1
    clf = joblib.load(e099.KNN)["classifier"]; res = {}
    for tag, d in (("E101b_vizinho", E101B), ("E106_propria", OUT / "gen10k_self")):
        src = ad.read_h5ad(d / "e12_5_rollout_small_zero_0_10000.h5ad"); X = np.asarray(src.X, dtype=np.float32)
        genes = [str(x) for x in src.var_names]; gidx = globin_index(np.array(genes))
        pos = {x: i for i, x in enumerate(genes)}; sidx = np.array([pos[x] for x in SARC])
        fine = clf.predict(X); cls = to_class(fine)
        w, r = e099.solve_blood_weight(cls, {"surrounding": e099.SURR_W, "ambiguous": 1.0, "cardiac": 1.0}, 0.15)
        M = e099.apply_cut(X[r], cls[r])
        res[tag] = {"peso_sangue": round(w["blood"], 3), "pool_classes": {c: round(100 * float((cls == c).mean()), 1) for c in np.unique(cls)},
                    "n_sangue_pool": int((cls == "blood").sum())} | profile(M, cls[r], fine[r], gidx, sidx)
        if tag == "E101b_vizinho":
            res[tag]["igual_arquivo_E101b"] = bool(np.array_equal(M, np.asarray(ad.read_h5ad(E101B_ARM).X)))
        else:
            a = ad.AnnData(M, obs=src.obs.iloc[r].copy()); a.var_names = src.var_names
            a.obs_names = [f"E12.5_E106_self_{i}" for i in range(a.n_obs)]
            res[tag]["contrato"] = validate_task1_output(a, genes, min_cells=638, max_cells=5118)
            p = OUT / "arms/self_sangue15_bc0.1/e12_5_E106_self_sangue15_bc0.1_1500.h5ad"; p.parent.mkdir(parents=True, exist_ok=True)
            a.write_h5ad(p); res[tag] |= {"arquivo": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        print(tag, json.dumps(res[tag], ensure_ascii=False, default=str), flush=True)
    real = ad.read_h5ad("data/E105.h5ad", backed="r"); rows = np.sort(np.random.default_rng(0).choice(real.n_obs, 1500, replace=False))
    R = real.X[rows]; R = np.asarray(R.toarray() if sp.issparse(R) else R, dtype=np.float32)
    fine = real.obs["celltype"].to_numpy(str)[rows]; genes = real.var_names.to_numpy(str); pos = {x: i for i, x in enumerate(genes)}
    res["E10.5_real_1500"] = profile(R, to_class(fine), fine, globin_index(genes), np.array([pos[x] for x in SARC]))
    print("real", json.dumps(res["E10.5_real_1500"], ensure_ascii=False), flush=True)
    (OUT / "arms_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "proxy": proxy(a[1])
    elif a[0] == "gen": gen()
    elif a[0] == "arms": arms()
