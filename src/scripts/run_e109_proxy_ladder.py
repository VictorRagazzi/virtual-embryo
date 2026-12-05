"""E109: mesma régua para as receitas candidatas — ensaio de 1 passo (E9.5 real → E10.5) e de 2 passos
(E8.5 real → E9.5 → E10.5), ao lado da nota oficial conhecida (1ª submissão E12.5 = 68,93).

Placar = o do ensaio E099/E106 (metade A do subconjunto do placar E10.5; referência E9.5; escala lb_scale).
Receitas (modelo seed 53 = checkpoint do 64,94; encoder/K-means seed 42):
  sub1    γ_center 1, γ_prop 1,5, sem gate, sem pós-processamento (receita da 1ª submissão, E080)
  e106    γ 1,5, gate all 0,2, globinas do sangue 0,3, âncora própria, sorteio kNN sangue 15%, corte 0,3 / 0,1 no sangue
  e107b   e106 + freio 0,3 em todos os genes do sangue e globinas 0,20 no total
1 passo: pool E9.5 (sub1: 5.000 → 1.500 como no 64,94; e106/e107b: 16.667 → 16.667 (todas; o E9.5 tem pouco sangue) → sorteio 1.500).
2 passos: sub1 = arquivo E081 s53_prod (reescorado aqui); e106/e107b = médias já medidas (E106/E107).
Controle: E081 s53_single (γ3, 1 passo) deve dar 64,94.

    uv run --no-sync python -m src.scripts.run_e109_proxy_ladder
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import anndata as ad
import joblib
import numpy as np
import torch

OUT = Path("outputs/population_transformer/E109")
R = Path("outputs/population_transformer")


def main():
    from common import core_metrics as cm
    from src.scripts.e078_fixes import globin_index
    from src.scripts.e084_lineage_gate import GATE_SETS, make_gate
    from src.scripts.e086_celltype_knn import to_class
    from src.scripts.run_e028_official_only import read_partition, seed_all
    from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
    from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline
    from src.scripts.run_e081_seed_proxy import checkpoint_of
    import src.scripts.run_e099_blood_weight as e099
    from src.scripts.score_e105_local import lb_scale
    from src.scripts.score_local import N_E105, N_E95, _ler_linhas, _subamostra

    OUT.mkdir(parents=True, exist_ok=True); seed = 42; seed_all(seed, 4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = cm.to_dense(_ler_linhas("data/E95.h5ad", _subamostra(N_E95))).astype(np.float32)
    sub = _subamostra(N_E105); T = cm.to_dense(_ler_linhas("data/E105.h5ad", sub[cm.split_half(len(sub), 0)[0]])).astype(np.float32)

    def score(P):
        met = {"de_score": cm.de_score(P, T, ref)["score"], "de_direction": cm.de_direction(P, T, ref),
               "mmd_u": cm.mmd_unbiased(P, T, seed=0), "variogram": cm.variogram_score(P, T, seed=0)}
        return {k: round(v, 2) for k, v in lb_scale(met).items()}

    res = {}
    for nm in ("s53_single", "s53_prod"):
        res[f"E081_{nm}"] = score(np.asarray(ad.read_h5ad(R / f"E081/run/{nm}.h5ad").X, dtype=np.float32)); print(nm, res[f"E081_{nm}"], flush=True)

    genes, e85, e95, lab85, lab95, normalize, encoder, clusterer, model = build_original_pipeline(
        Path("data/E85.h5ad"), Path("data/E95.h5ad"), checkpoint_of(53), seed, device)
    sup95 = group_support_of(e95[0][0], lab95, 32)
    # sub1, 1 passo: mesmo pool do 64,94 (5.000, seed+1000) → 1.500
    pool5 = read_partition(Path("data/E95.h5ad"), (5000, 1, 1), seed + 1000)[0][0][0]
    m, _, _ = rollout_step(model, encoder, normalize, clusterer, pool5, sup95, 1500, seed, 1.0, 0.0, 32, device, prop_gamma=1.5)
    res["sub1_1passo"] = score(m); print("sub1 1 passo", res["sub1_1passo"], flush=True); del m, pool5

    clf = joblib.load(e099.KNN)["classifier"]; gidx = globin_index(np.asarray(genes))
    pool = read_partition(Path("data/E95.h5ad"), (16667, 1, 1), seed + 1000)[0][0][0]
    e099.BLOOD_CUT = 0.1
    for tag, kw in (("e106", {}), ("e107b", {"blood_inside_all": True, "blood_globin_extra": 2 / 3})):
        gate = make_gate(genes, pool, GATE_SETS["all"], 0.2, blood_inside_factor=0.3, **kw)
        X, _, _ = rollout_step(model, encoder, normalize, clusterer, pool, sup95, len(pool), seed, 1.5, 0.0, 32, device,
                               change_gate=gate, self_anchor=True)
        cls = to_class(clf.predict(X)); draws = {}
        for ds in (42, 43, 44):
            w, rows = e099.solve_blood_weight(cls, {"surrounding": 1.0, "ambiguous": 1.0, "cardiac": 1.0}, 0.13, seed=ds)  # E9.5 real tem só 213 células de sangue: 15% inalcançável
            draws[ds] = score(e099.apply_cut(X[rows], cls[rows]))
        res[f"{tag}_1passo"] = {k: round(float(np.mean([d[k] for d in draws.values()])), 2) for k in draws[42]} | {
            "total_dp": round(float(np.std([d["total"] for d in draws.values()], ddof=1)), 2), "draws": draws,
            "sangue_pool_pct": round(100 * float((cls == "blood").mean()), 1)}
        print(tag, "1 passo", {k: v for k, v in res[f"{tag}_1passo"].items() if k != "draws"}, flush=True); del X
    for tag, p in (("e106", R / "E106/proxy_self/proxy_results.json"), ("e107b", R / "E107/all0.3_ge0.667/proxy/proxy_results.json")):
        a = json.loads(p.read_text())["arms"]["f0.2_sangue15"]
        res[f"{tag}_2passos"] = {k.replace("_media", ""): v for k, v in a.items() if k.endswith("_media")} | {"total_dp": a["total_dp"]}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
