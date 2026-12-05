"""E130: score local de 1 passo (E9.5 real → E10.5) da receita da submissão "extra" (E094 = E085 prod_g1.5_all_f0.5 + corte 0,3).

Mesma régua do E122/E109 (metade A do placar E10.5, referência E9.5, lb_scale); modelo seed 53, seed 42.
Pool E9.5 real 16.667 (seed 1042) → 5.000 geradas → sorteios 42/43/44 de 1.500 → corte.
  extra  γ 1,5, gate all fator 0,5, sem freio no sangue, âncora no vizinho, sorteio uniforme, corte 0,3 em todas as células
  e121   controle: γ 1,5, gate all fator 0,25, corte 0,3 / 0,1 no sangue (esperado 61,68 ± 0,38 do E122)
  sub1   controle: 1 passo pool 5.000 → 1.500, γ_c 1, γ_p 1,5 (esperado 58,62), corte 0,1 no sangue como no E122
Reaproveita os módulos do E122; a lógica do main do E122 não é importável (função única), então a sequência é repetida aqui.

    uv run --no-sync python -m src.scripts.run_e130_extra_onestep
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch

from src.scripts.run_e122_onestep_scores import DRAWS, N_GEN, N_OUT, SEED

OUT = Path("outputs/population_transformer/E130")


def main():
    from common import core_metrics as cm
    from src.scripts.e084_lineage_gate import GATE_SETS, make_gate
    from src.scripts.e086_celltype_knn import to_class
    from src.scripts.run_e028_official_only import read_partition, seed_all
    from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
    from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline
    from src.scripts.run_e081_seed_proxy import checkpoint_of
    import src.scripts.run_e099_blood_weight as e099
    from src.scripts.score_e105_local import lb_scale
    from src.scripts.score_local import N_E105, N_E95, _ler_linhas, _subamostra

    OUT.mkdir(parents=True, exist_ok=True); seed_all(SEED, 4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = cm.to_dense(_ler_linhas("data/E95.h5ad", _subamostra(N_E95))).astype(np.float32)
    sub = _subamostra(N_E105); T = cm.to_dense(_ler_linhas("data/E105.h5ad", sub[cm.split_half(len(sub), 0)[0]])).astype(np.float32)
    path = OUT / "results.json"
    res = {"config": {"seed": SEED, "model_seed": 53, "draws": DRAWS, "n_gen": N_GEN, "n_out": N_OUT, "cut": e099.CUT,
                      "pool_e95": 16667, "knn": str(e099.KNN),
                      "extra": {"gamma": 1.5, "gate": "all", "factor": 0.5, "blood_inside_factor": 1.0, "self_anchor": False, "blood_cut": None},
                      "e121": {"gamma": 1.5, "gate": "all", "factor": 0.25, "self_anchor": False, "blood_cut": 0.1}}}
    save = lambda: path.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n")

    def score(P, cls=None):
        met = {"de_score": cm.de_score(P, T, ref)["score"], "de_direction": cm.de_direction(P, T, ref),
               "mmd_u": cm.mmd_unbiased(P, T, seed=0), "variogram": cm.variogram_score(P, T, seed=0)}
        out = {k: round(v, 2) for k, v in lb_scale(met).items()}
        if cls is not None: out["sangue_pct"] = round(100 * float((cls == "blood").mean()), 1)
        return out

    def summarize(name, runs, **extra):
        out = {k: round(float(np.mean([r[k] for r in runs.values()])), 2) for k in next(iter(runs.values()))}
        out["total_dp"] = round(float(np.std([r["total"] for r in runs.values()], ddof=1)), 2)
        res[name] = out | extra | {"runs": runs}; save(); print(name, out, extra, flush=True)

    genes, _, e95, _, lab95, normalize, encoder, clusterer, model = build_original_pipeline(
        Path("data/E85.h5ad"), Path("data/E95.h5ad"), checkpoint_of(53), SEED, device)
    sup95 = group_support_of(e95[0][0], lab95, 32)

    pool5 = read_partition(Path("data/E95.h5ad"), (5000, 1, 1), SEED + 1000)[0][0][0]
    m, _, _ = rollout_step(model, encoder, normalize, clusterer, pool5, sup95, 1500, SEED, 1.0, 0.0, 32, device, prop_gamma=1.5)
    res["sub1_controle"] = score(m) | {"esperado_E109": 58.62}; save(); print("sub1", res["sub1_controle"], flush=True)
    del m, pool5

    clf = joblib.load(e099.KNN)["classifier"]
    pool = read_partition(Path("data/E95.h5ad"), (16667, 1, 1), SEED + 1000)[0][0][0]
    base = {"surrounding": 1.0, "ambiguous": 1.0, "cardiac": 1.0}
    # (nome, fator do gate, corte no sangue); None = mesmo corte 0,3 em todas as células
    for tag, factor, blood_cut in (("e121_controle", 0.25, 0.1), ("extra_E094", 0.5, None)):
        e099.BLOOD_CUT = blood_cut
        gate = make_gate(genes, pool, GATE_SETS["all"], factor)
        X, _, _ = rollout_step(model, encoder, normalize, clusterer, pool, sup95, N_GEN, SEED, 1.5, 0.0, 32, device,
                               change_gate=gate, self_anchor=False, composition_diag=True)
        cls = to_class(clf.predict(X)); n_blood = int((cls == "blood").sum()); runs = {}
        for ds in DRAWS:
            _, rows = e099.solve_blood_weight(cls, base, None, n=N_OUT, seed=ds)
            runs[ds] = score(e099.apply_cut(X[rows], cls[rows]), cls[rows])
        summarize(tag, runs, sangue_pool_pct=round(100 * n_blood / len(cls), 1), blood_cut=blood_cut)
        del X


if __name__ == "__main__":
    main()
