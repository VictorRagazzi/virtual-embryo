"""E122: score local de 1 passo (E9.5 real → E10.5) para a 2ª submissão (E110 γ2) e para a candidata E121.

Mesma régua do E109 (metade A do placar E10.5, referência E9.5, lb_scale); modelo seed 53, encoder/K-means seed 42.
Pool E9.5 real 16.667 (seed 1042) → 5.000 geradas (composição prevista respeitada, como o último passo da produção)
→ sorteios 42/43/44 de 1.500 → corte 0,3 (0,1 nas células de sangue pelo kNN do E094).
  sub2  receita E110 γ2: γ 2, gate all 0,2, globinas do sangue 0,3, âncora própria; sangue natural e sangue
        reponderado até 15% (ou o máximo disponível)
  e121  receita E121: γ 1,5, gate all 0,25, âncora no vizinho; sorteio uniforme (sangue natural, sem cota de dissecção:
        o gabarito E10.5 tem tecido ao redor)
Controle: sub1 1 passo (pool 5.000 → 1.500, γ_c 1, γ_p 1,5) deve reproduzir 58,62 do E109.

    uv run --no-sync python -m src.scripts.run_e122_onestep_scores
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch

OUT = Path("outputs/population_transformer/E122")
SEED = 42; DRAWS = (42, 43, 44); N_GEN = 5000; N_OUT = 1500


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

    OUT.mkdir(parents=True, exist_ok=True); seed_all(SEED, 4); e099.BLOOD_CUT = 0.1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = cm.to_dense(_ler_linhas("data/E95.h5ad", _subamostra(N_E95))).astype(np.float32)
    sub = _subamostra(N_E105); T = cm.to_dense(_ler_linhas("data/E105.h5ad", sub[cm.split_half(len(sub), 0)[0]])).astype(np.float32)
    path = OUT / "results.json"
    res = {"config": {"seed": SEED, "model_seed": 53, "draws": DRAWS, "n_gen": N_GEN, "n_out": N_OUT, "cut": e099.CUT,
                      "blood_cut": e099.BLOOD_CUT, "knn": str(e099.KNN), "pool_e95": 16667}}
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
        res[name] = out | extra | {"runs": runs}; save()
        print(name, {k: v for k, v in out.items()}, extra, flush=True)

    genes, _, e95, _, lab95, normalize, encoder, clusterer, model = build_original_pipeline(
        Path("data/E85.h5ad"), Path("data/E95.h5ad"), checkpoint_of(53), SEED, device)
    sup95 = group_support_of(e95[0][0], lab95, 32)

    # controle: sub1 1 passo, idêntico ao E109
    pool5 = read_partition(Path("data/E95.h5ad"), (5000, 1, 1), SEED + 1000)[0][0][0]
    m, _, _ = rollout_step(model, encoder, normalize, clusterer, pool5, sup95, 1500, SEED, 1.0, 0.0, 32, device, prop_gamma=1.5)
    res["sub1_controle"] = score(m) | {"esperado_E109": 58.62}; save(); print("sub1", res["sub1_controle"], flush=True)
    del m, pool5

    clf = joblib.load(e099.KNN)["classifier"]
    pool = read_partition(Path("data/E95.h5ad"), (16667, 1, 1), SEED + 1000)[0][0][0]
    recipes = {
        "sub2_E110g2": dict(gamma=2.0, gate=make_gate(genes, pool, GATE_SETS["all"], 0.2, blood_inside_factor=0.3), self_anchor=True),
        "e121": dict(gamma=1.5, gate=make_gate(genes, pool, GATE_SETS["all"], 0.25), self_anchor=False),
    }
    base = {"surrounding": 1.0, "ambiguous": 1.0, "cardiac": 1.0}
    for tag, r in recipes.items():
        X, _, _ = rollout_step(model, encoder, normalize, clusterer, pool, sup95, N_GEN, SEED, r["gamma"], 0.0, 32, device,
                               change_gate=r["gate"], self_anchor=r["self_anchor"], composition_diag=True)
        cls = to_class(clf.predict(X)); n_blood = int((cls == "blood").sum())
        targets = {"sanguenat": None}
        if tag.startswith("sub2"): targets["sangue15"] = min(0.15, (n_blood - 1) / N_OUT)
        for tn, tgt in targets.items():
            runs = {}
            for ds in DRAWS:
                _, rows = e099.solve_blood_weight(cls, base, tgt, n=N_OUT, seed=ds)
                runs[ds] = score(e099.apply_cut(X[rows], cls[rows]), cls[rows])
            summarize(f"{tag}_{tn}", runs, alvo_sangue=tgt, sangue_pool_pct=round(100 * n_blood / len(cls), 1))
        del X


if __name__ == "__main__":
    main()
