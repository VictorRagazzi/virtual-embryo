"""E112: Bateria de desempate pré-submissão entre E110 γ 1,5 e E110 γ 2,0 (só inferência).

Checagens de docs/NEXT_STEPS.md ("Antes da 2ª submissão"):
1. Cenário adverso de sangue no gabarito: pontuar contra T_orig (15,1% de sangue) vs T_b04 (sangue reduzido a 4,0%,
   seed 0, mantendo células não sanguíneas intactas, mesmo método de E087).
2. Seeds de geração do pool (gen_seed 42, 43, 44; model_seed=53 fixo) com sorteios 42/43/44 sobre o pool 10.000 -> 5.000.
3. Efeito do filtro de zeros (corte 0,3 / 0,1 no sangue vs sem filtro 0,0) em gen_seed=42 para separar o ganho de
   amplitude do ganho via redução de genes detectados no variograma.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import anndata as ad
import joblib
import numpy as np
import torch

OUT = Path("outputs/population_transformer/E112")


def build_blood_targets():
    from common import core_metrics as cm
    from src.scripts.e086_celltype_knn import to_class
    from src.scripts.score_local import N_E105, N_E95, _ler_linhas, _subamostra

    ref = cm.to_dense(_ler_linhas("data/E95.h5ad", _subamostra(N_E95))).astype(np.float32)
    sub = _subamostra(N_E105)
    rows = sub[cm.split_half(len(sub), 0)[0]]
    T_orig = cm.to_dense(_ler_linhas("data/E105.h5ad", rows)).astype(np.float32)
    lab = ad.read_h5ad("data/E105.h5ad", backed="r").obs["celltype"].to_numpy(str)[rows]
    cls = to_class(lab)

    # Reduzir sangue a 4% mantendo demais classes intactas (seed 0, como em E087)
    b_idx = np.flatnonzero(cls == "blood")
    n_non_blood = int((cls != "blood").sum())
    frac = 0.04
    k_keep = int(round(frac * n_non_blood / (1.0 - frac)))
    rng = np.random.default_rng(0)
    perm = rng.permutation(b_idx)
    keep = np.ones(len(cls), dtype=bool)
    keep[perm[k_keep:]] = False
    T_b04 = T_orig[keep]
    cls_b04 = cls[keep]

    info = {
        "T_orig": {"cells": int(len(T_orig)), "blood_pct": round(100 * float((cls == "blood").mean()), 2)},
        "T_b04": {"cells": int(len(T_b04)), "blood_pct": round(100 * float((cls_b04 == "blood").mean()), 2)},
    }
    return ref, {"T_orig": T_orig, "T_b04": T_b04}, info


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

    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.1f}s] {m}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    seed = 42
    seed_all(seed, 4)
    e099.BLOOD_CUT = 0.1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ref, targets, tinfo = build_blood_targets()
    log(f"Gabaritos carregados: {tinfo}")

    genes, e85, _, lab85, _, normalize, encoder, clusterer, model = build_original_pipeline(
        Path("data/E85.h5ad"), Path("data/E95.h5ad"), checkpoint_of(53), seed, device
    )
    label = lambda x: clusterer.predict(encoder.transform(normalize(x)))
    pool85 = read_partition(Path("data/E85.h5ad"), (16667, 1, 1), seed + 1000)[0][0][0]
    sup85 = group_support_of(e85[0][0], lab85, 32)
    clf = joblib.load(e099.KNN)["classifier"]
    gate = make_gate(genes, pool85, GATE_SETS["all"], 0.2, blood_inside_factor=0.3)

    def eval_pred(P: np.ndarray, T: np.ndarray) -> dict:
        met = {
            "de_score": cm.de_score(P, T, ref)["score"],
            "de_direction": cm.de_direction(P, T, ref),
            "mmd_u": cm.mmd_unbiased(P, T, seed=0),
            "variogram": cm.variogram_score(P, T, seed=0),
        }
        return {k: round(float(v), 2) for k, v in lb_scale(met).items()} | {
            "genes_mediana": float(np.median((P > 0).sum(1))),
            "genes_media": round(float((P > 0).sum(1).mean()), 1),
        }

    def roll_pool(g: float, gen_seed: int) -> np.ndarray:
        kw = {"change_gate": gate, "self_anchor": True, "composition_diag": False}
        m1, _, _ = rollout_step(model, encoder, normalize, clusterer, pool85, sup85, 10000, gen_seed, g, 0.0, 32, device, **kw)
        X, _, _ = rollout_step(model, encoder, normalize, clusterer, m1, group_support_of(m1, label(m1), 32), 5000, gen_seed, g, 0.0, 32, device, **kw)
        return X

    results = {"targets": tinfo, "by_gen_seed": {}, "summary": {}, "no_cut_check_gs42": {}}
    base_w = {"surrounding": 1.0, "ambiguous": 1.0, "cardiac": 1.0}

    for g in (1.5, 2.0):
        g_key = "g1.5" if g == 1.5 else "g2.0"
        results["by_gen_seed"][g_key] = {}
        for gs in (42, 43, 44):
            X = roll_pool(g, gs)
            cls = to_class(clf.predict(X))
            tgt_s15 = min(0.15, (int((cls == "blood").sum()) - 1) / 1500)
            results["by_gen_seed"][g_key][str(gs)] = {"s15": {}, "nat": {}}

            for mode, tgt_b in (("s15", tgt_s15), ("nat", None)):
                for ds in (42, 43, 44):
                    _, rows = e099.solve_blood_weight(cls, base_w, tgt_b, seed=ds)
                    P_cut = e099.apply_cut(X[rows], cls[rows])
                    rec = {"sangue_pct": round(100 * float((cls[rows] == "blood").mean()), 1)}
                    for tname, T in targets.items():
                        rec[tname] = eval_pred(P_cut, T)
                    results["by_gen_seed"][g_key][str(gs)][mode][str(ds)] = rec

                    # Teste 3: no gen_seed=42 e modo s15, medir também sem filtro (t=0)
                    if gs == 42 and mode == "s15":
                        P_nocut = X[rows].astype(np.float32)
                        results["no_cut_check_gs42"].setdefault(g_key, {})[str(ds)] = {
                            "with_cut": rec["T_orig"],
                            "no_cut": eval_pred(P_nocut, targets["T_orig"]),
                        }
            log(f"Concluído {g_key} gen_seed={gs}")
            del X

    # Agregar médias
    for g_key in ("g1.5", "g2.0"):
        results["summary"][g_key] = {}
        for mode in ("s15", "nat"):
            results["summary"][g_key][mode] = {}
            for tname in ("T_orig", "T_b04"):
                # Média apenas em gen_seed=42 (3 sorteios, como no E110) e média nos 3 gen_seeds x 3 sorteios (9 runs)
                runs_gs42 = [results["by_gen_seed"][g_key]["42"][mode][str(ds)][tname] for ds in (42, 43, 44)]
                runs_all9 = [
                    results["by_gen_seed"][g_key][str(gs)][mode][str(ds)][tname]
                    for gs in (42, 43, 44)
                    for ds in (42, 43, 44)
                ]
                By_gs = [
                    float(np.mean([results["by_gen_seed"][g_key][str(gs)][mode][str(ds)][tname]["total"] for ds in (42, 43, 44)]))
                    for gs in (42, 43, 44)
                ]
                results["summary"][g_key][mode][tname] = {
                    "gs42_mean": {k: round(float(np.mean([r[k] for r in runs_gs42])), 2) for k in runs_gs42[0]},
                    "gs42_dp_total": round(float(np.std([r["total"] for r in runs_gs42], ddof=1)), 2),
                    "all9_mean": {k: round(float(np.mean([r[k] for r in runs_all9])), 2) for k in runs_all9[0]},
                    "by_gen_seed_totals": [round(x, 2) for x in By_gs],
                    "dp_across_gen_seeds": round(float(np.std(By_gs, ddof=1)), 2),
                }

    for g_key in ("g1.5", "g2.0"):
        for cut_mode in ("with_cut", "no_cut"):
            runs = [results["no_cut_check_gs42"][g_key][str(ds)][cut_mode] for ds in (42, 43, 44)]
            results["no_cut_check_gs42"][g_key][f"{cut_mode}_mean"] = {
                k: round(float(np.mean([r[k] for r in runs])), 2) for k in runs[0]
            }

    out_file = OUT / "results.json"
    out_file.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    log(f"Salvo em {out_file}")
    print(json.dumps(results["summary"], indent=2, ensure_ascii=False))
    print("NO CUT CHECK:", json.dumps(results["no_cut_check_gs42"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
