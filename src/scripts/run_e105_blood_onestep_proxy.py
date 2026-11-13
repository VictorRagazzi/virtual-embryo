"""E105: sangue de 1 passo no lugar do sangue de 2 passos — teste análogo no ensaio local.

Produção (montagem, sem modelo): E101b com as 225 células de sangue trocadas por sangue (kNN) do E11.5 previsto
(`run_e104_gamma2_blood arm-e101b --fonte e11`).
Ensaio análogo: proxy E8.5 → E9.5 → E10.5 com a receita do E101b (γ 1,5/1,5, gate all 0,2, dentro do sangue 0,3,
corte 0,3 / 0,1 no sangue, sangue 15%, sorteios 42/43/44, modelo seed 53). Braços sobre o mesmo sorteio:
  base   = sem troca (deve reproduzir 59,39 ± 0,12);
  e1     = linhas de sangue trocadas por sangue (kNN) do 1º passo (E9.5 previsto), seed = sorteio;
  real95 = linhas de sangue trocadas por sangue real do E9.5 (rótulo oficial), seed = sorteio (controle "cópia").
Critério declarado antes: se e1 custar > 0,3 vs base, fica a E101b.
Rodar: uv run --no-sync python -m src.scripts.run_e105_blood_onestep_proxy
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import anndata as ad
import joblib
import numpy as np

import src.scripts.run_e099_blood_weight as e099
from src.scripts.e086_celltype_knn import to_class

OUT = Path("outputs/population_transformer/E105")
INSIDE = 0.3; BLOOD_CUT = 0.1; FACTOR = 0.2; TARGET = 0.15


def pick(pool_idx, n, seed):
    """n linhas do pool (sem reposição se couber; senão com reposição)."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(pool_idx, n, replace=len(pool_idx) < n))


def main():
    import torch
    from common import core_metrics as cm
    import src.scripts.e084_lineage_gate as g
    from src.scripts.e078_fixes import globin_index
    from src.scripts.run_e028_official_only import read_partition, seed_all
    from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
    from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline
    from src.scripts.run_e081_seed_proxy import checkpoint_of
    from src.scripts.score_e105_local import lb_scale
    from src.scripts.score_local import N_E105, N_E95, _ler_linhas, _subamostra

    OUT.mkdir(parents=True, exist_ok=True); e099.BLOOD_CUT = BLOOD_CUT
    seed = 42; seed_all(seed, 4); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = checkpoint_of(e099.MODEL_SEED)
    genes, e85, _, lab85, _, normalize, encoder, clusterer, model = build_original_pipeline(
        Path("data/E85.h5ad"), Path("data/E95.h5ad"), ckpt, seed, device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"]); model.eval()
    label = lambda x: clusterer.predict(encoder.transform(normalize(x)))
    pool85 = read_partition(Path("data/E85.h5ad"), (16667, 1, 1), seed + 1000)[0][0][0]
    sup85 = group_support_of(e85[0][0], lab85, 32)
    ref = cm.to_dense(_ler_linhas("data/E95.h5ad", _subamostra(N_E95))).astype(np.float32)
    sub = _subamostra(N_E105); rows_t = sub[cm.split_half(len(sub), 0)[0]]
    T = cm.to_dense(_ler_linhas("data/E105.h5ad", rows_t)).astype(np.float32)
    clf = joblib.load(e099.KNN)["classifier"]; gidx = globin_index(np.asarray(genes))
    gate = g.make_gate(genes, pool85, g.GATE_SETS["all"], FACTOR, blood_inside_factor=INSIDE)
    step = lambda s, sp, n: rollout_step(model, encoder, normalize, clusterer, s, sp, n, seed, 1.5, 0.0, 32, device,
                                         prop_gamma=None, composition_diag=True, change_gate=gate)
    m1, _, _ = step(pool85, sup85, 10000)
    X, _, _ = step(m1, group_support_of(m1, label(m1), 32), 10000)
    cls = to_class(clf.predict(X)); cls1 = to_class(clf.predict(m1)); blood1 = np.flatnonzero(cls1 == "blood")
    lab95 = to_class(ad.read_h5ad("data/E95.h5ad", backed="r").obs["celltype"].to_numpy(str)); blood95 = np.flatnonzero(lab95 == "blood")
    res = {"config": {"inside": INSIDE, "blood_cut": BLOOD_CUT, "factor": FACTOR, "target": TARGET, "gamma": [1.5, 1.5],
                      "draws": list(e099.PROXY_DRAWS), "model_seed": e099.MODEL_SEED, "gen_seed": seed},
           "n_sangue_passo1": int(len(blood1)), "n_sangue_passo2": int((cls == "blood").sum()), "n_sangue_E9.5_real": int(len(blood95)),
           "draws": {}}
    print(res, flush=True)
    base_w = {"surrounding": 1.0, "ambiguous": 1.0, "cardiac": 1.0}
    for ds in e099.PROXY_DRAWS:
        w, rows = e099.solve_blood_weight(cls, base_w, TARGET, seed=ds)
        P = e099.apply_cut(X[rows], cls[rows]); bl = cls[rows] == "blood"; nb = int(bl.sum())
        arms = {"base": P}
        A = P.copy(); A[bl] = e099.apply_cut(m1[pick(blood1, nb, ds)], np.array(["blood"] * nb)); arms["e1"] = A
        # correção (bug apontado na 2ª opinião): _ler_linhas não aceita índices repetidos (repetidos viravam linhas
        # zeradas). Lê as linhas únicas e reindexa; o sorteio com reposição só ocorre porque o E9.5 tem 213 < nb.
        r95 = pick(blood95, nb, ds); u, inv = np.unique(r95, return_inverse=True)
        R95 = cm.to_dense(_ler_linhas("data/E95.h5ad", u)).astype(np.float32)[inv]
        assert (R95.sum(1) > 0).all(), "linha de sangue real vazia"
        R = P.copy(); R[bl] = e099.apply_cut(R95, np.array(["blood"] * nb)); arms["real95"] = R
        res["draws"][ds] = {"n_sangue": nb}
        for name, M in arms.items():
            met = {"de_score": cm.de_score(M, T, ref)["score"], "de_direction": cm.de_direction(M, T, ref),
                   "mmd_u": cm.mmd_unbiased(M, T, seed=0), "variogram": cm.variogram_score(M, T, seed=0)}
            res["draws"][ds][name] = {k: round(v, 2) for k, v in lb_scale(met).items()}
            print(ds, name, res["draws"][ds][name], flush=True)
    for name in ("base", "e1", "real95"):
        v = {k: [res["draws"][d][name][k] for d in e099.PROXY_DRAWS] for k in ("total", "de_score", "de_direction", "mmd_u", "variogram")}
        res[name] = {f"{k}_media": round(float(np.mean(x)), 2) for k, x in v.items()} | {"total_dp": round(float(np.std(v["total"], ddof=1)), 2)}
        res[name]["dif_vs_base_pareada"] = round(float(np.mean(np.array(v["total"]) - np.array([res["draws"][d]["base"]["total"] for d in e099.PROXY_DRAWS]))), 2)
    (OUT / "proxy_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: res[k] for k in ("base", "e1", "real95")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
