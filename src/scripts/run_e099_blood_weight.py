"""E099: freio menor (fator 0,2 vs 0,5) e peso maior para células de sangue no sorteio da dissecção.

Hipótese (do responsável): o E12.5 tem ~15–20% de sangue (E10.5 real 15,3%; com o mesmo filtro de dissecção aplicado
ao E10.5 real o sangue vai a ~19%). Hoje a candidata tem 5,2% de sangue (classificador) e 17,3% de células com
hemoglobina ≥5%: ~12% são células de outros tipos "sujas" de hemoglobina. Fator menor tira a sujeira; peso maior
repõe sangue verdadeiro.

Fase prod: pools de 10.000 células E12.5 (run_e075_rollout_e125, γ 1,5/1,5, gate all, fator 0,5 ou 0,2, seed 42,
modelo seed 53) → kNN do E094 → sorteio de 1.500 (seed 42; tecido ao redor 0,15; peso do sangue ajustado por
bisseção para o alvo de 5/15/20% de células de sangue) → corte 0,3 → validação.
Fase proxy: E8.5 real → E9.5 → E10.5 (modelo seed 53, γ 1,5, gate all, fator 0,5 ou 0,2, 10.000 células no passo 2);
kNN do E094; sorteio de 1.500 sem filtro de dissecção (gabarito tem tecido ao redor), sangue natural (peso 1) vs alvo
15% (≈ E10.5 real), sorteios 42/43/44; corte 0,3; nota local contra a metade A do placar.
Rodar: uv run --no-sync python -m src.scripts.run_e099_blood_weight --phase {prod,proxy,all}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import anndata as ad
import joblib
import numpy as np

from src.scripts.e086_celltype_knn import CLASSES, draw_arm, to_class

OUT = Path("outputs/population_transformer/E099")
KNN = Path("outputs/population_transformer/E094/knn_full.joblib")
FACTORS = (0.5, 0.2)
TARGETS = (None, 0.15, 0.20)  # None = peso 1 (atual)
SURR_W = 0.15; N_OUT = 1500; SEED = 42; CUT = 0.3; MODEL_SEED = 53
PROXY_DRAWS = (42, 43, 44); PROXY_TARGETS = (None, 0.15)
PROXY_GAMMAS = (1.5, 1.5)  # E104: γ de cada passo do ensaio (padrão idêntico ao E099: 1,5 nos dois passos)
BLOOD_CUT = None  # E101: corte próprio para as células classificadas como sangue (None = CUT para todas, como no E099)


def apply_cut(M, cls):
    """Zera valores < CUT; com BLOOD_CUT, as células de sangue usam BLOOD_CUT."""
    thr = np.full((len(M), 1), CUT, dtype=np.float32)
    if BLOOD_CUT is not None: thr[np.asarray(cls) == "blood"] = BLOOD_CUT
    return np.where(M < thr, 0, M).astype(np.float32)


def solve_blood_weight(classes, base: dict, target, n=N_OUT, seed=SEED):
    """Peso do sangue (bisseção em log) cujo sorteio real atinge `target` de células de sangue; None = peso 1."""
    if target is None:
        w = dict(base, blood=1.0); return w, draw_arm(classes, w, n, seed)
    nb = int((classes == "blood").sum())
    if nb < target * n:
        raise ValueError(f"só {nb} células de sangue para alvo {target:.0%} de {n}")
    lo, hi = 0.0, 7.0  # log2 do peso
    for _ in range(40):
        mid = (lo + hi) / 2; w = dict(base, blood=2 ** mid)
        rows = draw_arm(classes, w, n, seed); f = float((classes[rows] == "blood").mean())
        if abs(f - target) < 0.5 / n: break
        lo, hi = (mid, hi) if f < target else (lo, mid)
    return w, rows


def stats(M, cls, gidx):
    u = np.expm1(M.astype(np.float64)); tot = u.sum(1); glob = u[:, gidx].sum(1) / tot
    g5 = glob >= 0.05
    return {"comp": {c: round(100 * float((cls == c).mean()), 1) for c in CLASSES},
            "hemoglobina_ge5": round(100 * float(g5.mean()), 1),
            "hemoglobina_ge20": round(100 * float((glob >= 0.2).mean()), 1),
            "sujas_ge5_nao_sangue": round(100 * float((g5 & (cls != "blood")).mean()), 1),
            "genes_por_celula": float(np.median((M > 0).sum(1))),
            "dominante_p90": round(float(np.quantile(u.max(1) / tot, 0.9)), 4)}


def phase_prod(log):
    from src.m0_contract import validate_task1_output
    from src.scripts.e078_fixes import globin_index
    clf = joblib.load(KNN)["classifier"]; res = {}
    for f in FACTORS:
        src = ad.read_h5ad(OUT / f"gen10k_f{f}/e12_5_rollout_small_zero_0_10000.h5ad")
        X = np.asarray(src.X, dtype=np.float32); genes = [str(g) for g in src.var_names]; gidx = globin_index(np.array(genes))
        cls = to_class(clf.predict(X))
        res[f"f{f}_pool10k"] = stats(X, cls, gidx) | {"n_sangue_disponivel": int((cls == "blood").sum())}
        log(f"f{f} pool: {res[f'f{f}_pool10k']}")
        base = {"surrounding": SURR_W, "ambiguous": 1.0, "cardiac": 1.0}
        for t in TARGETS:
            name = f"f{f}_sangue{'nat' if t is None else int(round(100 * t))}"
            try:
                w, rows = solve_blood_weight(cls, base, t)
            except ValueError as e:
                res[name] = {"erro": str(e)}; log(f"{name}: {e}"); continue
            M = apply_cut(X[rows], cls[rows])
            a = ad.AnnData(M, obs=src.obs.iloc[rows].copy()); a.var_names = src.var_names
            a.obs_names = [f"E12.5_{name}_{i}" for i in range(a.n_obs)]
            validate_task1_output(a, genes, min_cells=638, max_cells=5118)
            p = OUT / f"arms/{name}/e12_5_{name}_1500.h5ad"; p.parent.mkdir(parents=True, exist_ok=True); a.write_h5ad(p)
            res[name] = {"peso_sangue": round(w["blood"], 3), "arquivo": str(p),
                         "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} | stats(M, cls[rows], gidx)
            log(f"{name}: {res[name]}")
        (OUT / "prod_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


def phase_proxy(log):
    import torch
    from common import core_metrics as cm
    from src.scripts.e078_fixes import globin_index
    from src.scripts.e084_lineage_gate import GATE_SETS, make_gate
    from src.scripts.run_e028_official_only import read_partition, seed_all
    from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
    from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline
    from src.scripts.run_e081_seed_proxy import checkpoint_of
    from src.scripts.score_e105_local import lb_scale
    from src.scripts.score_local import N_E105, N_E95, _ler_linhas, _subamostra

    seed = 42; seed_all(seed, 4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = checkpoint_of(MODEL_SEED)
    genes, e85, _, lab85, _, normalize, encoder, clusterer, model = build_original_pipeline(
        Path("data/E85.h5ad"), Path("data/E95.h5ad"), ckpt, seed, device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"]); model.eval()
    label = lambda x: clusterer.predict(encoder.transform(normalize(x)))
    pool85 = read_partition(Path("data/E85.h5ad"), (16667, 1, 1), seed + 1000)[0][0][0]
    sup85 = group_support_of(e85[0][0], lab85, 32)
    ref = cm.to_dense(_ler_linhas("data/E95.h5ad", _subamostra(N_E95))).astype(np.float32)
    sub = _subamostra(N_E105); rows_t = sub[cm.split_half(len(sub), 0)[0]]
    T = cm.to_dense(_ler_linhas("data/E105.h5ad", rows_t)).astype(np.float32)
    lab_t = to_class(ad.read_h5ad("data/E105.h5ad", backed="r").obs["celltype"].to_numpy(str)[rows_t])
    clf = joblib.load(KNN)["classifier"]; gidx = globin_index(np.asarray(genes))
    res = {"gabarito": stats(T, lab_t, gidx), "arms": {}}
    log(f"gabarito: {res['gabarito']}")
    for f in FACTORS:
        gate = make_gate(genes, pool85, GATE_SETS["all"], f)
        step = lambda s, sp, n, g: rollout_step(model, encoder, normalize, clusterer, s, sp, n, seed, g, 0.0, 32, device,
                                                prop_gamma=None, composition_diag=True, change_gate=gate)
        m1, _, _ = step(pool85, sup85, 10000, PROXY_GAMMAS[0])  # passo 2 sorteia âncoras sem reposição: pool ≥ 10.000
        X, _, _ = step(m1, group_support_of(m1, label(m1), 32), 10000, PROXY_GAMMAS[1]); del m1
        cls = to_class(clf.predict(X))
        res[f"f{f}_pool10k"] = stats(X, cls, gidx) | {"n_sangue_disponivel": int((cls == "blood").sum())}
        log(f"proxy f{f} pool: {res[f'f{f}_pool10k']}")
        base = {"surrounding": 1.0, "ambiguous": 1.0, "cardiac": 1.0}
        for t in PROXY_TARGETS:
            name = f"f{f}_sangue{'nat' if t is None else int(round(100 * t))}"; res["arms"][name] = {"draws": {}}
            for ds in PROXY_DRAWS:
                try:
                    w, rows = solve_blood_weight(cls, base, t, seed=ds)
                except ValueError as e:
                    res["arms"][name]["erro"] = str(e); log(f"{name}: {e}"); break
                P = apply_cut(X[rows], cls[rows])
                met = {"de_score": cm.de_score(P, T, ref)["score"], "de_direction": cm.de_direction(P, T, ref),
                       "mmd_u": cm.mmd_unbiased(P, T, seed=0), "variogram": cm.variogram_score(P, T, seed=0)}
                r = {"peso_sangue": round(w["blood"], 3), "lb": {k: round(v, 2) for k, v in lb_scale(met).items()}} | stats(P, cls[rows], gidx)
                res["arms"][name]["draws"][ds] = r; log(f"{name} s{ds}: {r['lb']}")
            d = res["arms"][name]["draws"]
            if d:
                for k in ("total", "de_score", "de_direction", "mmd_u", "variogram"):
                    res["arms"][name][f"{k}_media"] = round(float(np.mean([v["lb"][k] for v in d.values()])), 2)
                res["arms"][name]["total_dp"] = round(float(np.std([v["lb"]["total"] for v in d.values()], ddof=1)), 2) if len(d) > 1 else None
            (OUT / "proxy_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
        del X


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--phase", choices=["prod", "proxy", "all"], default="all")
    a = p.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    (OUT / "config.json").write_text(json.dumps({"factors": FACTORS, "targets": TARGETS, "surrounding_weight": SURR_W,
                                                 "n_out": N_OUT, "draw_seed": SEED, "cut": CUT, "model_seed": MODEL_SEED,
                                                 "gen_seed": 42, "gamma": 1.5, "gate": "all", "knn": str(KNN),
                                                 "proxy_draws": PROXY_DRAWS, "proxy_targets": PROXY_TARGETS}, indent=1) + "\n")
    if a.phase in ("prod", "all"): phase_prod(log)
    if a.phase in ("proxy", "all"): phase_proxy(log)
    log("fim")


if __name__ == "__main__":
    main()
