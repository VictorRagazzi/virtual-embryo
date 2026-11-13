"""E087: ensaio de dissecção. Gabaritos E10.5 com tecido ao redor reduzido × previsões filtradas às mesmas frações.

Gabaritos: as 1.249 células do placar T1:val (subamostra do servidor + split_half), com a classe "surrounding"
(rótulo oficial + mapa do E086) reduzida a original / 15% / 5% / 0% por remoção aleatória (seed 0), mantendo a
ordem das linhas restantes. Coração, sangue e ambíguos intactos.
Previsões: proxy de 2 passos (E8.5 real → E9.5 → E10.5) do E084, modelo seed 53, gate all f0,5, γ {1; 1,5; 2},
5.000 células no passo 2. Filtro: kNN do E086 (cache) rotula as 5.000; sorteio de 1.500 por cota
(original = 1.500 uniformes, sem filtro; 15/5/0% = cota exata de "surrounding", resto uniforme), seed 42.
Sanidade: γ 1,5 com 1.500 células = bit a bit `E085/proxy/s53_g15_all_f0.5.h5ad`, e essa previsão no gabarito
original = nota do E085 (58,48).

    uv run --no-sync python -m src.scripts.run_e087_dissection_assay --phase all
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import anndata as ad
import joblib
import numpy as np

OUT = Path("outputs/population_transformer/E087")
E086 = Path("outputs/population_transformer/E086/phase1.joblib")
E085_REF = Path("outputs/population_transformer/E085/proxy/s53_g15_all_f0.5.h5ad")
GAMMAS = {"g1": 1.0, "g15": 1.5, "g2": 2.0}
LEVELS = {"orig": None, "s15": 0.15, "s05": 0.05, "s00": 0.0}
N_GEN, N_OUT, MODEL_SEED, GATE_FACTOR = 5000, 1500, 53, 0.5


def generate(log) -> None:
    import torch
    from src.scripts.e084_lineage_gate import GATE_SETS, make_gate
    from src.scripts.run_e028_official_only import read_partition, seed_all
    from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
    from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline
    from src.scripts.run_e081_seed_proxy import checkpoint_of

    seed = 42; seed_all(seed, 4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = checkpoint_of(MODEL_SEED)
    genes, e85, _, lab85, _, normalize, encoder, clusterer, model = build_original_pipeline(
        Path("data/E85.h5ad"), Path("data/E95.h5ad"), ckpt, seed, device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"]); model.eval()
    label = lambda x: clusterer.predict(encoder.transform(normalize(x)))
    pool85 = read_partition(Path("data/E85.h5ad"), (16667, 1, 1), seed + 1000)[0][0][0]
    sup85 = group_support_of(e85[0][0], lab85, 32)
    gate = make_gate(genes, pool85, GATE_SETS["all"], GATE_FACTOR)
    step = lambda src, sup, n, g: rollout_step(model, encoder, normalize, clusterer, src, sup, n, seed, g, 0.0, 32,
                                               device, prop_gamma=None, composition_diag=True, change_gate=gate)
    (OUT / "gen").mkdir(parents=True, exist_ok=True)
    rep = {"checkpoint": str(ckpt), "device": str(device)}
    for name, g in GAMMAS.items():
        m1, _, _ = step(pool85, sup85, 5000, g)
        sup1 = group_support_of(m1, label(m1), 32)
        if name == "g15":
            m15, _, _ = step(m1, sup1, 1500, g)
            rep["sanity_identical_to_e085"] = bool(np.array_equal(np.asarray(ad.read_h5ad(E085_REF).X), m15))
            log(f"sanidade 1500 vs E085: {rep['sanity_identical_to_e085']}")
            del m15
        m, grp, _ = step(m1, sup1, N_GEN, g)
        a = ad.AnnData(m, obs={"group_id": grp.astype(str)}); a.var_names = genes
        a.write_h5ad(OUT / f"gen/s{MODEL_SEED}_{name}_all_f0.5_{N_GEN}.h5ad", compression="gzip")
        log(f"gerado {name}: {m.shape}")
    (OUT / "gen/report.json").write_text(json.dumps(rep, indent=1) + "\n")


def quota_draw(classes: np.ndarray, frac, n: int, seed: int = 42) -> np.ndarray:
    """1.500 linhas sem reposição; frac None = uniforme; senão cota exata de 'surrounding' e resto uniforme."""
    rng = np.random.default_rng(seed)
    if frac is None:
        return np.sort(rng.choice(len(classes), n, replace=False))
    s = np.flatnonzero(classes == "surrounding"); o = np.flatnonzero(classes != "surrounding")
    ns = int(round(frac * n))
    if ns > len(s) or n - ns > len(o):
        raise ValueError("células insuficientes para a cota")
    return np.sort(np.concatenate([rng.choice(s, ns, replace=False), rng.choice(o, n - ns, replace=False)]))


def comp(classes) -> dict:
    return {k: round(100 * float((classes == k).mean()), 2) for k in ("cardiac", "blood", "surrounding", "ambiguous")}


def filter_preds(log) -> None:
    from src.m0_contract import validate_task1_output
    from src.scripts.e078_fixes import globin_index, globin_share
    from src.scripts.e086_celltype_knn import to_class
    _, genes, clf, _ = joblib.load(E086)
    gidx = globin_index(genes); rep = {}
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    for name in GAMMAS:
        src = ad.read_h5ad(OUT / f"gen/s{MODEL_SEED}_{name}_all_f0.5_{N_GEN}.h5ad"); X = np.asarray(src.X)
        assert X.dtype == np.float32 and np.array_equal(src.var_names.to_numpy(str), genes)
        cls = to_class(clf.predict(X)); rep[f"{name}_gen5000"] = comp(cls)
        for lv, frac in LEVELS.items():
            rows = quota_draw(cls, frac, N_OUT)
            a = ad.AnnData(X[rows].copy(), obs=src.obs.iloc[rows].copy()); a.var_names = src.var_names
            validate_task1_output(a, genes, min_cells=N_OUT, max_cells=N_OUT)
            path = OUT / f"preds/{name}_{lv}.h5ad"; a.write_h5ad(path, compression="gzip")
            gs = globin_share(X[rows], gidx)
            rep[f"{name}_{lv}"] = comp(cls[rows]) | {"globin_ge5": round(100 * float((gs >= .05).mean()), 2)}
            log(f"{name}_{lv} {rep[f'{name}_{lv}']}")
    (OUT / "preds/composition.json").write_text(json.dumps(rep, indent=1) + "\n")


def build_targets(log):
    from common import core_metrics as cm
    from src.scripts.e086_celltype_knn import to_class
    from src.scripts.score_local import N_E105, N_E95, _ler_linhas, _subamostra
    ref = _ler_linhas("data/E95.h5ad", _subamostra(N_E95))
    sub = _subamostra(N_E105); rows = sub[cm.split_half(len(sub), 0)[0]]
    truth = _ler_linhas("data/E105.h5ad", rows)
    lab = ad.read_h5ad("data/E105.h5ad", backed="r").obs["celltype"].to_numpy(str)[rows]
    cls = to_class(lab); s = np.flatnonzero(cls == "surrounding"); o = int((cls != "surrounding").sum())
    rng = np.random.default_rng(0); perm = rng.permutation(s)  # remoção aninhada: 15% ⊃ 5% ⊃ 0%
    targets, info = {}, {}
    for lv, frac in LEVELS.items():
        k = len(s) if frac is None else int(round(frac * o / (1 - frac)))
        keep = np.ones(len(cls), bool); keep[perm[k:]] = False
        targets[lv] = truth[keep]; info[lv] = {"cells": int(keep.sum())} | comp(cls[keep])
        log(f"gabarito {lv}: {info[lv]}")
    return ref, targets, info


def score_all(log) -> None:
    from src.scripts.score_e105_local import lb_scale  # aplica Mann-Whitney em blocos e cache de DE
    from common import core_metrics as cm
    ref, targets, tinfo = build_targets(log)
    preds = {p.stem: np.asarray(ad.read_h5ad(p).X) for p in sorted((OUT / "preds").glob("*.h5ad"))}
    preds["sanity_e085"] = np.asarray(ad.read_h5ad(E085_REF).X)
    res = {"targets": tinfo, "scores": {}}
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    for tname, T in targets.items():
        for pname, P in preds.items():
            if pname == "sanity_e085" and tname != "orig":
                continue
            t = time.time(); de = cm.de_score(P, T, ref)
            m = {"de_score": round(de["score"], 4), "de_direction": round(cm.de_direction(P, T, ref), 4),
                 "mmd_u": round(cm.mmd_unbiased(P, T, seed=0), 5), "variogram": round(cm.variogram_score(P, T, seed=0), 6)}
            key = f"{pname}__{tname}"; res["scores"][key] = {"raw": m, "lb": lb_scale(m)}
            log(f"{key} total={res['scores'][key]['lb']['total']:.2f} ({time.time() - t:.0f}s)")
            (OUT / "scores/results.json").write_text(json.dumps(res, indent=1) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["gen", "filter", "score", "all"], default="all")
    args = p.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    (OUT / "config.json").write_text(json.dumps({"gammas": GAMMAS, "levels": LEVELS, "n_gen": N_GEN, "n_out": N_OUT,
                                                 "model_seed": MODEL_SEED, "gate": "all", "gate_factor": GATE_FACTOR,
                                                 "draw_seed": 42, "target_seed": 0}, indent=1) + "\n")
    if args.phase in ("gen", "all"): generate(log)
    if args.phase in ("filter", "all"): filter_preds(log)
    if args.phase in ("score", "all"): score_all(log)


if __name__ == "__main__":
    main()
