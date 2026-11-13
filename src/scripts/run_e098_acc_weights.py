"""E098: γ por grupo × gene escolhido por ACERTO calibrado (não por tamanho da mudança, como no E092/E093).

Calibração sem E10.5: passo único E8.5 real → E9.5 previsto (sorteio CAL_SEED, γ 1,5, gate all f0,5, sem gancho) vs E9.5
real. Por grupo K-means k (rótulo da âncora/origem; clusterer fixo): dp_k = média prevista − média da origem do grupo,
dt_k = média das células E9.5 reais atribuídas a k − média da origem. Acertou (C_k) = sinal(dp_k) = sinal(dt_k) e
|dt_k| ≥ p80 de |dt_k| entre genes detectados (≥1% na origem ou no alvo do grupo). Errou (W_k) = sinal oposto com o
mesmo critério de |dt_k|. Grupos com < MIN_CELLS em origem, previsão ou alvo usam os conjuntos globais.
Bancada idêntica ao E093 (proxy 2 passos, seed 53, γ 1,5, gate all f0,5, corte 0,3, sorteios 42/43/44).
Rodar: uv run --no-sync python -m src.scripts.run_e098_acc_weights
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from common import core_metrics as cm
from src.scripts.run_e093_top10_activation import make_hook as make_mud_hook

OUT = Path("outputs/population_transformer/E098")
BASE_G = 1.5; GATE_FACTOR = 0.5; MODEL_SEED = 53; CUT = 0.3; MIN_DET = 0.01; Q_DT = 0.8; MIN_CELLS = 30; K = 32
GEN_SEEDS = (42, 43, 44); CAL_SEED = 7; RAND_SEED = 0
# nome: (tipo, γ_acertou/top, γ_resto, γ_errou)
ARMS = {
    "ctl_g15": ("ctl", 1.5, 1.5, None),
    "mud_top20_t2_r1": ("mud", 2.0, 1.0, None),
    "acc_grp_t2_r1": ("acc_grp", 2.0, 1.0, None),
    "acc_glob_t2_r1": ("acc_glob", 2.0, 1.0, None),
    "acc_grp_t2_r1_w05": ("acc_grp", 2.0, 1.0, 0.5),
    "rand_grp_t2_r1": ("rand_grp", 2.0, 1.0, None),
}


def calibrate(src, src_lab, pred, pred_lab, tgt, tgt_lab, k=K, q=Q_DT, min_det=MIN_DET, min_cells=MIN_CELLS):
    """Devolve (C, W, info): máscaras booleanas (k, genes) de acertou/errou por grupo; fallback global."""
    def sets(s, p, t):
        dp, dt = p.mean(0) - s.mean(0), t.mean(0) - s.mean(0)
        det = ((s > 0).mean(0) >= min_det) | ((t > 0).mean(0) >= min_det)
        big = det & (np.abs(dt) >= np.quantile(np.abs(dt[det]), q))
        same = np.sign(dp) == np.sign(dt)
        return big & same, big & ~same
    Cg, Wg = sets(src, pred, tgt)
    C = np.repeat(Cg[None], k, 0); W = np.repeat(Wg[None], k, 0); own = np.zeros(k, bool)
    for g in range(k):
        a, b, c = src_lab == g, pred_lab == g, tgt_lab == g
        if min(a.sum(), b.sum(), c.sum()) >= min_cells:
            C[g], W[g] = sets(src[a], pred[b], tgt[c]); own[g] = True
    info = {"global_C": int(Cg.sum()), "global_W": int(Wg.sum()),
            "global_acerto_pct": round(100 * float(Cg.sum() / max(1, Cg.sum() + Wg.sum())), 1),
            "grupos_proprios": int(own.sum()), "C_por_grupo_mediana": float(np.median(C.sum(1))),
            "W_por_grupo_mediana": float(np.median(W.sum(1))),
            "acerto_pct_por_grupo_mediana": round(100 * float(np.median(C.sum(1) / np.maximum(1, C.sum(1) + W.sum(1)))), 1)}
    return C, W, info


def weight_matrix(C, W, w_hit, w_rest, w_miss=None):
    M = np.full(C.shape, w_rest, np.float32); M[C] = w_hit
    if w_miss is not None: M[W] = w_miss
    return M


def make_matrix_hook(M):
    def hook(anchor, change, g):
        change *= M[np.asarray(g, dtype=np.int64)]
        return change, None
    return hook


def main():
    import torch
    from src.scripts.e078_fixes import GLOBINS
    from src.scripts.e084_lineage_gate import GATE_SETS, make_gate
    from src.scripts.run_e028_official_only import read_partition, seed_all
    from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
    from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline
    from src.scripts.run_e081_seed_proxy import checkpoint_of
    from src.scripts.score_e105_local import lb_scale
    from src.scripts.score_local import N_E105, N_E95, _ler_linhas, _subamostra

    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config.json").write_text(json.dumps({"arms": ARMS, "base_gamma": BASE_G, "gate": "all", "gate_factor": GATE_FACTOR,
                                                 "model_seed": MODEL_SEED, "cut": CUT, "min_det": MIN_DET, "q_dt": Q_DT,
                                                 "min_cells": MIN_CELLS, "gen_seeds": GEN_SEEDS, "cal_seed": CAL_SEED,
                                                 "rand_seed": RAND_SEED}, indent=1) + "\n")
    seed = 42; seed_all(seed, 4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = checkpoint_of(MODEL_SEED)
    genes, e85, _, lab85, _, normalize, encoder, clusterer, model = build_original_pipeline(
        Path("data/E85.h5ad"), Path("data/E95.h5ad"), ckpt, seed, device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"]); model.eval()
    label = lambda x: clusterer.predict(encoder.transform(normalize(x)))
    pool85 = read_partition(Path("data/E85.h5ad"), (16667, 1, 1), seed + 1000)[0][0][0]
    sup85 = group_support_of(e85[0][0], lab85, K)
    gate = make_gate(genes, pool85, GATE_SETS["all"], GATE_FACTOR)

    ref = cm.to_dense(_ler_linhas("data/E95.h5ad", _subamostra(N_E95))).astype(np.float32)
    sub = _subamostra(N_E105); T = cm.to_dense(_ler_linhas("data/E105.h5ad", sub[cm.split_half(len(sub), 0)[0]])).astype(np.float32)

    # Calibração: E8.5 real -> E9.5 previsto vs E9.5 real (sem E10.5).
    cal, cal_g, _ = rollout_step(model, encoder, normalize, clusterer, pool85, sup85, 5000, CAL_SEED, BASE_G, 0.0, K, device,
                                 prop_gamma=None, composition_diag=True, change_gate=gate)
    C, W, cal_info = calibrate(pool85, label(pool85), cal, np.asarray(cal_g), ref, label(ref))
    # conjunto global: mesma regra com a população inteira como um único grupo
    Cg1, _, _ = calibrate(pool85, np.zeros(len(pool85), int), cal, np.zeros(len(cal), int), ref, np.zeros(len(ref), int), k=1)
    GLOBAL_C = Cg1[0]; del cal
    log(f"calibração: {cal_info}")
    rng = np.random.default_rng(RAND_SEED)
    R = np.zeros_like(C)
    for g in range(K):
        R[g, rng.choice(C.shape[1], int(C[g].sum()), replace=False)] = True
    res = {"calibracao": cal_info, "arms": {}}
    np.savez_compressed(OUT / "sets.npz", C=C, W=W, R=R)
    for arm, (kind, gh, gr, gm) in ARMS.items():
        res["arms"][arm] = {"seeds": {}}
        for gs in GEN_SEEDS:
            if kind == "ctl": hook = None; g = gh
            elif kind == "mud": hook = make_mud_hook(0.2, gh / BASE_G, gr / BASE_G, 0.0); g = BASE_G
            else:
                S = {"acc_grp": C, "acc_glob": np.repeat(GLOBAL_C[None], K, 0), "rand_grp": R}[kind]
                hook = make_matrix_hook(weight_matrix(S, W, gh / BASE_G, gr / BASE_G, None if gm is None else gm / BASE_G)); g = BASE_G
            step = lambda src, sup, n: rollout_step(model, encoder, normalize, clusterer, src, sup, n, gs, g, 0.0, K, device,
                                                    prop_gamma=None, composition_diag=True, change_gate=gate, group_hook=hook)
            m1, _, _ = step(pool85, sup85, 5000)
            m, _, _ = step(m1, group_support_of(m1, label(m1), K), 1500); del m1
            P = np.where(m < CUT, 0, m).astype(np.float32); del m
            met = {"de_score": cm.de_score(P, T, ref)["score"], "de_direction": cm.de_direction(P, T, ref),
                   "mmd_u": cm.mmd_unbiased(P, T, seed=0), "variogram": cm.variogram_score(P, T, seed=0)}
            r = {"lb": {k: round(v, 2) for k, v in lb_scale(met).items()}, "genes_por_celula": float(np.median((P > 0).sum(1)))}
            res["arms"][arm]["seeds"][gs] = r
            log(f"{arm} s{gs}: {r['lb']}")
        for key in ("total", "de_score", "de_direction", "mmd_u", "variogram"):
            vals = np.array([v["lb"].get(key, np.nan) for v in res["arms"][arm]["seeds"].values()], dtype=float)
            res["arms"][arm][f"{key}_media"] = round(float(vals.mean()), 2)
        tots = np.array([v["lb"]["total"] for v in res["arms"][arm]["seeds"].values()])
        res["arms"][arm]["total_dp"] = round(float(tots.std(ddof=1)), 2)
        (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
