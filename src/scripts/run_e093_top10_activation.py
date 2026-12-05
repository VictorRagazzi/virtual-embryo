"""E093: continuação do E092. Top 10% vs 20%, ligar só um subconjunto dos top, γ1,75 nos top e β>0.

Mesmo proxy/gate/corte/seeds do E092. Pesos: top_w (fração dos genes detectados ≥1% no grupo, por |mudança média|)
recebem γ_top, o resto γ_resto; ligar a partir de zero: só os top_l (fração; 0 = não liga). β = ativação global
já existente (β × mudança positiva em zeros da âncora, todos os genes).
Rodar: uv run --no-sync python -m src.scripts.run_e093_top10_activation
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from common import core_metrics as cm

OUT = Path("outputs/population_transformer/E093")
BASE_G = 1.5; GATE_FACTOR = 0.5; MODEL_SEED = 53; CUT = 0.3; MIN_DET = 0.01
GEN_SEEDS = (42, 43, 44)
# nome: (frac_peso, γ_top, γ_resto, frac_ligar, β)   frac_peso None = controle sem gancho
ARMS = {
    "ctl_g15": (None, 1.5, 1.5, 0.0, 0.0),
    "top20_t2_r1": (0.2, 2.0, 1.0, 0.0, 0.0),      # melhor do E092 (repetição)
    "top10_t2_r1": (0.1, 2.0, 1.0, 0.0, 0.0),
    "top10_t175_r1": (0.1, 1.75, 1.0, 0.0, 0.0),
    "top10_t2_r1_lig10": (0.1, 2.0, 1.0, 0.1, 0.0),
    "top20_t2_r1_lig10": (0.2, 2.0, 1.0, 0.1, 0.0),
    "top20_t2_r1_lig5": (0.2, 2.0, 1.0, 0.05, 0.0),
    "top20_t2_r1_b05": (0.2, 2.0, 1.0, 0.0, 0.5),
    "top20_t2_r1_b1": (0.2, 2.0, 1.0, 0.0, 1.0),
}


def make_hook(frac_w, w_top, w_rest, frac_l):
    def hook(anchor, change, g):
        allow = np.zeros(change.shape, bool) if frac_l > 0 else None
        for k in np.unique(g):
            rows = np.flatnonzero(g == k); A = anchor[rows]
            nexp = int(((A > 0).mean(0) >= MIN_DET).sum())
            order = np.argsort(-np.abs(change[rows].mean(0)))
            top = order[:max(1, int(frac_w * nexp))]
            w = np.full(change.shape[1], w_rest, np.float32); w[top] = w_top
            change[rows] *= w
            if allow is not None:
                allow[np.ix_(rows, order[:max(1, int(frac_l * nexp))])] = True
        return change, allow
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
                                                 "model_seed": MODEL_SEED, "cut": CUT, "min_det": MIN_DET, "gen_seeds": GEN_SEEDS}, indent=1) + "\n")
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

    ref = cm.to_dense(_ler_linhas("data/E95.h5ad", _subamostra(N_E95))).astype(np.float32)
    sub = _subamostra(N_E105); T = cm.to_dense(_ler_linhas("data/E105.h5ad", sub[cm.split_half(len(sub), 0)[0]])).astype(np.float32)
    meanR, meanT, detT = ref.mean(0), T.mean(0), (T > 0).mean(0)
    d = np.abs(meanT - meanR); changed = d >= np.quantile(d[detT > 0], 0.95); up = changed & (meanT > meanR); down = changed & (meanT < meanR)
    pos = {g: i for i, g in enumerate(genes)}; glob = np.array([pos[g] for g in GLOBINS if g in pos])

    def diag(P):
        u = np.expm1(P.astype(np.float64)); tot = u.sum(1)
        fp = lambda m: float(np.median((P.mean(0)[m] - meanR[m]) / (meanT[m] - meanR[m])))
        return {"genes_por_celula": float(np.median((P > 0).sum(1))), "caminho_sobem": round(fp(up), 3),
                "caminho_descem": round(fp(down), 3), "det_sobem_pred": round(float((P[:, up] > 0).mean()), 3),
                "globina_ge5_pct": round(100 * float((u[:, glob].sum(1) / tot >= 0.05).mean()), 1),
                "dominante_p90": round(float(np.quantile(u.max(1) / tot, 0.9)), 4)}
    res = {"ref": {"det_sobem_true": round(float((T[:, up] > 0).mean()), 3), "det_sobem_E95": round(float((ref[:, up] > 0).mean()), 3)}, "arms": {}}
    for arm, (fw, gt, gr, fl, beta) in ARMS.items():
        res["arms"][arm] = {"seeds": {}}
        for gs in GEN_SEEDS:
            hook = None if fw is None else make_hook(fw, gt / BASE_G, gr / BASE_G, fl)
            g = BASE_G if fw is not None else gt
            step = lambda src, sup, n: rollout_step(model, encoder, normalize, clusterer, src, sup, n, gs, g, beta, 32, device,
                                                    prop_gamma=None, composition_diag=True, change_gate=gate, group_hook=hook)
            m1, _, _ = step(pool85, sup85, 5000)
            m, _, _ = step(m1, group_support_of(m1, label(m1), 32), 1500); del m1
            P = np.where(m < CUT, 0, m).astype(np.float32); del m
            met = {"de_score": cm.de_score(P, T, ref)["score"], "de_direction": cm.de_direction(P, T, ref),
                   "mmd_u": cm.mmd_unbiased(P, T, seed=0), "variogram": cm.variogram_score(P, T, seed=0)}
            r = {"lb": {k: round(v, 2) for k, v in lb_scale(met).items()}} | diag(P)
            res["arms"][arm]["seeds"][gs] = r
            log(f"{arm} s{gs}: total {r['lb']['total']:.2f}")
        tots = np.array([v["lb"]["total"] for v in res["arms"][arm]["seeds"].values()])
        res["arms"][arm]["total_media"] = round(float(tots.mean()), 2); res["arms"][arm]["total_dp"] = round(float(tots.std(ddof=1)), 2)
        (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
