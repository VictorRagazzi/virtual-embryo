"""E092: γ por grupo × gene no proxy de 2 passos (E8.5 → E9.5 prev → E10.5 prev), receita da mid15 (γ1,5, gate all f0,5).

Ideia do responsável: em cada grupo K-means, os top 20% genes recebem γ maior e o resto γ menor.
Implementação: γ base 1,5 no espaço latente (como hoje); a mudança decodificada de cada célula é multiplicada por
w_top/w_resto conforme o grupo da âncora (gancho `group_hook`, depois do gate). w = γ_alvo / 1,5.
"Top 20%": nº = 20% dos genes detectados em ≥1% das âncoras do grupo; ranqueados por
  - "mud": |mudança média decodificada| no grupo (o que o modelo diz que mais muda);
  - "exp": expressão média das âncoras do grupo (marcadores do grupo).
"+lig": além dos pesos, genes top podem ligar a partir de zero na âncora (com β=0 hoje é impossível).
Todas as saídas recebem o corte x<0,3→0 (E089) antes de pontuar. 3 seeds de geração por braço.
Rodar: uv run --no-sync python -m src.scripts.run_e092_group_gene_weights
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import anndata as ad
import numpy as np

from common import core_metrics as cm

OUT = Path("outputs/population_transformer/E092")
E085_REF = Path("outputs/population_transformer/E085/proxy/s53_g15_all_f0.5.h5ad")
BASE_G = 1.5; GATE_FACTOR = 0.5; MODEL_SEED = 53; CUT = 0.3; FRAC = 0.2; MIN_DET = 0.01
GEN_SEEDS = (42, 43, 44)
# nome: (modo, γ_top, γ_resto, ligar)  — None = sem gancho (controle)
ARMS = {
    "ctl_g15": (None, 1.5, 1.5, False),
    "ctl_g2": (None, 2.0, 2.0, False),
    "mud_t15_r075": ("mud", 1.5, 0.75, False), "mud_t15_r1": ("mud", 1.5, 1.0, False),
    "mud_t2_r075": ("mud", 2.0, 0.75, False), "mud_t2_r1": ("mud", 2.0, 1.0, False),
    "exp_t15_r075": ("exp", 1.5, 0.75, False), "exp_t15_r1": ("exp", 1.5, 1.0, False),
    "exp_t2_r075": ("exp", 2.0, 0.75, False), "exp_t2_r1": ("exp", 2.0, 1.0, False),
    "mud_t2_r075_lig": ("mud", 2.0, 0.75, True), "mud_t2_r1_lig": ("mud", 2.0, 1.0, True),
}


def make_group_hook(mode, w_top, w_rest, activate):
    def hook(anchor, change, g):
        allow = np.zeros(change.shape, bool) if activate else None
        ntop = []
        for k in np.unique(g):
            rows = np.flatnonzero(g == k); A = anchor[rows]
            n = max(1, int(FRAC * ((A > 0).mean(0) >= MIN_DET).sum()))
            score = np.abs(change[rows].mean(0)) if mode == "mud" else A.mean(0)
            top = np.argpartition(-score, n)[:n]
            w = np.full(change.shape[1], w_rest, np.float32); w[top] = w_top
            change[rows] *= w
            if activate:
                allow[np.ix_(rows, top)] = True
            ntop.append(n)
        hook.info["ntop_mean"].append(float(np.mean(ntop)))
        return change, allow
    hook.info = {"ntop_mean": []}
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
                                                 "model_seed": MODEL_SEED, "cut": CUT, "frac_top": FRAC, "min_det": MIN_DET,
                                                 "gen_seeds": GEN_SEEDS, "pipeline_seed": 42}, indent=1) + "\n")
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
                "caminho_descem": round(fp(down), 3), "globina_ge5_pct": round(100 * float((u[:, glob].sum(1) / tot >= 0.05).mean()), 1),
                "dominante_p90": round(float(np.quantile(u.max(1) / tot, 0.9)), 4)}

    res = {"arms": {}}
    for arm, (mode, gt, gr, act) in ARMS.items():
        res["arms"][arm] = {"seeds": {}}
        for gs in GEN_SEEDS:
            hook = None if mode is None else make_group_hook(mode, gt / BASE_G, gr / BASE_G, act)
            g = BASE_G if mode is not None else gt
            step = lambda src, sup, n: rollout_step(model, encoder, normalize, clusterer, src, sup, n, gs, g, 0.0, 32, device,
                                                    prop_gamma=None, composition_diag=True, change_gate=gate, group_hook=hook)
            m1, _, _ = step(pool85, sup85, 5000)
            m, _, _ = step(m1, group_support_of(m1, label(m1), 32), 1500); del m1
            if arm == "ctl_g15" and gs == 42:
                res["sanidade_igual_E085"] = bool(np.array_equal(np.asarray(ad.read_h5ad(E085_REF).X), m))
                log(f"sanidade ctl_g15 s42 == E085: {res['sanidade_igual_E085']}")
            P = np.where(m < CUT, 0, m).astype(np.float32); del m
            met = {"de_score": cm.de_score(P, T, ref)["score"], "de_direction": cm.de_direction(P, T, ref),
                   "mmd_u": cm.mmd_unbiased(P, T, seed=0), "variogram": cm.variogram_score(P, T, seed=0)}
            r = {"lb": {k: round(v, 2) for k, v in lb_scale(met).items()}} | diag(P)
            if hook is not None: r["ntop_medio"] = round(float(np.mean(hook.info["ntop_mean"])), 1)
            res["arms"][arm]["seeds"][gs] = r
            log(f"{arm} s{gs}: total {r['lb']['total']:.2f} | {r}")
            (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
        tots = np.array([v["lb"]["total"] for v in res["arms"][arm]["seeds"].values()])
        res["arms"][arm]["total_media"] = round(float(tots.mean()), 2); res["arms"][arm]["total_dp"] = round(float(tots.std(ddof=1)), 2)
        (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
