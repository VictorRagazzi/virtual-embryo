"""E096: dinâmicas simples (sem Transformer) no proxy E10.5 de passo único, mesmo encoder/decoder do 64,94.

Troca SÓ a dinâmica (posição latente futura de cada âncora E9.5); o resto é o caminho do Transformer
(`decode_zero_weighted_change` via `generate`-style: âncora = vizinho mais próximo no pool E9.5, mudança decodificada,
β no zero da âncora, suporte por grupo, normalize_log1p_cp10k). Encoder/K-means: `build_original_pipeline` (E8.5+E9.5,
seed 42; o checkpoint do Transformer só é carregado porque a função o exige e NÃO é usado aqui).
Vazamento: o ajuste (encoder, mapas B/C/D) usa apenas E8.5 e E9.5; E10.5 só é lido em `score_arms`.
Braços: A copy-last; B deslocamento médio; C deslocamento por grupo (k-means K=32); D transporte ótimo (Sinkhorn numpy).
γ multiplica o deslocamento latente (como `scale_prediction` nos centros).

    uv run --no-sync python -m src.scripts.run_e096_simple_baselines
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from src.scripts.run_e028_official_only import read_partition, seed_all
from src.scripts.run_e029_generate import normalize_log1p_cp10k
from src.scripts.run_e029_grouped_official import decode_zero_weighted_change
from src.scripts.run_e075_rollout_e125 import group_support_of
from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline

ROOT = Path("outputs/population_transformer")
OUT = ROOT / "E096"
CKPT = ROOT / "E069/train/ae_p48_h256_e200_s53/small_checkpoint.pt"


# ---- ajuste das dinâmicas: recebem SÓ latentes de E8.5 e E9.5 ----
def fit_mean_shift(lat85, lat95):
    return (lat95.mean(0) - lat85.mean(0)).astype(np.float32)


def fit_group_shift(lat85, lat95, k=32, seed=42):
    """Retorna (km, shifts[k, d]); grupos sem células em algum estágio usam o deslocamento médio global."""
    km = KMeans(k, random_state=seed, n_init=5).fit(np.concatenate([lat85, lat95]))
    l85, l95 = km.predict(lat85), km.predict(lat95)
    glob = fit_mean_shift(lat85, lat95)
    shifts = np.tile(glob, (k, 1))
    for g in range(k):
        a, b = l85 == g, l95 == g
        if a.any() and b.any():
            shifts[g] = lat95[b].mean(0) - lat85[a].mean(0)
    return km, shifts.astype(np.float32)


def sinkhorn_plan(x, y, eps_rel=0.05, iters=300):
    """Plano de OT entrópico (marginais uniformes), domínio log, custo euclidiano quadrado."""
    from scipy.special import logsumexp
    C = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
    eps = eps_rel * C.mean()
    n, m = C.shape
    la, lb = -np.log(n), -np.log(m)
    f, g = np.zeros(n), np.zeros(m)
    for _ in range(iters):
        f = eps * (la - logsumexp((g[None, :] - C) / eps, axis=1))
        g = eps * (lb - logsumexp((f[:, None] - C) / eps, axis=0))
    return np.exp((f[:, None] + g[None, :] - C) / eps)


def fit_ot_shift(lat85, lat95, n_sub=3000, seed=42, eps_rel=0.05, iters=300):
    """Deslocamento baricêntrico por célula E8.5; retorna (x85_sub, disp[n, d])."""
    rng = np.random.default_rng(seed)
    x = lat85[rng.choice(len(lat85), min(n_sub, len(lat85)), replace=False)].astype(np.float64)
    y = lat95[rng.choice(len(lat95), min(n_sub, len(lat95)), replace=False)].astype(np.float64)
    P = sinkhorn_plan(x, y, eps_rel, iters)
    bary = (P @ y) / np.maximum(P.sum(1, keepdims=True), 1e-300)
    return x.astype(np.float32), (bary - x).astype(np.float32)


def ot_anchor_shift(anchors, x85, disp, k=10):
    idx = NearestNeighbors(n_neighbors=k).fit(x85).kneighbors(anchors, return_distance=False)
    return disp[idx].mean(1).astype(np.float32)


def anchor_shifts(arm, anchors, fit):
    if arm == "B":
        return np.tile(fit["mean"], (len(anchors), 1))
    if arm == "C":
        return fit["group"][1][fit["group"][0].predict(anchors)]
    if arm == "D":
        return ot_anchor_shift(anchors, *fit["ot"])
    raise ValueError(arm)


def decode_arm(shift, gamma, anchors_lat, anchors_expr, groups, pool_lat, pool_expr, pool_groups, support, encoder, beta):
    """Posição prevista = z + γ·deslocamento; decodificação idêntica à do Transformer (âncora = vizinho no pool)."""
    predicted = (anchors_lat + gamma * shift).astype(np.float32)
    out = decode_zero_weighted_change(encoder, predicted, pool_lat, pool_expr, pool_groups, support, float(beta))
    return normalize_log1p_cp10k(out)


# ---- pontuação (única parte que lê E10.5) ----
def score_arms(preds, e105="data/E105.h5ad", e95="data/E95.h5ad"):
    import scipy.stats
    from common import core_metrics as cm
    from src.scripts.score_e105_local import lb_scale
    from src.scripts.score_local import N_E105, N_E95, _ler_linhas, _mwu_em_blocos, _subamostra
    ref = _ler_linhas(e95, _subamostra(N_E95))
    sub = _subamostra(N_E105)
    T = _ler_linhas(e105, sub[cm.split_half(len(sub), 0)[0]])
    original = scipy.stats.mannwhitneyu
    scipy.stats.mannwhitneyu = _mwu_em_blocos(original)
    res = {}
    try:
        for name, P in preds.items():
            m = {"de_score": cm.de_score(P, T, ref)["score"], "de_direction": cm.de_direction(P, T, ref),
                 "mmd_u": cm.mmd_unbiased(P, T, seed=0), "variogram": cm.variogram_score(P, T, seed=0)}
            res[name] = {"raw": {k: float(v) for k, v in m.items()},
                         "lb": {k: round(float(v), 4) for k, v in lb_scale(m).items()}}
            print(name, res[name]["lb"], flush=True)
    finally:
        scipy.stats.mannwhitneyu = original
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--anchor-seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--gammas", type=float, nargs="+", default=[3.0, 1.0])
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--n-anchors", type=int, default=1500)
    p.add_argument("--pool95", type=int, default=5000)
    p.add_argument("--pool85", type=int, default=8000)
    p.add_argument("--k-groups", type=int, default=32)
    p.add_argument("--ot-sub", type=int, default=3000)
    p.add_argument("--ot-eps-rel", type=float, default=0.05)
    p.add_argument("--ot-iters", type=int, default=300)
    p.add_argument("--ot-k", type=int, default=10)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); seed_all(a.seed, a.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    cfg = vars(a) | {"checkpoint_unused_for_dynamics": str(CKPT), "device": str(device),
                     "data": ["data/E85.h5ad", "data/E95.h5ad (ajuste)", "data/E105.h5ad (só score)"]}
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    genes, e85, e95, lab85, lab95, normalize, encoder, clusterer, _ = build_original_pipeline(
        Path("data/E85.h5ad"), Path("data/E95.h5ad"), CKPT, a.seed, device)
    pool95 = read_partition(Path("data/E95.h5ad"), (a.pool95, 1, 1), a.seed + 1000)[0][0][0]
    pool85 = read_partition(Path("data/E85.h5ad"), (a.pool85, 1, 1), a.seed + 1000)[0][0][0]
    lat95 = encoder.transform(normalize(pool95)); lat85 = encoder.transform(normalize(pool85))
    g95 = clusterer.predict(lat95)
    support = group_support_of(e95[0][0], lab95, 32)  # igual à referência do Transformer
    log("pipeline pronto")
    fit = {"mean": fit_mean_shift(lat85, lat95), "group": fit_group_shift(lat85, lat95, a.k_groups, a.seed),
           "ot": fit_ot_shift(lat85, lat95, a.ot_sub, a.seed, a.ot_eps_rel, a.ot_iters)}
    log(f"dinâmicas ajustadas; |shift médio|={np.linalg.norm(fit['mean']):.3f}")

    preds, meta = {}, {}
    for s in a.anchor_seeds:
        idx = np.sort(np.random.default_rng(s).choice(len(pool95), a.n_anchors, replace=False))
        z, x = lat95[idx], pool95[idx]
        preds[f"A_s{s}"] = x.astype(np.float32)
        for arm in "BCD":
            sh = anchor_shifts(arm, z, fit)
            meta[f"{arm}_s{s}"] = {"mean_shift_norm": float(np.linalg.norm(sh, axis=1).mean())}
            for g in a.gammas:
                preds[f"{arm}_g{g:g}_s{s}"] = decode_arm(sh, g, z, x, g95[idx], lat95, pool95, g95, support, encoder, a.beta)
        log(f"âncoras seed {s} geradas")
    for k, P in preds.items():
        assert P.shape == (a.n_anchors, 32285) and P.dtype == np.float32 and np.isfinite(P).all() and (P >= 0).all(), k
    res = score_arms(preds)
    log("pontuado")
    table = {}
    for key in {k.rsplit("_s", 1)[0] for k in res}:
        runs = [res[f"{key}_s{s}"]["lb"] for s in a.anchor_seeds]
        table[key] = {m: {"mean": float(np.mean([r[m] for r in runs])), "std": float(np.std([r[m] for r in runs], ddof=1))}
                      for m in runs[0]}
    (OUT / "metrics.json").write_text(json.dumps({"reference_E072_ae256_s53_mg3_total": 64.9413, "per_run": res,
                                                  "summary_mean_std": table, "meta": meta}, indent=1) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
