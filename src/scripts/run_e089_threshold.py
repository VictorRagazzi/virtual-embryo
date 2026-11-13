"""E089: filtro de valores pequenos (x < t -> 0) na previsão E10.5 de passo único (64,94; E072 ae256_s53_mg3).

Variantes: sem renormalizar e renormalizado (expm1 soma 1e4 por célula). Gabarito = placar T1:val (1.249 células).
Rodar: uv run --no-sync python -m src.scripts.run_e089_threshold
"""
import json
from pathlib import Path

import anndata as ad
import numpy as np

from common import core_metrics as cm

PRED = Path("outputs/population_transformer/E072/gen/ae256_s53_mg3/e10_5_small_zero_0_1500.h5ad")
OUT = Path("outputs/population_transformer/E089")
TS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.64, 0.8]


def renorm(X):
    u = np.expm1(X.astype(np.float64)); s = u.sum(1, keepdims=True)
    return np.log1p(u / np.maximum(s, 1e-12) * 1e4).astype(np.float32)


def main():
    from src.scripts.score_e105_local import lb_scale
    from src.scripts.score_local import N_E105, N_E95, _ler_linhas, _subamostra
    OUT.mkdir(parents=True, exist_ok=True)
    ref = _ler_linhas("data/E95.h5ad", _subamostra(N_E95))
    sub = _subamostra(N_E105); T = _ler_linhas("data/E105.h5ad", sub[cm.split_half(len(sub), 0)[0]])
    P0 = np.asarray(ad.read_h5ad(PRED).X, dtype=np.float32)
    res = {}
    for t in TS:
        for rn in (False, True):
            if t == 0 and rn:
                continue
            P = np.where(P0 < t, 0, P0).astype(np.float32)
            if rn:
                P = renorm(P)
            m = {"de_score": cm.de_score(P, T, ref)["score"], "de_direction": cm.de_direction(P, T, ref),
                 "mmd_u": cm.mmd_unbiased(P, T, seed=0), "variogram": cm.variogram_score(P, T, seed=0)}
            vs = [100 * cm.skill(cm.variogram_score(P, T, seed=s), 0.005219, 0.000158, lower_is_better=True) for s in range(1, 11)]
            k = f"t{t}{'_renorm' if rn else ''}"
            res[k] = {"lb": {a: round(b, 2) for a, b in lb_scale(m).items()}, "vario_10seeds_mean": round(float(np.mean(vs)), 2),
                      "genes_por_celula": float(np.median((P > 0).sum(1)))}
            print(k, res[k], flush=True)
            (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
