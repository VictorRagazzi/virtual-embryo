"""E090: arredondar a previsão para contagens inteiras (grade de cada célula) na previsão de passo único 64,94.

x -> u = expm1(x) (soma 1e4) -> c = round(u * N / 1e4) -> x' = log1p(1e4 * c / sum(c)).
N por célula real = 1e4 / expm1(menor valor não-zero) (menor valor = 1 molécula).
Variantes: a) N fixo = mediana E9.5; b) N sorteado da distribuição E9.5 (seeds 0,1,2);
c) oráculo: N sorteado da metade B do placar E10.5 (fora do gabarito); controle t0 e corte 0,3 (E089).
Rodar: uv run --no-sync python -m src.scripts.run_e090_count_rounding
"""
import json
from pathlib import Path

import anndata as ad
import numpy as np

from common import core_metrics as cm

PRED = Path("outputs/population_transformer/E072/gen/ae256_s53_mg3/e10_5_small_zero_0_1500.h5ad")
OUT = Path("outputs/population_transformer/E090")


def depth(X):
    X = cm.to_dense(X)
    return np.array([1e4 / np.expm1(float(x[x > 0].min())) for x in X])


def round_counts(P, N):
    u = np.expm1(P.astype(np.float64))
    c = np.rint(u * (N[:, None] / 1e4))
    s = c.sum(1, keepdims=True)
    return np.log1p(1e4 * c / np.maximum(s, 1)).astype(np.float32)


def main():
    from src.scripts.score_e105_local import lb_scale
    from src.scripts.score_local import N_E105, N_E95, _ler_linhas, _subamostra
    OUT.mkdir(parents=True, exist_ok=True)
    ref = _ler_linhas("data/E95.h5ad", _subamostra(N_E95))
    sub = _subamostra(N_E105); hA, hB = cm.split_half(len(sub), 0)
    T = _ler_linhas("data/E105.h5ad", sub[hA]); TB = _ler_linhas("data/E105.h5ad", sub[hB])
    P0 = np.asarray(ad.read_h5ad(PRED).X, dtype=np.float32); n = P0.shape[0]
    N95, N105 = depth(ref), depth(TB)
    res = {"N_E95": {"mediana": float(np.median(N95)), "p10": float(np.percentile(N95, 10)), "p90": float(np.percentile(N95, 90))},
           "N_E105_metadeB": {"mediana": float(np.median(N105)), "p10": float(np.percentile(N105, 10)), "p90": float(np.percentile(N105, 90))},
           "gabarito_genes_por_celula": float(np.median((cm.to_dense(T) > 0).sum(1)))}
    print(res, flush=True)
    variants = {"controle_t0": P0, "corte_0.3": np.where(P0 < 0.3, 0, P0).astype(np.float32),
                "a_N_fixo_E95": round_counts(P0, np.full(n, np.median(N95)))}
    for s in range(3):
        r = np.random.default_rng(s)
        variants[f"b_N_sorteado_E95_s{s}"] = round_counts(P0, r.choice(N95, n))
        variants[f"c_oraculo_N_E105_s{s}"] = round_counts(P0, r.choice(N105, n))
    for k, P in variants.items():
        m = {"de_score": cm.de_score(P, T, ref)["score"], "de_direction": cm.de_direction(P, T, ref),
             "mmd_u": cm.mmd_unbiased(P, T, seed=0), "variogram": cm.variogram_score(P, T, seed=0)}
        vs = [100 * cm.skill(cm.variogram_score(P, T, seed=s), 0.005219, 0.000158, lower_is_better=True) for s in range(1, 11)]
        res[k] = {"lb": {a: round(b, 2) for a, b in lb_scale(m).items()}, "vario_10seeds_mean": round(float(np.mean(vs)), 2),
                  "genes_por_celula": float(np.median((P > 0).sum(1)))}
        print(k, res[k], flush=True)
        (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
