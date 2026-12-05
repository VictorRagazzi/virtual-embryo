"""E079: separação do γ (centros × proporções) e teto de proporção por grupo (water-filling).

Funções puras, sem efeito no padrão de nenhum script:
- `split_scale_prediction`: γ_center nos centros (latent_mean) e γ_prop nas log-proporções. Com γ_prop=None
  devolve exatamente `scale_prediction(prediction, source_state, gamma_center)` (bit a bit).
- `supported_composition`: zera grupos sem células de origem e renormaliza (o que o `generate_zero_weighted` faz).
- `cap_water_fill`: teto c por grupo; o excesso vai para os grupos não limitados, proporcionalmente, iterando
  até nenhum grupo passar de c. Inviável quando (#grupos com massa) × c < 1: devolve uniforme nesses grupos
  (o menor máximo possível) e marca `feasible=False`.
"""
from __future__ import annotations

import numpy as np

from src.scripts.run_e031_selective_activation import scale_prediction


def split_scale_prediction(prediction: dict, source_state: dict, gamma_center, gamma_prop=None) -> dict:
    scaled = scale_prediction(prediction, source_state, gamma_center)
    if gamma_prop is None:
        return scaled
    out = dict(scaled)
    out["proportion"] = scale_prediction(prediction, source_state, gamma_prop)["proportion"]
    return out


def supported_composition(proportion, source_counts) -> tuple[np.ndarray, float]:
    """(composição renormalizada nos grupos com origem, massa prevista em grupos sem origem)."""
    p = np.asarray(proportion, dtype=np.float64).copy()
    unsupported = np.asarray(source_counts) == 0
    lost = float(p[unsupported].sum() / p.sum())
    p[unsupported] = 0
    return p / p.sum(), lost


def cap_water_fill(proportion, cap: float, tol: float = 1e-12) -> tuple[np.ndarray, dict]:
    p = np.asarray(proportion, dtype=np.float64).copy()
    p /= p.sum()
    positive = p > 0
    info = {"cap": float(cap), "max_before": float(p.max()), "groups_with_mass": int(positive.sum())}
    if positive.sum() * cap < 1 - tol:
        out = np.where(positive, 1.0 / positive.sum(), 0.0)
        return out, info | {"feasible": False, "iterations": 0, "n_capped": int(positive.sum()),
                            "max_after": float(out.max())}
    capped = np.zeros(len(p), dtype=bool)
    it = 0
    for it in range(1, len(p) + 2):
        over = p > cap + tol
        if not over.any():
            break
        capped |= over
        excess = float((p[over] - cap).sum())
        p[over] = cap
        free = positive & ~capped
        p[free] += excess * p[free] / p[free].sum()
    return p, info | {"feasible": True, "iterations": it, "n_capped": int(capped.sum()), "max_after": float(p.max())}


def top_groups(proportion, k: int = 3) -> list:
    p = np.asarray(proportion, dtype=np.float64)
    order = np.argsort(-p, kind="stable")[:k]
    return [[int(g), round(float(p[g]), 5)] for g in order]
