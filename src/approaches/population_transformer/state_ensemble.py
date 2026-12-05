"""E043: average predicted group states over several checkpoints before generation."""

from __future__ import annotations

import numpy as np

KEYS = ("proportion", "latent_mean", "latent_dispersion")


def ensemble_states(states: list[dict]) -> dict:
    """Arithmetic mean of centers and dispersions; proportions averaged then renormalised.

    A single state is returned unchanged (identity, same float32 values).
    """
    if not states:
        raise ValueError("at least one state is required")
    if len(states) == 1:
        return {key: np.asarray(states[0][key], np.float32).copy() for key in KEYS}
    out = {key: np.mean([np.asarray(s[key], np.float64) for s in states], axis=0) for key in KEYS}
    out["proportion"] = out["proportion"] / out["proportion"].sum()
    return {key: value.astype(np.float32) for key, value in out.items()}
