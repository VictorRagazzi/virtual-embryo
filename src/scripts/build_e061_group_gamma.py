"""E061: per-group gamma profile from a diagnose_e054 diagnostics.json (E054 shrinkage lambda=1, E057 inversion)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SOURCE = ("E057: gamma_k = gamma_lb * r'_k, r' = 1/r_E054 renormalized (valid groups, weights = target_counts); "
          "E054: r = gamma_k/gamma_g, gamma_k = (n_k gamma_k* + lambda gamma_g)/(n_k + lambda), lambda=1, n_k = target_counts/10, "
          "gamma_k* and gamma_g = medians over checkpoints")


def normalize_ratio(ratio: np.ndarray, valid: np.ndarray, weights: np.ndarray) -> np.ndarray:
    out = np.ones_like(ratio, dtype=np.float64)
    out[valid] = ratio[valid] / (weights[valid] * ratio[valid]).sum() * weights[valid].sum()
    return out


def build_profile(diagnostics: dict, gamma_lb: float) -> dict:
    counts = np.asarray(diagnostics["summary"]["target_counts"], dtype=np.float64)
    valid = np.zeros(len(counts), dtype=bool)
    valid[diagnostics["summary"]["valid_group_ids"]] = True
    ckpts = list(diagnostics["checkpoints"].values())
    star = np.median(np.array([c["gamma_group"] for c in ckpts], dtype=np.float64), axis=0)
    gamma_global = float(np.median([c["gamma_global"] for c in ckpts]))
    n_k = counts / 10.0
    shrunk = (n_k * star + 1.0 * gamma_global) / (n_k + 1.0)
    r_e054 = normalize_ratio(shrunk / gamma_global, valid, counts)
    r_inv = normalize_ratio(1.0 / r_e054, valid, counts)
    return {"group_gamma": (gamma_lb * r_inv).tolist(), "r_k": r_inv.tolist(), "r_k_e054": r_e054.tolist(),
            "gamma_lb": float(gamma_lb), "valid_groups": np.flatnonzero(valid).tolist(),
            "gamma_global_median": gamma_global, "source": SOURCE}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gamma-lb", type=float, default=2.0)
    args = parser.parse_args()
    profile = build_profile(json.loads(args.diagnostics.read_text()), args.gamma_lb)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n")
    print(f"gamma_k min={min(profile['group_gamma']):.4f} max={max(profile['group_gamma']):.4f} (G={len(profile['group_gamma'])})")


if __name__ == "__main__":
    main()
