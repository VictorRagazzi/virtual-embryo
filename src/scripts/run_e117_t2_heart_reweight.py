"""E117 — Task 2 coração v2: células reais reponderadas na direção prevista (entropy balancing).

Dois subcomandos independentes (`val` e `prod`):
    uv run --no-sync python -m src.scripts.run_e117_t2_heart_reweight val
    uv run --no-sync python -m src.scripts.run_e117_t2_heart_reweight prod --alpha 2
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.optimize
import scipy.sparse as sp
import veckit

from src.scripts.run_e028_official_only import seed_all
from src.scripts.run_e113_t2_heart_v0 import (
    _load_t2_stage,
    _save_t2_h5ad,
    compute_rms,
    inherit_positions,
    score_replicate_skills,
    summarize_arm_replicates,
)
from src.scripts.run_e114_t2_heart_temporal import (
    OFFICIAL_VAL_EXTRAP_CEILING,
    OFFICIAL_VAL_EXTRAP_FLOOR,
)
from src.scripts.run_e115_t2_embryo_interp import select_panel_genes
from src.scripts.run_e116_t2_production import (
    HEART_MAX_CELLS,
    HEART_MIN_CELLS,
    _file_sha256,
    load_panel_genes,
    run_veckit_diagnostic,
)

REPLICATE_SEEDS = (42, 43, 44)
DEFAULT_E114_SFIT = 1.0469672194044297
DEFAULT_E116_SDAY = 1.3181812609886303
DEFAULT_E114_B1_REF = {
    "total_mean": 49.786773227120875,
    "blocks": {
        "expression_change": {"mean": 48.552904149712724},
        "state_distribution": {"mean": 47.73308684881025},
        "shape_scale": {"mean": 51.76225296642287},
        "local_organization": {"mean": 51.09884894353764},
    },
}
DEFAULT_E114_M1_REF = {
    "total_mean": 51.99989711719714,
    "blocks": {
        "expression_change": {"mean": 52.635714634031814},
        "state_distribution": {"mean": 50.67637130939729},
        "shape_scale": {"mean": 50.539625898745676},
        "local_organization": {"mean": 54.147876626613765},
    },
}

VAL_ARMS: tuple[dict[str, object], ...] = (
    {"name": "copy_strat", "mode": "strat", "alpha": 0.0},
    {"name": "bal_iid_a1", "mode": "iid", "alpha": 1.0},
    {"name": "bal_iid_a2", "mode": "iid", "alpha": 2.0},
    {"name": "bal_strat_a1", "mode": "strat", "alpha": 1.0},
    {"name": "bal_strat_a2", "mode": "strat", "alpha": 2.0},
    {"name": "bal_strat_a4", "mode": "strat", "alpha": 4.0},
    {"name": "sbal_a0.5", "mode": "sbal", "alpha": 0.5},
    {"name": "sbal_a1", "mode": "sbal", "alpha": 1.0},
    {"name": "sbal_a2", "mode": "sbal", "alpha": 2.0},
    {"name": "sbal_a4", "mode": "sbal", "alpha": 4.0},
)
VAL_QUICK_ARMS: tuple[dict[str, object], ...] = (
    {"name": "copy_strat", "mode": "strat", "alpha": 0.0},
    {"name": "bal_iid_a2", "mode": "iid", "alpha": 2.0},
    {"name": "sbal_a1", "mode": "sbal", "alpha": 1.0},
)
# Modo cujo menor α elegível é escolhido pelos critérios (sbal: balanceamento sob a restrição por voxel).
SELECTION_MODE = "sbal"


def _format_alpha_tag(alpha: float) -> str:
    val = float(alpha)
    if val.is_integer():
        return str(int(val))
    return f"{val:g}"


def entropy_balance_weights(
    X: np.ndarray,
    mu_target: np.ndarray,
    lam: float = 1e-3,
    maxiter: int = 500,
) -> tuple[np.ndarray, dict[str, object]]:
    """Resolve entropy balancing via L-BFGS-B em float64 com log-sum-exp estável."""
    x64 = np.asarray(X, dtype=np.float64)
    mu64 = np.asarray(mu_target, dtype=np.float64)
    if x64.ndim != 2 or x64.shape[0] == 0 or x64.shape[1] == 0:
        raise ValueError(f"X deve ser matriz 2D não vazia; recebido {x64.shape}")
    if mu64.shape != (x64.shape[1],):
        raise ValueError(f"mu_target deve ter shape ({x64.shape[1]},); recebido {mu64.shape}")
    if not np.isfinite(x64).all() or not np.isfinite(mu64).all():
        raise ValueError("X e mu_target devem ser finitos")
    if lam < 0.0:
        raise ValueError(f"lam deve ser >= 0; recebido {lam}")
    if maxiter < 1:
        raise ValueError(f"maxiter deve ser >= 1; recebido {maxiter}")

    n_pool, n_genes = x64.shape
    lam_f = float(lam)

    def _softmax(theta: np.ndarray) -> tuple[np.ndarray, float]:
        logits = x64 @ theta
        max_l = float(np.max(logits))
        exp_l = np.exp(logits - max_l)
        sum_exp = float(np.sum(exp_l))
        lse = max_l + float(np.log(sum_exp))
        return exp_l / sum_exp, lse

    def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w_cur, lse = _softmax(theta)
        val = lse - float(np.dot(theta, mu64)) + 0.5 * lam_f * float(np.dot(theta, theta))
        grad = x64.T @ w_cur - mu64 + lam_f * theta
        return float(val), grad

    theta0 = np.zeros(n_genes, dtype=np.float64)
    res = scipy.optimize.minimize(
        _obj_and_grad,
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "ftol": 1e-12, "gtol": 1e-7},
    )
    w, _ = _softmax(res.x)
    w = w / float(np.sum(w))
    ess = float(1.0 / np.sum(w * w))
    mu_achieved = x64.T @ w
    diff = mu_achieved - mu64
    info: dict[str, object] = {
        "converged": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "fun": float(res.fun),
        "grad_norm": float(np.linalg.norm(res.jac)),
        "theta_norm": float(np.linalg.norm(res.x)),
        "ess": ess,
        "ess_ratio": float(ess / n_pool),
        "max_w_times_n": float(np.max(w) * n_pool),
        "mu_err_l2": float(np.linalg.norm(diff)),
        "mu_err_max": float(np.max(np.abs(diff))),
        "lam": lam_f,
        "maxiter": int(maxiter),
    }
    return w, info


def voxel_balance_weights(
    X: np.ndarray,
    mu_target: np.ndarray,
    vox_id: np.ndarray,
    lam: float = 1e-3,
    maxiter: int = 1000,
) -> tuple[np.ndarray, dict[str, object]]:
    """Entropy balancing sob a restrição do sorteio estratificado (modo `sbal`).

    Pesos w_i = π_v · exp(x_i·θ) / Σ_{j∈v} exp(x_j·θ), com π_v = fração do pool no voxel v. O θ minimiza
    Σ_v π_v · logsumexp_{i∈v}(x_i·θ) − θ·μ* + (λ/2)‖θ‖² (convexo), de modo que a média esperada do sorteio
    estratificado (cota ∝ π_v, p ∝ w dentro do voxel) seja μ*. A massa por voxel fica fixa: a forma
    da nuvem é preservada e o deslocamento vem só da escolha de células dentro de cada região.
    """
    x64 = np.asarray(X, dtype=np.float64)
    mu64 = np.asarray(mu_target, dtype=np.float64)
    _, inv = np.unique(np.asarray(vox_id), return_inverse=True)
    if x64.ndim != 2 or mu64.shape != (x64.shape[1],) or inv.shape != (x64.shape[0],):
        raise ValueError("shapes incompatíveis entre X, mu_target e vox_id")
    if not np.isfinite(x64).all() or not np.isfinite(mu64).all():
        raise ValueError("X e mu_target devem ser finitos")
    n_vox = int(inv.max()) + 1
    pi = np.bincount(inv, minlength=n_vox).astype(np.float64) / float(len(inv))
    lam_f = float(lam)

    def _weights(theta: np.ndarray) -> tuple[np.ndarray, float]:
        z = x64 @ theta
        zmax = np.full(n_vox, -np.inf)
        np.maximum.at(zmax, inv, z)
        e = np.exp(z - zmax[inv])
        zsum = np.bincount(inv, weights=e, minlength=n_vox)
        lse = float(pi @ (zmax + np.log(zsum)))
        return e / zsum[inv] * pi[inv], lse

    def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w_cur, lse = _weights(theta)
        val = lse - float(theta @ mu64) + 0.5 * lam_f * float(theta @ theta)
        return float(val), x64.T @ w_cur - mu64 + lam_f * theta

    res = scipy.optimize.minimize(
        _obj_and_grad, np.zeros(x64.shape[1]), method="L-BFGS-B", jac=True,
        options={"maxiter": int(maxiter), "ftol": 1e-12, "gtol": 1e-7},
    )
    w, _ = _weights(res.x)
    w = w / float(w.sum())
    ess = float(1.0 / np.sum(w * w))
    diff = x64.T @ w - mu64
    info: dict[str, object] = {
        "converged": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "nit": int(res.nit),
        "theta_norm": float(np.linalg.norm(res.x)),
        "ess": ess,
        "ess_ratio": float(ess / len(w)),
        "max_w_times_n": float(np.max(w) * len(w)),
        "mu_err_l2": float(np.linalg.norm(diff)),
        "mu_err_max": float(np.max(np.abs(diff))),
        "n_voxels": n_vox,
        "lam": lam_f,
        "maxiter": int(maxiter),
    }
    return w, info


def _assign_voxel_ids(xyz: np.ndarray, grid: int) -> np.ndarray:
    """Voxeliza xyz centrado em grade G×G×G sobre a caixa envolvente."""
    coords = np.asarray(xyz, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) == 0:
        raise ValueError(f"xyz deve ter shape (n, 3) com n > 0; recebido {coords.shape}")
    if not np.isfinite(coords).all():
        raise ValueError("xyz contém valores não finitos")
    if grid < 1:
        raise ValueError(f"grid deve ser >= 1; recebido {grid}")

    centered = coords - coords.mean(axis=0)
    bins = np.zeros((len(coords), 3), dtype=np.int64)
    for d in range(3):
        col = centered[:, d]
        lo = float(col.min())
        hi = float(col.max())
        if hi > lo:
            scaled = (col - lo) / (hi - lo) * float(grid)
            bins[:, d] = np.clip(np.floor(scaled).astype(np.int64), 0, grid - 1)
    return (bins[:, 0] * grid + bins[:, 1]) * grid + bins[:, 2]


def _sample_without_replacement_safe(
    rng: np.random.Generator,
    candidates: np.ndarray,
    weights: np.ndarray,
    size: int,
) -> np.ndarray:
    """Sorteia `size` itens de `candidates` sem reposição com p ∝ weights, tolerando zeros numéricos."""
    if size <= 0:
        return np.empty(0, dtype=np.int64)
    if size == len(candidates):
        return candidates.copy()
    pos_mask = weights > 0.0
    n_pos = int(np.count_nonzero(pos_mask))
    if n_pos == 0:
        return rng.choice(candidates, size=size, replace=False)
    if n_pos < size:
        pos_cells = candidates[pos_mask]
        zero_cells = candidates[~pos_mask]
        rem_pick = rng.choice(zero_cells, size=size - n_pos, replace=False)
        return np.concatenate([pos_cells, rem_pick])
    p = weights / float(np.sum(weights))
    return rng.choice(candidates, size=size, replace=False, p=p)


def stratified_weighted_sample(
    w: np.ndarray,
    xyz: np.ndarray,
    n: int,
    seed: int,
    grid: int = 8,
) -> np.ndarray:
    """Sorteio sem reposição estratificado por voxel G×G×G com cota proporcional e p ∝ w."""
    w64 = np.asarray(w, dtype=np.float64)
    coords = np.asarray(xyz, dtype=np.float64)
    if w64.ndim != 1 or len(w64) == 0:
        raise ValueError(f"w deve ser vetor 1D não vazio; recebido {w64.shape}")
    if coords.shape != (len(w64), 3):
        raise ValueError(f"xyz deve ter shape ({len(w64)}, 3); recebido {coords.shape}")
    if not np.isfinite(w64).all() or np.any(w64 < 0.0) or float(np.sum(w64)) <= 0.0:
        raise ValueError("w deve ser finito, não negativo e ter soma positiva")
    n_pool = len(w64)
    if n <= 0 or n > n_pool:
        raise ValueError(f"n deve estar em [1, {n_pool}]; recebido {n}")

    w64 = w64 / float(np.sum(w64))
    vox_id = _assign_voxel_ids(coords, grid)
    order = np.argsort(vox_id, kind="stable")
    sorted_vox = vox_id[order]
    _, starts, counts = np.unique(sorted_vox, return_index=True, return_counts=True)

    exact_quota = float(n) * (counts.astype(np.float64) / float(n_pool))
    quotas = np.floor(exact_quota).astype(np.int64)
    rem = int(n - quotas.sum())

    rng = np.random.default_rng(seed)
    if rem > 0:
        frac = exact_quota - quotas
        eligible = (frac > 0.0) & (quotas < counts)
        elig_idx = np.flatnonzero(eligible)
        if len(elig_idx) >= rem:
            p_rem = frac[elig_idx]
            p_rem = p_rem / float(np.sum(p_rem))
            extra = rng.choice(elig_idx, size=rem, replace=False, p=p_rem)
            quotas[extra] += 1
        else:
            if len(elig_idx) > 0:
                quotas[elig_idx] += 1
                rem -= len(elig_idx)
            still_avail = np.flatnonzero(quotas < counts)
            extra = rng.choice(still_avail, size=rem, replace=False)
            quotas[extra] += 1

    chosen_parts: list[np.ndarray] = []
    for start, count, q in zip(starts, counts, quotas):
        if q <= 0:
            continue
        vox_cells = order[start : start + count]
        pick = _sample_without_replacement_safe(rng, vox_cells, w64[vox_cells], int(q))
        chosen_parts.append(pick)
    return np.sort(np.concatenate(chosen_parts).astype(np.int64))


def weighted_iid_sample(w: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Sorteio i.i.d. sem reposição com p ∝ w."""
    w64 = np.asarray(w, dtype=np.float64)
    if w64.ndim != 1 or len(w64) == 0:
        raise ValueError(f"w deve ser vetor 1D não vazio; recebido {w64.shape}")
    if not np.isfinite(w64).all() or np.any(w64 < 0.0) or float(np.sum(w64)) <= 0.0:
        raise ValueError("w deve ser finito, não negativo e ter soma positiva")
    n_pool = len(w64)
    if n <= 0 or n > n_pool:
        raise ValueError(f"n deve estar em [1, {n_pool}]; recebido {n}")
    w64 = w64 / float(np.sum(w64))
    rng = np.random.default_rng(seed)
    idx = _sample_without_replacement_safe(rng, np.arange(n_pool, dtype=np.int64), w64, int(n))
    return np.sort(idx.astype(np.int64))


def realized_shift_stats(
    X: np.ndarray,
    idx: np.ndarray,
    delta: np.ndarray,
) -> dict[str, float]:
    """Estatísticas do deslocamento realizado sh = mean(X[idx]) - mean(X) contra delta."""
    idx_arr = np.asarray(idx, dtype=np.int64)
    if idx_arr.ndim != 1 or len(idx_arr) == 0:
        raise ValueError("idx deve ser vetor 1D não vazio")
    x_sel = X[idx_arr]
    sh = x_sel.mean(axis=0, dtype=np.float64) - X.mean(axis=0, dtype=np.float64)
    delta64 = np.asarray(delta, dtype=np.float64)
    if sh.shape != delta64.shape:
        raise ValueError(f"Shape incompatível entre X ({X.shape[1]}) e delta ({delta64.shape})")

    sh_norm = float(np.linalg.norm(sh))
    delta_norm = float(np.linalg.norm(delta64))
    cos = float(np.dot(sh, delta64) / (sh_norm * delta_norm)) if sh_norm > 0.0 and delta_norm > 0.0 else 0.0
    norm_ratio = float(sh_norm / delta_norm) if delta_norm > 0.0 else 0.0
    sh_std = float(np.std(sh))
    delta_std = float(np.std(delta64))
    std_ratio = float(sh_std / delta_std) if delta_std > 0.0 else 0.0
    median_genes_per_cell = float(np.median((x_sel > 0).sum(axis=1)))
    return {
        "cos": cos,
        "norm_ratio": norm_ratio,
        "sh_norm": sh_norm,
        "delta_norm": delta_norm,
        "std_ratio": std_ratio,
        "median_genes_per_cell": median_genes_per_cell,
    }


def _load_pseudobulk(path: Path, expected_genes: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Lê apenas X e var_names de um .h5ad e devolve (pseudobulk float64, genes)."""
    adata = ad.read_h5ad(path)
    try:
        genes = adata.var_names.to_numpy(dtype=str)
        if sp.issparse(adata.X):
            pb = np.asarray(adata.X.mean(axis=0), dtype=np.float64).ravel()
        else:
            pb = np.asarray(adata.X, dtype=np.float32).mean(axis=0, dtype=np.float64)
        if expected_genes is not None:
            exp = np.asarray(expected_genes, dtype=str)
            if not np.array_equal(genes, exp):
                col_map = {str(g): i for i, g in enumerate(genes)}
                missing = [g for g in exp if g not in col_map]
                if missing:
                    raise ValueError(f"{path}: genes ausentes no arquivo ({len(missing)}): {missing[:5]}")
                pb = pb[[col_map[g] for g in exp]]
                genes = exp
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()
        del adata
    return pb, genes


def _load_e114_refs(e114_dir: Path) -> tuple[float, dict[str, object], dict[str, object]]:
    """Carrega s_fit e placares de referência B1_copy_sfit / M_g1_sfit do E114 (ou fallback)."""
    res_path = e114_dir / "results.json"
    if not res_path.exists():
        return DEFAULT_E114_SFIT, DEFAULT_E114_B1_REF, DEFAULT_E114_M1_REF
    data = json.loads(res_path.read_text(encoding="utf-8"))
    s_fit = float(data["scale_regression"]["s_fit"])
    b1 = data["arms"]["B1_copy_sfit"]
    m1 = data["arms"]["M_g1_sfit"]
    return s_fit, b1, m1


def evaluate_e117_val_criteria(
    arm_summaries: dict[str, dict[str, object]],
    arm_diagnostics: dict[str, dict[str, object]],
    n_out: int,
    *,
    b1_ref: dict[str, object] = DEFAULT_E114_B1_REF,
    m1_ref: dict[str, object] = DEFAULT_E114_M1_REF,
    selection_mode: str = "strat",
) -> dict[str, object]:
    """Escolhe o menor α entre os braços do modo `selection_mode` que cumpra os 5 critérios e avalia aceitação."""
    m1_expr = float(m1_ref["blocks"]["expression_change"]["mean"])
    b1_total = float(b1_ref["total_mean"])
    b1_state = float(b1_ref["blocks"]["state_distribution"]["mean"])
    b1_shape = float(b1_ref["blocks"]["shape_scale"]["mean"])
    b1_local = float(b1_ref["blocks"]["local_organization"]["mean"])

    thresholds = {
        "cos_min_per_seed": 0.95,
        "expression_change_min": m1_expr - 1.0,
        "state_distribution_min": b1_state - 1.0,
        "local_organization_min": b1_local - 1.0,
        "shape_scale_min": b1_shape - 1.5,
        "ess_min": 3.0 * float(n_out),
        "accept_total_min": b1_total + 1.5,
    }

    strat_candidates: list[tuple[float, str]] = []
    for arm_name, diag in arm_diagnostics.items():
        if diag.get("mode") == selection_mode and float(diag.get("alpha", 0.0)) > 0.0 and arm_name in arm_summaries:
            strat_candidates.append((float(diag["alpha"]), arm_name))
    strat_candidates.sort(key=lambda item: item[0])

    per_candidate: dict[str, dict[str, object]] = {}
    chosen_arm: str | None = None
    chosen_alpha: float | None = None

    for alpha_val, arm_name in strat_candidates:
        s = arm_summaries[arm_name]
        b = s["blocks"]
        d = arm_diagnostics[arm_name]
        per_seed = d["per_seed"]
        min_cos = min(float(v["cos"]) for v in per_seed.values())
        ess = float(d["ess"])
        expr_mean = float(b["expression_change"]["mean"])
        state_mean = float(b["state_distribution"]["mean"])
        shape_mean = float(b["shape_scale"]["mean"])
        local_mean = float(b["local_organization"]["mean"])
        total_mean = float(s["total_mean"])

        checks = {
            "cos_all_seeds": min_cos >= thresholds["cos_min_per_seed"],
            "expression_change": expr_mean >= thresholds["expression_change_min"],
            "state_and_local": (
                state_mean >= thresholds["state_distribution_min"]
                and local_mean >= thresholds["local_organization_min"]
            ),
            "shape_scale": shape_mean >= thresholds["shape_scale_min"],
            "ess": ess >= thresholds["ess_min"],
        }
        eligible = all(checks.values())
        per_candidate[arm_name] = {
            "alpha": alpha_val,
            "total_mean": total_mean,
            "min_cos": min_cos,
            "ess": ess,
            "blocks": {
                "expression_change": expr_mean,
                "state_distribution": state_mean,
                "shape_scale": shape_mean,
                "local_organization": local_mean,
            },
            "checks": checks,
            "eligible": eligible,
        }
        if eligible and chosen_arm is None:
            chosen_arm = arm_name
            chosen_alpha = alpha_val

    accepted = bool(
        chosen_arm is not None
        and float(arm_summaries[chosen_arm]["total_mean"]) >= thresholds["accept_total_min"]
    )
    return {
        "thresholds": thresholds,
        "references": {
            "B1_copy_sfit": {
                "total_mean": b1_total,
                "state_distribution": b1_state,
                "shape_scale": b1_shape,
                "local_organization": b1_local,
            },
            "M_g1_sfit": {
                "total_mean": float(m1_ref["total_mean"]),
                "expression_change": m1_expr,
            },
        },
        "candidates": per_candidate,
        "chosen_arm": chosen_arm,
        "chosen_alpha": chosen_alpha,
        "chosen_total_mean": float(arm_summaries[chosen_arm]["total_mean"]) if chosen_arm is not None else None,
        "accepted": accepted,
    }


def _format_val_summary_md(results: dict[str, object]) -> str:
    arms_order = list(results["arms_order"])
    crit = results["criteria"]
    lines = [
        "# E117 — Task 2 coração v2: validação temporal (`T2:heart:val_extrap`, E9.5 → E10.5)",
        "",
        f"- **Pool:** `{results['pool_path']}` (`n_pool={results['n_pool']}`, `n_out={results['n_out']}`, `grid={results['grid']}`)",
        f"- **Escala:** `s_fit = {results['s_fit']:.6f}` | **λ:** `{results['lam']}` | **Seeds:** `{results['replicate_seeds']}`",
        "",
        "## Placar — âncoras oficiais `T2:heart:val_extrap` (média ± dp; 0–100)",
        "",
        "| Braço | Total | Expressão (25%) | Estados (25%) | Forma/escala (25%) | Org. local (25%) | ESS | `cos(sh,δ)` min | `‖sh‖/‖δ‖` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms_order:
        s = results["arms"][arm]
        b = s["blocks"]
        d = results["arm_diagnostics"][arm]
        lines.append(
            f"| `{arm}` | {s['total_mean']:.2f} ± {s['total_sd']:.2f} | "
            f"{b['expression_change']['mean']:.2f} ± {b['expression_change']['sd']:.2f} | "
            f"{b['state_distribution']['mean']:.2f} ± {b['state_distribution']['sd']:.2f} | "
            f"{b['shape_scale']['mean']:.2f} ± {b['shape_scale']['sd']:.2f} | "
            f"{b['local_organization']['mean']:.2f} ± {b['local_organization']['sd']:.2f} | "
            f"{d['ess']:.0f} | {d['min_cos']:.4f} | {d['mean_norm_ratio']:.3f} |"
        )

    lines.extend([
        "",
        "## Critério de escolha de α (entre `" + str(SELECTION_MODE) + "`)",
        "",
        f"- **Braço escolhido:** `{crit['chosen_arm']}` (α = `{crit['chosen_alpha']}`, "
        f"total = `{crit['chosen_total_mean']}`)",
        f"- **Aceita v2 (`total >= B1_copy_sfit + 1.5 = {crit['thresholds']['accept_total_min']:.2f}`):** "
        f"**{'SIM' if crit['accepted'] else 'NÃO'}**",
        "",
    ])
    return "\n".join(lines)


def run_val(args: argparse.Namespace) -> None:
    rep_seeds = REPLICATE_SEEDS
    arm_specs = VAL_ARMS
    if args.quick:
        rep_seeds = (42,)
        arm_specs = VAL_QUICK_ARMS
        args.n_out = 1000

    val_dir = args.output_dir / "val"
    pred_dir = val_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads)
    t_start = time.time()
    log = lambda msg: print(f"[{time.time() - t_start:7.1f}s] [val] {msg}", flush=True)

    s_fit_e114, b1_ref, m1_ref = _load_e114_refs(args.e114_dir)
    s_scale = float(args.scale) if args.scale is not None else float(s_fit_e114)

    target_path = args.e114_dir / "target.h5ad"
    ref_path = args.e114_dir / "reference.h5ad"
    if not target_path.exists() or not ref_path.exists():
        raise FileNotFoundError(f"target.h5ad ou reference.h5ad ausente em {args.e114_dir}")

    # 1. Carregar pool E9.5 e delta médio das seeds 42/43/44 do E114 (M_g1_sfit)
    t0 = time.time()
    x95, xyz95, ct95, genes95 = _load_t2_stage(args.e95)
    pb_pool = x95.mean(axis=0, dtype=np.float64)
    pb_preds: list[np.ndarray] = []
    for s in REPLICATE_SEEDS:
        p_m1 = args.e114_dir / "predictions" / f"M_g1_sfit_seed{s}.h5ad"
        pb_s, _ = _load_pseudobulk(p_m1, expected_genes=genes95)
        pb_preds.append(pb_s)
    pb_pred_mean = np.mean(pb_preds, axis=0)
    delta = pb_pred_mean - pb_pool
    n_pool = len(x95)
    load_s = round(time.time() - t0, 2)
    log(f"pool E9.5 carregado ({n_pool}x{len(genes95)}), ||delta||={np.linalg.norm(delta):.4f} ({load_s:.1f}s)")

    # 2. Pesos por alpha único (entropy balancing)
    t0 = time.time()
    weights_by_alpha: dict[tuple[str, float], np.ndarray] = {}
    balancing_by_alpha: dict[str, dict[str, object]] = {}
    vox95 = _assign_voxel_ids(xyz95, args.grid)
    unique_keys = sorted({("sbal" if spec["mode"] == "sbal" else "global", float(spec["alpha"])) for spec in arm_specs})
    for kind, alpha_val in unique_keys:
        mu_target = pb_pool + alpha_val * delta
        if kind == "sbal":
            w, info = voxel_balance_weights(x95, mu_target, vox95, lam=args.lam, maxiter=2 * args.maxiter)
        else:
            w, info = entropy_balance_weights(x95, mu_target, lam=args.lam, maxiter=args.maxiter)
        weights_by_alpha[(kind, alpha_val)] = w
        balancing_by_alpha[f"{kind}_{_format_alpha_tag(alpha_val)}"] = info
        log(
            f"{kind} alpha={_format_alpha_tag(alpha_val)}: converged={info['converged']}, "
            f"ESS={info['ess']:.1f} ({info['ess_ratio']*100:.1f}%), "
            f"max(w)*n={info['max_w_times_n']:.2f}, mu_err={info['mu_err_l2']:.2e}"
        )
    balance_s = round(time.time() - t0, 2)

    # 3. Amostragem, geração de .h5ad, contrato e placar veckit
    t0 = time.time()
    pred_paths: dict[str, dict[int, Path]] = {}
    raw_by_arm: dict[str, dict[int, dict[str, float]]] = {}
    arm_diagnostics: dict[str, dict[str, object]] = {}
    contracts: dict[str, dict[str, object]] = {}

    for spec in arm_specs:
        arm_name = str(spec["name"])
        mode = str(spec["mode"])
        alpha_val = float(spec["alpha"])
        kind = "sbal" if mode == "sbal" else "global"
        w = weights_by_alpha[(kind, alpha_val)]
        b_info = balancing_by_alpha[f"{kind}_{_format_alpha_tag(alpha_val)}"]

        pred_paths[arm_name] = {}
        raw_by_arm[arm_name] = {}
        per_seed_diag: dict[str, dict[str, float]] = {}

        for rep_seed in rep_seeds:
            if mode == "iid":
                idx = weighted_iid_sample(w, args.n_out, rep_seed)
            elif mode in ("strat", "sbal"):
                idx = stratified_weighted_sample(w, xyz95, args.n_out, rep_seed, grid=args.grid)
            else:
                raise ValueError(f"Modo desconhecido: {mode}")

            xyz_out = inherit_positions(xyz95, idx, scale=s_scale)
            rms_out = compute_rms(xyz_out)
            shift_diag = realized_shift_stats(x95, idx, delta)
            shift_diag["ess"] = float(b_info["ess"])
            shift_diag["rms"] = rms_out
            per_seed_diag[str(rep_seed)] = shift_diag

            p_out = pred_dir / f"{arm_name}_seed{rep_seed}.h5ad"
            pred_paths[arm_name][rep_seed] = p_out
            contracts[f"{arm_name}_seed{rep_seed}"] = _save_t2_h5ad(
                p_out,
                x95[idx],
                xyz_out,
                genes95,
                [f"{arm_name}_{rep_seed}_{i}" for i in range(args.n_out)],
                obs={"celltype": ct95[idx]},
                uns={
                    "experiment": "E117",
                    "subcommand": "val",
                    "arm": arm_name,
                    "mode": mode,
                    "alpha": alpha_val,
                    "grid": args.grid,
                    "scale": s_scale,
                    "seed": rep_seed,
                },
                min_cells=HEART_MIN_CELLS,
                max_cells=25179,
            )

            res = veckit.score(
                "T2",
                input=p_out,
                target=target_path,
                reference=ref_path,
                setting="heart",
                seed=0,
            )
            raw_by_arm[arm_name][rep_seed] = res["metrics"]

        cos_vals = [v["cos"] for v in per_seed_diag.values()]
        ratio_vals = [v["norm_ratio"] for v in per_seed_diag.values()]
        genes_vals = [v["median_genes_per_cell"] for v in per_seed_diag.values()]
        rms_vals = [v["rms"] for v in per_seed_diag.values()]
        arm_diagnostics[arm_name] = {
            "mode": mode,
            "alpha": alpha_val,
            "ess": float(b_info["ess"]),
            "max_w_times_n": float(b_info["max_w_times_n"]),
            "min_cos": float(min(cos_vals)),
            "mean_cos": float(np.mean(cos_vals)),
            "mean_norm_ratio": float(np.mean(ratio_vals)),
            "mean_median_genes_per_cell": float(np.mean(genes_vals)),
            "mean_rms": float(np.mean(rms_vals)),
            "per_seed": per_seed_diag,
        }

    del x95, xyz95, ct95
    eval_s = round(time.time() - t0, 2)

    arm_names = [str(spec["name"]) for spec in arm_specs]
    replicates_out: dict[str, dict[str, object]] = {}
    arm_summaries: dict[str, dict[str, object]] = {}
    for arm_name in arm_names:
        rep_list = []
        replicates_out[arm_name] = {}
        for rep_seed in rep_seeds:
            raw_m = raw_by_arm[arm_name][rep_seed]
            sk = score_replicate_skills(raw_m, OFFICIAL_VAL_EXTRAP_FLOOR, OFFICIAL_VAL_EXTRAP_CEILING)
            entry = {"raw": raw_m, **sk}
            replicates_out[arm_name][str(rep_seed)] = entry
            rep_list.append(entry)
        arm_summaries[arm_name] = summarize_arm_replicates(rep_list)

    criteria = evaluate_e117_val_criteria(
        arm_summaries, arm_diagnostics, args.n_out, b1_ref=b1_ref, m1_ref=m1_ref,
        selection_mode=SELECTION_MODE,
    )

    cfg_payload = vars(args) | {
        "subcommand": "val",
        "replicate_seeds": list(rep_seeds),
        "arms": [dict(spec) for spec in arm_specs],
        "s_fit": s_scale,
    }
    (val_dir / "config.json").write_text(json.dumps(cfg_payload, indent=2, default=str) + "\n", encoding="utf-8")

    results = {
        "experiment": "E117",
        "subcommand": "val",
        "quick": bool(args.quick),
        "pool_path": str(args.e95),
        "n_pool": int(n_pool),
        "n_out": int(args.n_out),
        "grid": int(args.grid),
        "lam": float(args.lam),
        "maxiter": int(args.maxiter),
        "s_fit": s_scale,
        "replicate_seeds": list(rep_seeds),
        "arms_order": arm_names,
        "balancing_by_alpha": balancing_by_alpha,
        "arm_diagnostics": arm_diagnostics,
        "arms": arm_summaries,
        "replicates": replicates_out,
        "criteria": criteria,
        "contracts": contracts,
        "timings_s": {
            "load_s": load_s,
            "balance_s": balance_s,
            "sample_and_score_s": eval_s,
            "total_s": round(time.time() - t_start, 2),
        },
    }
    (val_dir / "results.json").write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    summary_md = _format_val_summary_md(results)
    (val_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    log("resumo:\n" + summary_md)


def _resolve_prod_scale(scale_arg: float | None, e116_manifest_path: Path) -> float:
    if scale_arg is not None:
        return float(scale_arg)
    if e116_manifest_path.exists():
        man = json.loads(e116_manifest_path.read_text(encoding="utf-8"))
        sub_heart = man.get("subcommands", {}).get("heart", {})
        if "s_day" in sub_heart:
            return float(sub_heart["s_day"])
    return DEFAULT_E116_SDAY


def run_prod(args: argparse.Namespace) -> None:
    if args.alpha < 0.0:
        raise ValueError(f"--alpha deve ser >= 0; recebido {args.alpha}")
    if args.quick:
        args.n_out = 1000

    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads)
    t_start = time.time()
    log = lambda msg: print(f"[{time.time() - t_start:7.1f}s] [prod] {msg}", flush=True)

    panel_genes = load_panel_genes(args.panel)
    if len(panel_genes) != 500:
        raise ValueError(f"Esperados 500 genes no painel do coração; recebido {len(panel_genes)}")

    s_scale = _resolve_prod_scale(args.scale, args.e116_manifest)

    # 1. Carregar E10.5 inteiro alinhado ao painel oficial e calcular delta = pb(heart_P1) - pb(E10.5)
    t0 = time.time()
    x105, xyz105, ct105, genes105 = _load_t2_stage(args.e105)
    x105, discarded = select_panel_genes(x105, genes105, panel_genes)
    pb_pool = x105.mean(axis=0, dtype=np.float64)
    pb_p1, _ = _load_pseudobulk(args.heart_p1, expected_genes=panel_genes)
    delta = pb_p1 - pb_pool
    n_pool = len(x105)
    load_s = round(time.time() - t0, 2)
    log(
        f"pool E10.5 carregado ({n_pool}x{len(panel_genes)}, descartados={discarded}), "
        f"s={s_scale:.6f}, ||delta||={np.linalg.norm(delta):.4f} ({load_s:.1f}s)"
    )

    # 2. Gerar candidato principal (alpha) e controle (alpha=0, copy)
    alpha_tag = _format_alpha_tag(args.alpha)
    specs = (
        {"key": f"heart_v2_a{alpha_tag}", "alpha": float(args.alpha)},
        {"key": "heart_v2_copy", "alpha": 0.0},
    )

    diag_tgt = args.e116_heart_dir / "diagnostic_target.h5ad"
    diag_ref = args.e116_heart_dir / "diagnostic_reference.h5ad"
    has_diag = diag_tgt.exists() and diag_ref.exists()

    t0 = time.time()
    file_entries: dict[str, dict[str, object]] = {}
    for spec in specs:
        cand_name = str(spec["key"])
        alpha_val = float(spec["alpha"])
        mu_target = pb_pool + alpha_val * delta
        if args.mode == "sbal":
            w, bal_info = voxel_balance_weights(
                x105, mu_target, _assign_voxel_ids(xyz105, args.grid), lam=args.lam, maxiter=2 * args.maxiter,
            )
        else:
            w, bal_info = entropy_balance_weights(x105, mu_target, lam=args.lam, maxiter=args.maxiter)
        idx = stratified_weighted_sample(w, xyz105, args.n_out, args.seed, grid=args.grid)
        xyz_out = inherit_positions(xyz105, idx, scale=s_scale)
        rms_out = compute_rms(xyz_out)
        shift_stats = realized_shift_stats(x105, idx, delta)

        out_path = args.output_dir / f"{cand_name}.h5ad"
        contract = _save_t2_h5ad(
            out_path,
            x105[idx],
            xyz_out,
            panel_genes,
            [f"{cand_name}_{i}" for i in range(args.n_out)],
            obs={"celltype": ct105[idx]},
            uns={
                "experiment": "E117",
                "subcommand": "prod",
                "candidate": cand_name,
                "alpha": alpha_val,
                "mode": args.mode,
                "grid": args.grid,
                "scale": s_scale,
                "seed": args.seed,
            },
            min_cells=HEART_MIN_CELLS,
            max_cells=HEART_MAX_CELLS,
        )
        diag = (
            run_veckit_diagnostic(out_path, diag_tgt, diag_ref, setting="heart")
            if has_diag
            else {"note": "arquivos diagnósticos ausentes; pulado", "all_finite": None}
        )
        sha = _file_sha256(out_path)
        file_entries[cand_name] = {
            "path": str(out_path),
            "sha256": sha,
            "n_cells": int(args.n_out),
            "n_genes": int(len(panel_genes)),
            "rms_coords": rms_out,
            "alpha": alpha_val,
            "ess": float(bal_info["ess"]),
            "max_w_times_n": float(bal_info["max_w_times_n"]),
            "cos_delta": float(shift_stats["cos"]),
            "norm_ratio": float(shift_stats["norm_ratio"]),
            "realized_shift": shift_stats,
            "balancing": bal_info,
            "contract": contract,
            "veckit_diagnostic": diag,
        }
        log(
            f"{cand_name}: n={args.n_out}, rms={rms_out:.2f}, ESS={bal_info['ess']:.1f}, "
            f"cos={shift_stats['cos']:.4f}, ratio={shift_stats['norm_ratio']:.3f}, "
            f"genes_med={shift_stats['median_genes_per_cell']:.1f}, sha={sha[:12]}..."
        )

    del x105, xyz105, ct105
    gen_s = round(time.time() - t0, 2)

    prod_config = vars(args) | {
        "subcommand": "prod",
        "s_day": s_scale,
        "panel_genes_count": int(len(panel_genes)),
        "n_pool": int(n_pool),
        "limits": {"min_cells": HEART_MIN_CELLS, "max_cells": HEART_MAX_CELLS},
    }
    cfg_path = args.output_dir / "config.json"
    cfg_path.write_text(json.dumps(prod_config, indent=2, default=str) + "\n", encoding="utf-8")

    manifest = {
        "experiment": "E117",
        "subcommand": "prod",
        "quick": bool(args.quick),
        "config": prod_config,
        "files": file_entries,
        "timings_s": {
            "load_s": load_s,
            "generate_and_diag_s": gen_s,
            "total_s": round(time.time() - t_start, 2),
        },
    }
    man_path = args.output_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    log(f"concluído; manifest={man_path}, config={cfg_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    pv = subparsers.add_parser("val", help="Validação temporal T2:heart:val_extrap (E9.5 → E10.5)")
    pv.add_argument("--e95", type=Path, default=Path("data/T2/E9.5.h5ad"))
    pv.add_argument("--e114-dir", type=Path, default=Path("outputs/t2/E114"))
    pv.add_argument("--output-dir", type=Path, default=Path("outputs/t2/E117"))
    pv.add_argument("--scale", type=float, default=None, help="Override de escala (padrão: s_fit do E114)")
    pv.add_argument("--n-out", type=int, default=8393)
    pv.add_argument("--grid", type=int, default=8)
    pv.add_argument("--lam", type=float, default=1e-3)
    pv.add_argument("--maxiter", type=int, default=500)
    pv.add_argument("--seed", type=int, default=42)
    pv.add_argument("--threads", type=int, default=4)
    pv.add_argument("--quick", action="store_true", help="Modo rápido: 1 seed, 3 braços, n=1000")
    pv.set_defaults(func=run_val)

    pp = subparsers.add_parser("prod", help="Produção E12.5 a partir de E10.5 + direção de heart_P1")
    pp.add_argument("--e105", type=Path, default=Path("data/T2/E10.5.h5ad"))
    pp.add_argument("--heart-p1", type=Path, default=Path("outputs/t2/E116/heart/heart_P1.h5ad"))
    pp.add_argument("--e116-heart-dir", type=Path, default=Path("outputs/t2/E116/heart"))
    pp.add_argument("--e116-manifest", type=Path, default=Path("outputs/t2/E116/manifest.json"))
    pp.add_argument("--panel", type=Path, default=Path("data/T2/panels/T2__heart__test_extrap.genes.txt"))
    pp.add_argument("--output-dir", type=Path, default=Path("outputs/t2/E117"))
    pp.add_argument("--alpha", type=float, default=1.0, help="α escolhido na validação")
    pp.add_argument("--mode", choices=("strat", "sbal"), default="sbal",
                    help="strat: balanceamento global + sorteio por voxel; sbal: balanceamento sob a restrição por voxel")
    pp.add_argument("--scale", type=float, default=None, help="Override de escala (padrão: s_day do E116)")
    pp.add_argument("--n-out", type=int, default=11547)
    pp.add_argument("--grid", type=int, default=8)
    pp.add_argument("--lam", type=float, default=1e-3)
    pp.add_argument("--maxiter", type=int, default=500)
    pp.add_argument("--seed", type=int, default=42)
    pp.add_argument("--threads", type=int, default=4)
    pp.add_argument("--quick", action="store_true", help="Modo rápido: n=1000")
    pp.set_defaults(func=run_prod)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
