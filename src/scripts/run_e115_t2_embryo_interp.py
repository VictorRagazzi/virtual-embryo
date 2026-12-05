"""E115 — Task 2 embrião: validação da interpolação E7.25 → E7.5 (← E8.0) com âncoras oficiais.

Treina exclusivamente nos estágios E6.75, E7.25 e E8.0 (painel de 498 genes) e avalia a
interpolação em E7.5 (a = 1/3 do passo E7.25 → E8.0) no quadro oficial `T2:embryo:val_interp`.

    uv run --no-sync python -m src.scripts.run_e115_t2_embryo_interp
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import torch
import veckit
from sklearn.cluster import MiniBatchKMeans

from src.approaches.population_transformer.nonlinear_pca import build_encoder
from src.scripts.run_e028_official_only import seed_all
from src.scripts.run_e029_generate import normalize_log1p_cp10k
from src.scripts.run_e029_grouped_official import generate_zero_weighted, group_state
from src.scripts.run_e031_selective_activation import scale_prediction  # noqa: F401
from src.scripts.run_e075_rollout_e125 import fit_multi, group_support_of, rollout_step
from src.scripts.run_e113_t2_heart_v0 import (
    _load_t2_stage,
    _save_t2_h5ad,
    compute_floor_ceiling,
    compute_rms,
    inherit_positions,
)
from src.scripts.run_e114_t2_heart_temporal import (
    EXTRA_RAW_METRICS,
    _summarize_all_arms,
    build_temporal_transitions,
    split_train_val,
)

ARMS = (
    "B0_copy",
    "B1_copy_scale",
    "I_state",
    "M_model",
    "M_model_g1",
    "MIX_cells",
    "C_ceiling",
)
REPLICATE_SEEDS = (42, 43, 44)
ALPHA_INTERP = (7.5 - 7.25) / (8.0 - 7.25)
EMBRYO_PANEL_GENES = 498
EMBRYO_MIN_CELLS = 583
EMBRYO_MAX_CELLS = 5000

# Âncoras oficiais do quadro T2:embryo:val_interp (docs/E115_T2_EMBRYO_INTERP.md).
OFFICIAL_VAL_INTERP_FLOOR: dict[str, float] = {
    "de_score": 0.0,
    "de_direction": 0.0,
    "mmd_u": 0.08571,
    "variogram": 0.053533,
    "d2_shape": 0.05306,
    "occupancy_dice": 0.7047,
    "scale_log_ratio": 0.3063,
    "neighborhood_mmd": 0.21105,
}
OFFICIAL_VAL_INTERP_CEILING: dict[str, float] = {
    "de_score": 0.8413,
    "de_direction": 0.9185,
    "mmd_u": 0.00307,
    "variogram": 0.001264,
    "d2_shape": 0.00268,
    "occupancy_dice": 0.7661,
    "scale_log_ratio": 0.0053,
    "neighborhood_mmd": 0.01128,
}


def build_embryo_train_stages(
    e675_path: Path = Path("data/T2/E6.75.h5ad"),
    e725_path: Path = Path("data/T2/E7.25.h5ad"),
    e80_path: Path = Path("data/T2/E8.0.h5ad"),
) -> tuple[dict[str, object], ...]:
    """Monta os 3 estágios de treino (E6.75, E7.25, E8.0), garantindo que E7.5 nunca entre."""
    stages = (
        {"name": "E6.75", "stage": 6.75, "path": Path(e675_path)},
        {"name": "E7.25", "stage": 7.25, "path": Path(e725_path)},
        {"name": "E8.0", "stage": 8.0, "path": Path(e80_path)},
    )
    for item in stages:
        name = str(item["name"]).lower()
        path_str = str(item["path"]).lower()
        if (
            "7.5" in name
            or "e7.5" in path_str
            or "e75" in path_str
            or abs(float(item["stage"]) - 7.5) < 1e-6
        ):
            raise ValueError(f"E7.5 não pode entrar nos estágios de treino: {item}")
    return stages


def select_panel_genes(
    matrix: np.ndarray,
    source_genes: Sequence[str] | np.ndarray,
    panel_genes: Sequence[str] | np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Alinha/filtra `matrix` para exatamente `panel_genes` na ordem exata do painel."""
    src = np.asarray(source_genes, dtype=str)
    tgt = np.asarray(panel_genes, dtype=str)
    if matrix.ndim != 2 or matrix.shape[1] != len(src):
        raise ValueError(f"Shape de matrix {matrix.shape} incompatível com {len(src)} genes de origem")
    if len(np.unique(src)) != len(src):
        raise ValueError("source_genes contém nomes duplicados")
    if len(np.unique(tgt)) != len(tgt):
        raise ValueError("panel_genes contém nomes duplicados")

    if np.array_equal(src, tgt):
        return np.asarray(matrix, dtype=np.float32), []

    pos_by_gene = {str(g): i for i, g in enumerate(src)}
    missing = [str(g) for g in tgt if str(g) not in pos_by_gene]
    if missing:
        raise ValueError(f"Genes do painel ausentes na origem: {missing[:10]}")

    keep_idx = np.asarray([pos_by_gene[str(g)] for g in tgt], dtype=np.int64)
    tgt_set = set(str(g) for g in tgt)
    discarded = [str(g) for g in src if str(g) not in tgt_set]
    aligned = np.asarray(matrix[:, keep_idx], dtype=np.float32)
    return aligned, discarded


def compute_interpolated_scale(rms_start: float, rms_end: float, alpha: float) -> float:
    """Escala geométrica interpolada `(rms_end / rms_start) ** alpha`."""
    r0 = float(rms_start)
    r1 = float(rms_end)
    a = float(alpha)
    if not (np.isfinite(r0) and np.isfinite(r1) and np.isfinite(a)):
        raise ValueError("Argumentos devem ser finitos")
    if r0 <= 0.0 or r1 <= 0.0:
        raise ValueError(f"RMS deve ser positivo; recebido rms_start={r0}, rms_end={r1}")
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"alpha deve estar em [0, 1]; recebido {a}")
    return float((r1 / r0) ** a)


def interpolate_group_state(
    state_src: dict[str, np.ndarray],
    state_tgt: dict[str, np.ndarray],
    alpha: float,
    *,
    prop_floor: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Interpola estado de grupo (proporção log-linear com piso 1e-8, centro e dispersão lineares).

    Grupos vazios em `state_tgt` (proporção <= 0) preservam centro e dispersão de `state_src`.
    """
    a = float(alpha)
    if not (np.isfinite(a) and 0.0 <= a <= 1.0):
        raise ValueError(f"alpha deve estar em [0, 1]; recebido {a}")

    p_src_raw = np.asarray(state_src["proportion"], dtype=np.float64)
    p_tgt_raw = np.asarray(state_tgt["proportion"], dtype=np.float64)
    c_src = np.asarray(state_src["latent_mean"], dtype=np.float64)
    c_tgt = np.asarray(state_tgt["latent_mean"], dtype=np.float64)
    d_src = np.asarray(state_src["latent_dispersion"], dtype=np.float64)
    d_tgt = np.asarray(state_tgt["latent_dispersion"], dtype=np.float64)

    if p_src_raw.shape != p_tgt_raw.shape or c_src.shape != c_tgt.shape or d_src.shape != d_tgt.shape:
        raise ValueError("Shapes incompatíveis entre state_src e state_tgt")

    floor = np.float64(prop_floor)
    log_p_src = np.log(np.maximum(p_src_raw, floor))
    log_p_tgt = np.log(np.maximum(p_tgt_raw, floor))
    prop = np.exp((1.0 - a) * log_p_src + a * log_p_tgt)
    prop /= prop.sum()

    empty_tgt = p_tgt_raw <= 0.0
    center = np.where(empty_tgt[:, None], c_src, c_src + a * (c_tgt - c_src))
    dispersion = np.where(empty_tgt[:, None], d_src, (1.0 - a) * d_src + a * d_tgt)

    return {
        "proportion": prop.astype(np.float32),
        "latent_mean": center.astype(np.float32),
        "latent_dispersion": dispersion.astype(np.float32),
    }


def generate_from_state(
    pred_state: dict[str, np.ndarray],
    encoder,
    normalize,
    clusterer: MiniBatchKMeans,
    source: np.ndarray,
    support: np.ndarray,
    n_out: int,
    gen_seed: int,
    beta: float = 0.0,
    groups: int = 32,
    *,
    src_latent: np.ndarray | None = None,
    input_state: dict[str, np.ndarray] | None = None,
    labels: np.ndarray | None = None,
    self_anchor: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, object], np.ndarray]:
    """Gera população a partir de um estado de grupo alvo (mesmo caminho do `rollout_step`)."""
    if src_latent is None:
        src_latent = encoder.transform(normalize(source))
    if input_state is None or labels is None:
        input_state, _, labels = group_state(src_latent, clusterer)

    mats, out_groups, selected = generate_zero_weighted(
        pred_state,
        input_state,
        src_latent,
        source,
        labels,
        encoder,
        n_out,
        gen_seed,
        support,
        [beta],
        **({"self_anchor": True} if self_anchor else {}),
        return_selected=True,
    )
    out = normalize_log1p_cp10k(mats[float(beta)])
    del mats

    realized = np.bincount(out_groups, minlength=groups) / len(out_groups)
    info: dict[str, object] = {
        "input_proportion": input_state["proportion"].round(5).tolist(),
        "predicted_proportion": np.asarray(pred_state["proportion"]).round(5).tolist(),
        "realized_proportion": realized.round(5).tolist(),
        "mean_center_shift_norm": float(
            np.linalg.norm(pred_state["latent_mean"] - input_state["latent_mean"], axis=1).mean()
        ),
    }
    return out, out_groups, info, selected


def canonicalize_coords(coords: np.ndarray) -> np.ndarray:
    """Canonicaliza nuvem 3D: centra, alinha aos eixos principais (var. decrescente), sinal m3>=0, RMS=1."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"coords deve ter shape (n, 3) com n > 0; recebido {pts.shape}")
    if not np.isfinite(pts).all():
        raise ValueError("coords contém NaN ou infinito")

    centered = pts - pts.mean(axis=0)
    cov = (centered.T @ centered) / float(len(centered))
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    axes = evecs[:, order]
    rotated = centered @ axes

    third_moment = np.mean(rotated ** 3, axis=0)
    signs = np.where(third_moment < 0.0, -1.0, 1.0)
    rotated = rotated * signs[None, :]

    rms = float(np.sqrt(np.mean(np.sum(rotated ** 2, axis=1))))
    if not np.isfinite(rms) or rms <= 0.0:
        raise ValueError(f"RMS inválido na canonicalização: {rms}")
    return (rotated / rms).astype(np.float32)


def mix_cells_prediction(
    x_src: np.ndarray,
    xyz_src: np.ndarray,
    x_tgt: np.ndarray,
    xyz_tgt: np.ndarray,
    n_out: int,
    alpha: float,
    target_rms: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Mistura round(n_out * (1 - alpha)) de src e o resto de tgt com nuvens canonicalizadas."""
    n_src = int(round(n_out * (1.0 - float(alpha))))
    n_tgt = int(n_out - n_src)
    if n_src <= 0 or n_tgt <= 0 or n_src > len(x_src) or n_tgt > len(x_tgt):
        raise ValueError(f"Tamanhos inválidos para MIX_cells: n_src={n_src}, n_tgt={n_tgt}")

    rng = np.random.default_rng(seed)
    idx_src = np.sort(rng.choice(len(x_src), n_src, replace=False))
    idx_tgt = np.sort(rng.choice(len(x_tgt), n_tgt, replace=False))

    x_mix = np.concatenate([x_src[idx_src], x_tgt[idx_tgt]], axis=0).astype(np.float32)
    canon_src = canonicalize_coords(xyz_src[idx_src]).astype(np.float64)
    canon_tgt = canonicalize_coords(xyz_tgt[idx_tgt]).astype(np.float64)
    xyz_mix = (np.concatenate([canon_src, canon_tgt], axis=0) * float(target_rms)).astype(np.float32)
    return x_mix, xyz_mix, {"n_src": n_src, "n_tgt": n_tgt}


def evaluate_e115_criteria(official_arm_summaries: dict[str, dict[str, object]]) -> dict[str, object]:
    """Avalia os 3 critérios declarados em docs/E115_T2_EMBRYO_INTERP.md."""
    b0_total = float(official_arm_summaries["B0_copy"]["total_mean"])
    b1_total = float(official_arm_summaries["B1_copy_scale"]["total_mean"])
    i_total = float(official_arm_summaries["I_state"]["total_mean"])
    m_total = float(official_arm_summaries["M_model"]["total_mean"])
    mg1_total = float(official_arm_summaries["M_model_g1"]["total_mean"])
    mix_total = float(official_arm_summaries["MIX_cells"]["total_mean"])
    c_total = float(official_arm_summaries["C_ceiling"]["total_mean"])

    c1_pass = bool(47.0 <= b0_total <= 53.0)

    best_interp_arm = "I_state" if i_total >= m_total else "M_model"
    best_interp_total = max(i_total, m_total)
    c2_delta = best_interp_total - b1_total
    c2_pass = bool(c2_delta >= 3.0)

    choice_candidates = {
        "B1_copy_scale": b1_total,
        "I_state": i_total,
        "M_model": m_total,
        "MIX_cells": mix_total,
    }
    winner_arm = max(choice_candidates, key=lambda k: choice_candidates[k])

    return {
        "sanidade_ancoras": {
            "passed": c1_pass,
            "rule": "47.0 <= B0_copy.total_mean <= 53.0 (âncoras oficiais T2:embryo:val_interp)",
            "b0_total_mean": b0_total,
        },
        "interpolacao_vale_a_pena": {
            "passed": c2_pass,
            "rule": "max(I_state, M_model).total_mean >= B1_copy_scale.total_mean + 3.0",
            "best_interp_arm": best_interp_arm,
            "best_interp_total_mean": best_interp_total,
            "b1_copy_scale_total_mean": b1_total,
            "delta": float(c2_delta),
        },
        "escolha_producao_e775": {
            "rule": "maior total médio entre B1_copy_scale, I_state, M_model e MIX_cells",
            "winner": winner_arm,
            "winner_total_mean": choice_candidates[winner_arm],
            "candidates": choice_candidates,
        },
        "report_only": {
            "m_model_g1_total_mean": mg1_total,
            "m_model_g1_vs_m_model": float(mg1_total - m_total),
            "c_ceiling_total_mean": c_total,
        },
        "all_passed": bool(c1_pass and c2_pass),
    }


def _format_summary_md(results: dict[str, object]) -> str:
    sc = results["scale_interpolation"]
    criteria = results["criteria"]
    ckpt = results["training"]["checkpoint"]
    stage_rms = ", ".join(f"{s['name']} `{s['rms']:.2f}`" for s in results["train_stages"])

    lines = [
        "# E115 — Task 2 embrião: validação da interpolação E7.25 → E7.5 (← E8.0)",
        "",
        f"> **Nota:** {results['caveat']}",
        "",
        f"- **Painel:** `{results['genes_count']}` genes (descartados de E7.5/E8.0: `{results['discarded_genes_by_stage']['E8.0']}`)",
        f"- **RMS dos estágios de treino:** {stage_rms} (diagnóstico E7.5 = `{sc['rms_e75_diag']:.2f}`)",
        f"- **Escala interpolada (`a = {sc['alpha']:.6f}`):** **`s_interp = {sc['s_interp']:.6f}`** "
        f"(diagnóstico `s_oracle = rms(E7.5)/rms(E7.25) = {sc['s_oracle_diag']:.6f}`)",
        f"- **Checkpoint Transformer:** época `{ckpt['epoch']}`, val_loss `{ckpt['validation_loss']:.6f}`, "
        f"épocas rodadas `{ckpt['epochs_run']}`",
        "",
        "## Placar principal — âncoras oficiais `T2:embryo:val_interp` (média ± dp; 0–100)",
        "",
        "| Braço | Total | Mudança de expressão (25%) | Distribuição de estados (25%) | Forma e escala (25%) | Organização local (25%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        s = results["arms"][arm]
        b = s["blocks"]
        lines.append(
            f"| `{arm}` | {s['total_mean']:.2f} ± {s['total_sd']:.2f} | "
            f"{b['expression_change']['mean']:.2f} ± {b['expression_change']['sd']:.2f} | "
            f"{b['state_distribution']['mean']:.2f} ± {b['state_distribution']['sd']:.2f} | "
            f"{b['shape_scale']['mean']:.2f} ± {b['shape_scale']['sd']:.2f} | "
            f"{b['local_organization']['mean']:.2f} ± {b['local_organization']['sd']:.2f} |"
        )

    lines.extend([
        "",
        "## Placar secundário — piso/teto locais (`B0_copy` e `C_ceiling`; média ± dp; 0–100)",
        "",
        "| Braço | Total | Mudança de expressão (25%) | Distribuição de estados (25%) | Forma e escala (25%) | Organização local (25%) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for arm in ARMS:
        s = results["arms_local"][arm]
        b = s["blocks"]
        lines.append(
            f"| `{arm}` | {s['total_mean']:.2f} ± {s['total_sd']:.2f} | "
            f"{b['expression_change']['mean']:.2f} ± {b['expression_change']['sd']:.2f} | "
            f"{b['state_distribution']['mean']:.2f} ± {b['state_distribution']['sd']:.2f} | "
            f"{b['shape_scale']['mean']:.2f} ± {b['shape_scale']['sd']:.2f} | "
            f"{b['local_organization']['mean']:.2f} ± {b['local_organization']['sd']:.2f} |"
        )

    lines.extend([
        "",
        "## Métricas brutas oficiais (média ± dp)",
        "",
        "| Braço | `de_score` | `de_direction` | `mmd_u` | `variogram` | `d2_shape` | `occupancy_dice` | `scale_log_ratio` | `neighborhood_mmd` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in ARMS:
        r = results["arms"][arm]["raw"]
        lines.append(
            f"| `{arm}` | "
            f"{r['de_score']['mean']:.4f} ± {r['de_score']['sd']:.4f} | "
            f"{r['de_direction']['mean']:.4f} ± {r['de_direction']['sd']:.4f} | "
            f"{r['mmd_u']['mean']:.5f} ± {r['mmd_u']['sd']:.5f} | "
            f"{r['variogram']['mean']:.6f} ± {r['variogram']['sd']:.6f} | "
            f"{r['d2_shape']['mean']:.5f} ± {r['d2_shape']['sd']:.5f} | "
            f"{r['occupancy_dice']['mean']:.4f} ± {r['occupancy_dice']['sd']:.4f} | "
            f"{r['scale_log_ratio']['mean']:.4f} ± {r['scale_log_ratio']['sd']:.4f} | "
            f"{r['neighborhood_mmd']['mean']:.5f} ± {r['neighborhood_mmd']['sd']:.5f} |"
        )

    extra_cols = [k for k in EXTRA_RAW_METRICS if k in results["arms"][ARMS[0]]["raw"]]
    if extra_cols:
        header = "| Braço | " + " | ".join(f"`{k}`" for k in extra_cols) + " |"
        sep = "|---|" + "|".join("---:" for _ in extra_cols) + "|"
        lines.extend(["", "## Métricas extras do `veckit` (média ± dp)", "", header, sep])
        for arm in ARMS:
            r = results["arms"][arm]["raw"]
            vals = " | ".join(f"{r[k]['mean']:.4f} ± {r[k]['sd']:.4f}" for k in extra_cols)
            lines.append(f"| `{arm}` | {vals} |")

    c1 = criteria["sanidade_ancoras"]
    c2 = criteria["interpolacao_vale_a_pena"]
    c3 = criteria["escolha_producao_e775"]
    rep = criteria["report_only"]
    lines.extend([
        "",
        "## Critérios declarados",
        "",
        f"- **Sanidade das âncoras** (`47 <= B0_copy <= 53`): **{'PASSOU' if c1['passed'] else 'FALHOU'}** "
        f"(`B0_copy = {c1['b0_total_mean']:.2f}`)",
        f"- **Interpolação vale a pena** (`max(I_state, M_model) >= B1_copy_scale + 3,0`): "
        f"**{'PASSOU' if c2['passed'] else 'FALHOU'}** "
        f"(melhor = `{c2['best_interp_arm']}` `{c2['best_interp_total_mean']:.2f}`, Δ = `{c2['delta']:+.2f}`)",
        f"- **Escolha registrada para produção E7.75:** **`{c3['winner']}`** (`{c3['winner_total_mean']:.2f}`)",
        f"- **Diagnósticos só reportados:** `M_model_g1 = {rep['m_model_g1_total_mean']:.2f}` "
        f"(vs `M_model`: `{rep['m_model_g1_vs_m_model']:+.2f}`), `C_ceiling = {rep['c_ceiling_total_mean']:.2f}`",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e675", type=Path, default=Path("data/T2/E6.75.h5ad"))
    p.add_argument("--e725", type=Path, default=Path("data/T2/E7.25.h5ad"))
    p.add_argument("--e75", type=Path, default=Path("data/T2/E7.5.h5ad"))
    p.add_argument("--e80", type=Path, default=Path("data/T2/E8.0.h5ad"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/t2/E115"))
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model-seed", type=int, default=53)
    p.add_argument("--max-embedding-cells-per-stage", type=int, default=10000)
    p.add_argument("--landmarks", type=int, default=256)
    p.add_argument("--latent-dim", type=int, default=48)
    p.add_argument("--groups", type=int, default=32)
    p.add_argument("--gamma", type=float, default=0.002)
    p.add_argument("--ridge", type=float, default=0.01)
    p.add_argument("--ae-hidden", type=int, default=256)
    p.add_argument("--ae-epochs", type=int, default=200)
    p.add_argument("--ae-layers", type=int, default=1)
    p.add_argument("--ae-noise", type=float, default=0.0)
    p.add_argument("--ae-lr", type=float, default=1e-3)
    p.add_argument("--ae-dropout", type=float, default=0.0)
    p.add_argument("--train-pairs-per-transition", type=int, default=8)
    p.add_argument("--val-pairs-per-transition", type=int, default=2)
    p.add_argument("--train-pair-cells", type=int, default=1024)
    p.add_argument("--val-pair-cells", type=int, default=256)
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--n-out", type=int, default=1167)
    p.add_argument("--target-cells", type=int, default=1167)
    p.add_argument("--ref-cells", type=int, default=1330)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--quick", action="store_true", help="Modo rápido para teste (tamanhos pequenos, 1 réplica, poucas épocas)")
    args = p.parse_args()

    rep_seeds = REPLICATE_SEEDS
    if args.quick:
        rep_seeds = (42,)
        args.max_embedding_cells_per_stage = 1000
        args.ae_epochs = 5
        args.train_pairs_per_transition = 2
        args.val_pairs_per_transition = 1
        args.train_pair_cells = 256
        args.val_pair_cells = 128
        args.epochs = 10
        args.patience = 5
        args.n_out = 600
        args.target_cells = 600
        args.ref_cells = 600

    train_stages = build_embryo_train_stages(args.e675, args.e725, args.e80)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else args.device if args.device != "auto" else "cpu"
    )
    t_start = time.time()
    timings: dict[str, float] = {}
    log = lambda msg: print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    config_payload = vars(args) | {
        "replicate_seeds": list(rep_seeds),
        "arms": list(ARMS),
        "alpha": ALPHA_INTERP,
        "beta": 0.0,
        "architecture": "small",
        "panel_genes": EMBRYO_PANEL_GENES,
        "panel_min_cells": EMBRYO_MIN_CELLS,
        "panel_max_cells": EMBRYO_MAX_CELLS,
        "train_stages": [
            {"name": s["name"], "stage": s["stage"], "path": str(s["path"])} for s in train_stages
        ],
    }
    (args.output_dir / "config.json").write_text(json.dumps(config_payload, indent=2, default=str) + "\n")

    # 1. Leitura dos 3 estágios de treino + checagem de genes de E7.5 (sem carregar X de E7.5)
    t0 = time.time()
    adata_e75_ro = ad.read_h5ad(args.e75, backed="r")
    try:
        genes_e75 = adata_e75_ro.var_names.to_numpy(dtype=str)
    finally:
        if getattr(adata_e75_ro, "file", None) is not None:
            adata_e75_ro.file.close()
        del adata_e75_ro

    genes: np.ndarray | None = None
    discarded_by_stage: dict[str, list[str]] = {}
    x_tr_list: list[np.ndarray] = []
    x_val_list: list[np.ndarray] = []
    stage_meta: list[dict[str, object]] = []
    partition_arrays: dict[str, np.ndarray] = {}

    x725_full: np.ndarray | None = None
    xyz725_full: np.ndarray | None = None
    ct725_full: np.ndarray | None = None
    x80_full: np.ndarray | None = None
    xyz80_full: np.ndarray | None = None

    for st in train_stages:
        x_st, xyz_st, ct_st, genes_st = _load_t2_stage(Path(st["path"]))
        if genes is None:
            genes = genes_st
            if len(genes) != EMBRYO_PANEL_GENES:
                raise ValueError(f"Esperados {EMBRYO_PANEL_GENES} genes em {st['name']}; recebido {len(genes)}")
            discarded: list[str] = []
        else:
            x_st, discarded = select_panel_genes(x_st, genes_st, genes)
        discarded_by_stage[str(st["name"])] = discarded

        tr_idx, val_idx = split_train_val(len(x_st), seed=args.split_seed, train_frac=0.9)
        rms_st = compute_rms(xyz_st)
        key_prefix = str(st["name"]).lower().replace(".", "")
        partition_arrays[f"{key_prefix}_train"] = tr_idx
        partition_arrays[f"{key_prefix}_val"] = val_idx

        x_tr_list.append(x_st[tr_idx])
        x_val_list.append(x_st[val_idx])
        stage_meta.append({
            "name": st["name"],
            "stage": st["stage"],
            "path": str(st["path"]),
            "n_total": int(len(x_st)),
            "n_train": int(len(tr_idx)),
            "n_val": int(len(val_idx)),
            "rms": rms_st,
            "discarded_genes": discarded,
        })
        if st["name"] == "E7.25":
            x725_full, xyz725_full, ct725_full = x_st, xyz_st, ct_st
        elif st["name"] == "E8.0":
            x80_full, xyz80_full = x_st, xyz_st
            del ct_st
        else:
            del x_st, xyz_st, ct_st

    assert genes is not None
    assert x725_full is not None and xyz725_full is not None and ct725_full is not None
    assert x80_full is not None and xyz80_full is not None
    if not set(genes).issubset(set(genes_e75)):
        raise ValueError("E7.5 não contém todos os 498 genes do painel")
    genes_sha = hashlib.sha256("\n".join(genes).encode()).hexdigest()
    timings["load_and_split_s"] = round(time.time() - t0, 2)
    log(
        "estágios de treino carregados (90/10, 498 genes): "
        + ", ".join(f"{m['name']}({m['n_train']}/{m['n_val']})" for m in stage_meta)
    )

    # 2. Normalização por gene (média/desvio): apenas células de treino de E6.75, E7.25 e E8.0
    t0 = time.time()
    stacked_tr = np.concatenate(x_tr_list, axis=0)
    mean = stacked_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = (stacked_tr.std(axis=0, dtype=np.float64) + 1e-4).astype(np.float32)
    del stacked_tr
    normalize = lambda arr: ((arr - mean) / scale).astype(np.float32)

    # Autoencoder + decoder Ridge (até 10.000 células de treino por estágio)
    rng_emb = np.random.default_rng(args.seed)
    emb_indices = [
        np.sort(rng_emb.choice(len(x_tr), min(args.max_embedding_cells_per_stage, len(x_tr)), replace=False))
        for x_tr in x_tr_list
    ]
    encoder = build_encoder(
        "autoencoder", args.landmarks, args.latent_dim, args.gamma, args.ridge, args.seed,
        hidden=args.ae_hidden, epochs=args.ae_epochs, layers=args.ae_layers,
        noise=args.ae_noise, lr=args.ae_lr, dropout=args.ae_dropout,
    )
    emb_input = np.concatenate([normalize(x_tr[idx]) for x_tr, idx in zip(x_tr_list, emb_indices)], axis=0)
    encoder.fit_embedding(emb_input)
    del emb_input

    z_tr_list = [encoder.transform(normalize(x_tr)) for x_tr in x_tr_list]
    z_val_list = [encoder.transform(normalize(x_val)) for x_val in x_val_list]
    encoder.fit_decoder(z_tr_list, x_tr_list)
    timings["autoencoder_s"] = round(time.time() - t0, 2)
    emb_total = sum(len(idx) for idx in emb_indices)
    log(f"autoencoder e decoder ajustados em {emb_total} células ({timings['autoencoder_s']:.1f}s)")

    # K-means (K=32, seed 42) nas mesmas células de embedding
    t0 = time.time()
    z_kmeans = np.concatenate([z_tr[idx] for z_tr, idx in zip(z_tr_list, emb_indices)], axis=0)
    clusterer = MiniBatchKMeans(
        n_clusters=args.groups, random_state=args.seed, n_init=5, batch_size=512
    ).fit(z_kmeans)
    del z_kmeans
    timings["kmeans_s"] = round(time.time() - t0, 2)

    # 3. Transformer (small, 2 transições: E6.75→E7.25 e E7.25→E8.0)
    t0 = time.time()
    pair_replacement_log = {
        "train": {
            str(m["name"]): bool(int(m["n_train"]) < args.train_pair_cells) for m in stage_meta
        },
        "val": {
            str(m["name"]): bool(int(m["n_val"]) < args.val_pair_cells) for m in stage_meta
        },
    }
    if any(pair_replacement_log["train"].values()) or any(pair_replacement_log["val"].values()):
        log(f"reposição ativada na montagem de pares: {pair_replacement_log}")

    pairs_train, pairs_val = build_temporal_transitions(
        z_tr_list,
        z_val_list,
        clusterer,
        train_pairs_per_transition=args.train_pairs_per_transition,
        val_pairs_per_transition=args.val_pairs_per_transition,
        train_pair_cells=args.train_pair_cells,
        val_pair_cells=args.val_pair_cells,
        expected_stages=3,
        allow_replace=True,
    )
    fit_args = SimpleNamespace(
        model_seed=args.model_seed,
        latent_dim=args.latent_dim,
        groups=args.groups,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        patience=args.patience,
        output_dir=args.output_dir,
    )
    model, ckpt_info = fit_multi(pairs_train, pairs_val, fit_args, device)
    history = json.loads((args.output_dir / "small_history.json").read_text())
    timings["transformer_s"] = round(time.time() - t0, 2)
    log(
        f"transformer treinado ({len(pairs_train)} pares treino, {len(pairs_val)} val): "
        f"{ckpt_info} ({timings['transformer_s']:.1f}s)"
    )

    # 4. Escala interpolada s_interp = (rms(E8.0) / rms(E7.25)) ** a
    rms_e675 = float(stage_meta[0]["rms"])
    rms_e725 = float(stage_meta[1]["rms"])
    rms_e80 = float(stage_meta[2]["rms"])
    s_interp = compute_interpolated_scale(rms_e725, rms_e80, ALPHA_INTERP)
    log(
        f"escala interpolada: rms_e725={rms_e725:.4f}, rms_e80={rms_e80:.4f}, "
        f"a={ALPHA_INTERP:.6f}, s_interp={s_interp:.6f}"
    )

    # 5a. Referência oficial do placar: 1.330 células (10%) de E7.25 (seed 0)
    rng_ref = np.random.default_rng(args.split_seed)
    ref_idx = np.sort(rng_ref.choice(len(x725_full), min(args.ref_cells, len(x725_full)), replace=False))
    partition_arrays["e725_ref"] = ref_idx
    ref_path = args.output_dir / "reference.h5ad"
    _save_t2_h5ad(
        ref_path, x725_full[ref_idx], xyz725_full[ref_idx], genes,
        [f"E725_ref_{i}" for i in range(len(ref_idx))],
        obs={"celltype": ct725_full[ref_idx]},
        uns={"experiment": "E115", "role": "reference", "stage": "E7.25_10pct", "seed": args.split_seed},
        validate=False,
    )

    # 6a. Estados inteiros de E7.25 e E8.0 para I_state + geração dos braços sem E7.5
    t0 = time.time()
    z725_full = encoder.transform(normalize(x725_full))
    z80_full = encoder.transform(normalize(x80_full))
    state725_full, _, labels725_full = group_state(z725_full, clusterer)
    state80_full, _, _ = group_state(z80_full, clusterer)
    state_interp = interpolate_group_state(state725_full, state80_full, ALPHA_INTERP)
    sup725_tr = group_support_of(x_tr_list[1], clusterer.predict(z_tr_list[1]), args.groups)

    pred_dir = args.output_dir / "predictions"
    pred_paths: dict[str, dict[int, Path]] = {arm: {} for arm in ARMS}
    contracts: dict[str, dict[str, object]] = {}
    generation_infos: dict[str, dict[str, object]] = {
        "i_state": {},
        "m_model": {},
        "m_model_g1": {},
        "mix_cells": {},
    }

    for rep_seed in rep_seeds:
        # B0_copy & B1_copy_scale
        b0_idx = np.sort(np.random.default_rng(rep_seed).choice(len(x725_full), args.n_out, replace=False))
        x_b0 = x725_full[b0_idx]
        xyz_b0 = xyz725_full[b0_idx]
        xyz_b1 = inherit_positions(xyz_b0, np.arange(len(xyz_b0)), scale=s_interp)
        for arm, xyz_arm in (("B0_copy", xyz_b0), ("B1_copy_scale", xyz_b1)):
            p_out = pred_dir / f"{arm}_seed{rep_seed}.h5ad"
            pred_paths[arm][rep_seed] = p_out
            contracts[f"{arm}_seed{rep_seed}"] = _save_t2_h5ad(
                p_out, x_b0, xyz_arm, genes,
                [f"{arm}_{rep_seed}_{i}" for i in range(args.n_out)],
                uns={"experiment": "E115", "arm": arm, "seed": rep_seed},
                min_cells=EMBRYO_MIN_CELLS, max_cells=EMBRYO_MAX_CELLS,
            )

        # I_state (interpolação de estado, sem Transformer, xyz herdado * s_interp)
        x_i, g_i, info_i, sel_i = generate_from_state(
            state_interp, encoder, normalize, clusterer, x725_full, sup725_tr,
            args.n_out, rep_seed, beta=0.0, groups=args.groups,
            src_latent=z725_full, input_state=state725_full, labels=labels725_full,
        )
        generation_infos["i_state"][str(rep_seed)] = info_i
        xyz_i = inherit_positions(xyz725_full, sel_i, scale=s_interp)
        p_out = pred_dir / f"I_state_seed{rep_seed}.h5ad"
        pred_paths["I_state"][rep_seed] = p_out
        contracts[f"I_state_seed{rep_seed}"] = _save_t2_h5ad(
            p_out, x_i, xyz_i, genes,
            [f"I_state_{rep_seed}_{i}" for i in range(args.n_out)],
            obs={"group_id": g_i.astype(str)},
            uns={"experiment": "E115", "arm": "I_state", "seed": rep_seed, "alpha": ALPHA_INTERP, "scale": s_interp},
            min_cells=EMBRYO_MIN_CELLS, max_cells=EMBRYO_MAX_CELLS,
        )

        # M_model (Transformer gamma = a = 1/3, xyz herdado * s_interp)
        x_m, g_m, info_m, sel_m = rollout_step(
            model, encoder, normalize, clusterer, x725_full, sup725_tr,
            args.n_out, rep_seed, ALPHA_INTERP, 0.0, args.groups, device, return_selected=True,
        )
        generation_infos["m_model"][str(rep_seed)] = info_m
        xyz_m = inherit_positions(xyz725_full, sel_m, scale=s_interp)
        p_out = pred_dir / f"M_model_seed{rep_seed}.h5ad"
        pred_paths["M_model"][rep_seed] = p_out
        contracts[f"M_model_seed{rep_seed}"] = _save_t2_h5ad(
            p_out, x_m, xyz_m, genes,
            [f"M_model_{rep_seed}_{i}" for i in range(args.n_out)],
            obs={"group_id": g_m.astype(str)},
            uns={"experiment": "E115", "arm": "M_model", "seed": rep_seed, "gamma": ALPHA_INTERP, "scale": s_interp},
            min_cells=EMBRYO_MIN_CELLS, max_cells=EMBRYO_MAX_CELLS,
        )

        # M_model_g1 (Transformer gamma = 1, xyz herdado * s_interp; diagnóstico)
        x_mg1, g_mg1, info_mg1, sel_mg1 = rollout_step(
            model, encoder, normalize, clusterer, x725_full, sup725_tr,
            args.n_out, rep_seed, 1.0, 0.0, args.groups, device, return_selected=True,
        )
        generation_infos["m_model_g1"][str(rep_seed)] = info_mg1
        xyz_mg1 = inherit_positions(xyz725_full, sel_mg1, scale=s_interp)
        p_out = pred_dir / f"M_model_g1_seed{rep_seed}.h5ad"
        pred_paths["M_model_g1"][rep_seed] = p_out
        contracts[f"M_model_g1_seed{rep_seed}"] = _save_t2_h5ad(
            p_out, x_mg1, xyz_mg1, genes,
            [f"M_model_g1_{rep_seed}_{i}" for i in range(args.n_out)],
            obs={"group_id": g_mg1.astype(str)},
            uns={"experiment": "E115", "arm": "M_model_g1", "seed": rep_seed, "gamma": 1.0, "scale": s_interp},
            min_cells=EMBRYO_MIN_CELLS, max_cells=EMBRYO_MAX_CELLS,
        )

        # MIX_cells (mistura de células reais E7.25 + E8.0 com canonicalização separada)
        x_mix, xyz_mix, info_mix = mix_cells_prediction(
            x725_full, xyz725_full, x80_full, xyz80_full,
            args.n_out, ALPHA_INTERP, target_rms=s_interp * rms_e725, seed=rep_seed,
        )
        generation_infos["mix_cells"][str(rep_seed)] = info_mix
        p_out = pred_dir / f"MIX_cells_seed{rep_seed}.h5ad"
        pred_paths["MIX_cells"][rep_seed] = p_out
        contracts[f"MIX_cells_seed{rep_seed}"] = _save_t2_h5ad(
            p_out, x_mix, xyz_mix, genes,
            [f"MIX_cells_{rep_seed}_{i}" for i in range(args.n_out)],
            uns={"experiment": "E115", "arm": "MIX_cells", "seed": rep_seed, "alpha": ALPHA_INTERP, "target_rms": s_interp * rms_e725},
            min_cells=EMBRYO_MIN_CELLS, max_cells=EMBRYO_MAX_CELLS,
        )

    del (
        x_tr_list, x_val_list, z_tr_list, z_val_list,
        x725_full, xyz725_full, ct725_full, z725_full,
        x80_full, xyz80_full, z80_full,
    )

    # 5b & 6b. Carrega E7.5 SOMENTE agora para alvo, C_ceiling disjunto e diagnóstico s_oracle
    x75, xyz75, ct75, genes75 = _load_t2_stage(args.e75)
    x75, discarded_75 = select_panel_genes(x75, genes75, genes)
    discarded_by_stage["E7.5"] = discarded_75

    rms_e75_diag = compute_rms(xyz75)
    s_oracle_diag = float(rms_e75_diag / rms_e725)
    scale_interp_info = {
        "rms_e675": rms_e675,
        "rms_e725": rms_e725,
        "rms_e80": rms_e80,
        "alpha": ALPHA_INTERP,
        "s_interp": s_interp,
        "rms_e75_diag": rms_e75_diag,
        "s_oracle_diag": s_oracle_diag,
    }
    log(f"diagnóstico E7.5 (nunca usado): rms={rms_e75_diag:.4f}, s_oracle={s_oracle_diag:.6f}")

    rng_tgt = np.random.default_rng(args.split_seed)
    tgt_idx = np.sort(rng_tgt.choice(len(x75), args.target_cells, replace=False))
    tgt_mask = np.zeros(len(x75), dtype=bool)
    tgt_mask[tgt_idx] = True
    ceil_pool_idx = np.flatnonzero(~tgt_mask)
    partition_arrays["e75_target"] = tgt_idx
    partition_arrays["e75_ceiling_pool"] = ceil_pool_idx
    np.savez(args.output_dir / "partitions.npz", **partition_arrays)

    target_path = args.output_dir / "target.h5ad"
    _save_t2_h5ad(
        target_path, x75[tgt_idx], xyz75[tgt_idx], genes,
        [f"E75_target_{i}" for i in range(len(tgt_idx))],
        obs={"celltype": ct75[tgt_idx]},
        uns={"experiment": "E115", "role": "target", "stage": "E7.5_10pct", "seed": args.split_seed},
        validate=False,
    )

    for rep_seed in rep_seeds:
        c_pick = np.sort(np.random.default_rng(rep_seed).choice(ceil_pool_idx, args.n_out, replace=False))
        p_out = pred_dir / f"C_ceiling_seed{rep_seed}.h5ad"
        pred_paths["C_ceiling"][rep_seed] = p_out
        contracts[f"C_ceiling_seed{rep_seed}"] = _save_t2_h5ad(
            p_out, x75[c_pick], xyz75[c_pick], genes,
            [f"C_ceiling_{rep_seed}_{i}" for i in range(args.n_out)],
            uns={"experiment": "E115", "arm": "C_ceiling", "seed": rep_seed},
            min_cells=EMBRYO_MIN_CELLS, max_cells=EMBRYO_MAX_CELLS,
        )
    del x75, xyz75, ct75
    timings["generation_s"] = round(time.time() - t0, 2)
    log(f"geração e contratos concluídos ({timings['generation_s']:.1f}s)")

    # 7. Placar via veckit.score("T2", ..., setting="embryo", seed=0)
    t0 = time.time()
    raw_by_arm: dict[str, dict[int, dict[str, float]]] = {arm: {} for arm in ARMS}
    printed_keys = False
    for arm in ARMS:
        for rep_seed in rep_seeds:
            res = veckit.score(
                "T2",
                input=pred_paths[arm][rep_seed],
                target=target_path,
                reference=ref_path,
                setting="embryo",
                seed=0,
            )
            if not printed_keys:
                log(f"chaves veckit.score('T2', setting='embryo'): {sorted(res['metrics'].keys())}")
                printed_keys = True
            raw_by_arm[arm][rep_seed] = res["metrics"]
    timings["scoring_s"] = round(time.time() - t0, 2)
    timings["total_s"] = round(time.time() - t_start, 2)

    official_arm_summaries, official_replicates_out = _summarize_all_arms(
        raw_by_arm, rep_seeds, OFFICIAL_VAL_INTERP_FLOOR, OFFICIAL_VAL_INTERP_CEILING, arms=ARMS,
    )
    local_floor_means, local_ceiling_means = compute_floor_ceiling(
        [raw_by_arm["B0_copy"][s] for s in rep_seeds],
        [raw_by_arm["C_ceiling"][s] for s in rep_seeds],
    )
    local_arm_summaries, local_replicates_out = _summarize_all_arms(
        raw_by_arm, rep_seeds, local_floor_means, local_ceiling_means, arms=ARMS,
    )
    criteria = evaluate_e115_criteria(official_arm_summaries)

    results = {
        "experiment": "E115",
        "task": "T2_embryo_interp",
        "quick": bool(args.quick),
        "caveat": (
            "validação honesta de interpolação E7.25 → E7.5 (← E8.0) no painel de 498 genes; "
            "E7.5 nunca entra no treino, normalização, encoder, K-means ou escala"
        ),
        "genes_count": int(len(genes)),
        "genes_sha256": genes_sha,
        "discarded_genes_by_stage": discarded_by_stage,
        "train_stages": stage_meta,
        "pair_replacement": pair_replacement_log,
        "embedding_cells": int(emb_total),
        "scale_interpolation": scale_interp_info,
        "official_anchors": {
            "panel": "T2:embryo:val_interp",
            "floor": OFFICIAL_VAL_INTERP_FLOOR,
            "ceiling": OFFICIAL_VAL_INTERP_CEILING,
        },
        "local_floor_means": local_floor_means,
        "local_ceiling_means": local_ceiling_means,
        "arms": official_arm_summaries,
        "arms_local": local_arm_summaries,
        "replicates": official_replicates_out,
        "replicates_local": local_replicates_out,
        "criteria": criteria,
        "training": {
            "checkpoint": ckpt_info,
            "history_summary": {
                "epochs_run": len(history),
                "first_epoch": history[0],
                "best_epoch": history[int(ckpt_info["epoch"])],
                "last_epoch": history[-1],
            },
        },
        "generation_infos": generation_infos,
        "contracts": contracts,
        "timings_s": timings,
    }
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=2, default=str) + "\n")
    summary_md = _format_summary_md(results)
    (args.output_dir / "summary.md").write_text(summary_md)
    log("resumo:\n" + summary_md)


if __name__ == "__main__":
    main()
