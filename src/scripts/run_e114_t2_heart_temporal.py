"""E114 — Task 2 coração: validação temporal honesta (E8.25…E9.5 → E10.5) com âncoras oficiais.

Treina exclusivamente nos estágios E8.25, E8.5, E8.75 e E9.5 (3 transições) e avalia a
extrapolação de 1 dia (E9.5 → E10.5) contra as âncoras oficiais de `T2:heart:val_extrap`.

    uv run --no-sync python -m src.scripts.run_e114_t2_heart_temporal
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
from src.scripts.run_e075_rollout_e125 import fit_multi, group_support_of, rollout_step
from src.scripts.run_e113_t2_heart_v0 import (
    RAW_METRIC_SPECS,
    TASK2_BLOCKS,
    _build_pairs,
    _load_t2_stage,
    _save_t2_h5ad,
    compute_floor_ceiling,
    compute_rms,
    inherit_positions,
    score_replicate_skills,
    summarize_arm_replicates,
)

ARMS = ("B0_copy", "B1_copy_sfit", "M_g1_s1", "M_g1_sfit", "M_g2_sfit", "C_ceiling")
REPLICATE_SEEDS = (42, 43, 44)

# Âncoras oficiais do quadro T2:heart:val_extrap (docs/E114_T2_HEART_TEMPORAL.md).
OFFICIAL_VAL_EXTRAP_FLOOR: dict[str, float] = {
    "de_score": 0.0,
    "de_direction": 0.0,
    "mmd_u": 0.02455,
    "variogram": 0.031712,
    "d2_shape": 0.00933,
    "occupancy_dice": 0.7747,
    "scale_log_ratio": 0.268,
    "neighborhood_mmd": 0.07184,
}
OFFICIAL_VAL_EXTRAP_CEILING: dict[str, float] = {
    "de_score": 0.942,
    "de_direction": 0.9915,
    "mmd_u": 0.00011,
    "variogram": 0.000696,
    "d2_shape": 0.00342,
    "occupancy_dice": 0.9465,
    "scale_log_ratio": 0.0074,
    "neighborhood_mmd": 0.0004,
}

EXTRA_RAW_METRICS = (
    "count_log_ratio",
    "energy_distance",
    "sliced_wasserstein",
    "size_fidelity",
    "scale_ratio",
    "pb_rel_err",
    "library_size_ratio",
    "variance_ratio",
    "composition_JSD",
    "pseudobulk_pearson",
    "morans_I_agreement",
)


def build_train_stages(
    e825_path: Path = Path("data/T2/E8.25_late.h5ad"),
    e85_path: Path = Path("data/T2/E8.5.h5ad"),
    e875_path: Path = Path("data/T2/E8.75.h5ad"),
    e95_path: Path = Path("data/T2/E9.5.h5ad"),
) -> tuple[dict[str, object], ...]:
    """Monta os 4 estágios ordenados de treino (E8.25..E9.5), garantindo que E10.5 nunca entre."""
    stages = (
        {"name": "E8.25", "stage": 8.25, "path": Path(e825_path)},
        {"name": "E8.5", "stage": 8.5, "path": Path(e85_path)},
        {"name": "E8.75", "stage": 8.75, "path": Path(e875_path)},
        {"name": "E9.5", "stage": 9.5, "path": Path(e95_path)},
    )
    for item in stages:
        name = str(item["name"]).lower()
        path_str = str(item["path"]).lower()
        if (
            "10.5" in name
            or "105" in name
            or "e10.5" in path_str
            or "e105" in path_str
            or float(item["stage"]) >= 10.0
        ):
            raise ValueError(f"E10.5 não pode entrar nos estágios de treino: {item}")
    return stages


def split_train_val(
    n_obs: int,
    seed: int = 0,
    train_frac: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """Particiona [0, n_obs) em treino / validação disjuntos (índices ordenados)."""
    if n_obs <= 1:
        raise ValueError("n_obs deve ser >= 2")
    perm = np.random.default_rng(seed).permutation(n_obs)
    n_train = int(round(n_obs * train_frac))
    if n_train <= 0 or n_train >= n_obs:
        raise ValueError(f"train_frac={train_frac} inválida para n_obs={n_obs}")
    return np.sort(perm[:n_train]), np.sort(perm[n_train:])


def fit_log_rms_scale(
    stages: Sequence[float],
    rms_values: Sequence[float],
    dt: float = 1.0,
) -> dict[str, float]:
    """Regressão linear de log(rms) contra o estágio; s_fit = exp(inclinação * dt)."""
    x = np.asarray(stages, dtype=np.float64)
    y_rms = np.asarray(rms_values, dtype=np.float64)
    if x.ndim != 1 or y_rms.ndim != 1 or len(x) != len(y_rms) or len(x) < 2:
        raise ValueError("stages e rms_values devem ser vetores 1D com mesmo comprimento >= 2")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y_rms)) or np.any(y_rms <= 0):
        raise ValueError("stages finitos e rms_values > 0 finitos são obrigatórios")
    if float(np.ptp(x)) == 0.0:
        raise ValueError("stages não pode ser constante")

    y = np.log(y_rms)
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    dx = x - x_mean
    slope = float(np.sum(dx * (y - y_mean)) / np.sum(dx * dx))
    intercept = float(y_mean - slope * x_mean)
    s_fit = float(np.exp(slope * float(dt)))
    return {"slope": slope, "intercept": intercept, "s_fit": s_fit}


def build_temporal_transitions(
    z_tr_by_stage: Sequence[np.ndarray],
    z_val_by_stage: Sequence[np.ndarray],
    clusterer: MiniBatchKMeans,
    train_pairs_per_transition: int = 8,
    val_pairs_per_transition: int = 2,
    train_pair_cells: int = 1024,
    val_pair_cells: int = 256,
    train_base_seed: int = 1000,
    val_base_seed: int = 3000,
    expected_stages: int | None = 4,
    allow_replace: bool = False,
) -> tuple[list[tuple[np.ndarray, dict[str, np.ndarray]]], list[tuple[np.ndarray, dict[str, np.ndarray]]]]:
    """Constrói pares de treino e validação para transições consecutivas entre estágios."""
    if len(z_tr_by_stage) != len(z_val_by_stage):
        raise ValueError(
            f"Mesmo número de estágios esperado; recebido {len(z_tr_by_stage)} / {len(z_val_by_stage)}"
        )
    if expected_stages is not None and len(z_tr_by_stage) != expected_stages:
        raise ValueError(
            f"Esperados {expected_stages} estágios de treino; recebido {len(z_tr_by_stage)} / {len(z_val_by_stage)}"
        )
    if len(z_tr_by_stage) < 2:
        raise ValueError(f"São necessários pelo menos 2 estágios; recebido {len(z_tr_by_stage)}")
    pairs_train: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    pairs_val: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    for t_idx in range(len(z_tr_by_stage) - 1):
        pairs_train.extend(
            _build_pairs(
                z_tr_by_stage[t_idx],
                z_tr_by_stage[t_idx + 1],
                clusterer,
                train_pairs_per_transition,
                train_pair_cells,
                base_seed=train_base_seed + 100 * t_idx,
                allow_replace=allow_replace,
            )
        )
        pairs_val.extend(
            _build_pairs(
                z_val_by_stage[t_idx],
                z_val_by_stage[t_idx + 1],
                clusterer,
                val_pairs_per_transition,
                val_pair_cells,
                base_seed=val_base_seed + 100 * t_idx,
                allow_replace=allow_replace,
            )
        )
    return pairs_train, pairs_val


def evaluate_e114_criteria(official_arm_summaries: dict[str, dict[str, object]]) -> dict[str, object]:
    """Avalia os critérios declarados em docs/E114_T2_HEART_TEMPORAL.md usando as âncoras oficiais."""
    b0 = official_arm_summaries["B0_copy"]
    b1 = official_arm_summaries["B1_copy_sfit"]
    m_g1_s1 = official_arm_summaries["M_g1_s1"]
    m_g1_sfit = official_arm_summaries["M_g1_sfit"]
    m_g2_sfit = official_arm_summaries["M_g2_sfit"]

    b0_total = float(b0["total_mean"])
    c1_pass = bool(47.0 <= b0_total <= 53.0)

    m1_total = float(m_g1_sfit["total_mean"])
    b1_total = float(b1["total_mean"])
    c2_delta = m1_total - b1_total
    c2_pass = bool(c2_delta >= 2.0)

    return {
        "sanidade_ancoras": {
            "passed": c1_pass,
            "rule": "47.0 <= B0_copy.total_mean <= 53.0 (âncoras oficiais)",
            "b0_total_mean": b0_total,
        },
        "modelo_agrega_sobre_copiar_no_tempo": {
            "passed": c2_pass,
            "rule": "M_g1_sfit.total_mean >= B1_copy_sfit.total_mean + 2.0 (âncoras oficiais)",
            "m_g1_sfit_total_mean": m1_total,
            "b1_copy_sfit_total_mean": b1_total,
            "delta": float(c2_delta),
        },
        "report_only": {
            "m_g2_sfit_total_mean": float(m_g2_sfit["total_mean"]),
            "m_g2_vs_m_g1_sfit": float(m_g2_sfit["total_mean"] - m1_total),
            "m_g1_s1_total_mean": float(m_g1_s1["total_mean"]),
            "m_g1_sfit_vs_s1": float(m1_total - m_g1_s1["total_mean"]),
        },
        "all_passed": bool(c1_pass and c2_pass),
    }


def _summarize_all_arms(
    raw_by_arm: dict[str, dict[int, dict[str, float]]],
    rep_seeds: Sequence[int],
    floor_means: dict[str, float],
    ceiling_means: dict[str, float],
    arms: Sequence[str] = ARMS,
) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, object]]]:
    replicates_out: dict[str, dict[str, object]] = {}
    arm_summaries: dict[str, dict[str, object]] = {}
    for arm in arms:
        rep_list = []
        replicates_out[arm] = {}
        for rep_seed in rep_seeds:
            raw_m = raw_by_arm[arm][rep_seed]
            sk = score_replicate_skills(raw_m, floor_means, ceiling_means)
            entry = {"raw": raw_m, **sk}
            replicates_out[arm][str(rep_seed)] = entry
            rep_list.append(entry)
        arm_summaries[arm] = summarize_arm_replicates(rep_list)
    return arm_summaries, replicates_out


def _format_summary_md(results: dict[str, object]) -> str:
    reg = results["scale_regression"]
    criteria = results["criteria"]
    ckpt = results["training"]["checkpoint"]
    stage_rms = ", ".join(f"{s['name']} `{s['rms']:.2f}`" for s in results["train_stages"])

    lines = [
        "# E114 — Task 2 coração: validação temporal honesta (E8.25…E9.5 → E10.5)",
        "",
        f"> **Nota:** {results['caveat']}",
        "",
        f"- **RMS dos estágios de treino:** {stage_rms} (diagnóstico E10.5 = `{reg['rms_e105_diag']:.2f}`)",
        f"- **Regressão log(rms) ~ estágio:** slope = `{reg['slope']:.6f}`, intercept = `{reg['intercept']:.6f}`, "
        f"**`s_fit = {reg['s_fit']:.6f}`** (diagnóstico `s_oracle = rms(E10.5)/rms(E9.5) = {reg['s_oracle_diag']:.6f}`)",
        f"- **Checkpoint Transformer:** época `{ckpt['epoch']}`, val_loss `{ckpt['validation_loss']:.6f}`, "
        f"épocas rodadas `{ckpt['epochs_run']}`",
        "",
        "## Placar principal — âncoras oficiais `T2:heart:val_extrap` (média ± dp; 0–100)",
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
    c2 = criteria["modelo_agrega_sobre_copiar_no_tempo"]
    rep = criteria["report_only"]
    lines.extend([
        "",
        "## Critérios declarados",
        "",
        f"- **Sanidade das âncoras** (`47 <= B0_copy <= 53`): **{'PASSOU' if c1['passed'] else 'FALHOU'}** "
        f"(`B0_copy = {c1['b0_total_mean']:.2f}`)",
        f"- **Modelo agrega sobre copiar no tempo** (`M_g1_sfit >= B1_copy_sfit + 2,0`): "
        f"**{'PASSOU' if c2['passed'] else 'FALHOU'}** (Δ = `{c2['delta']:+.2f}`)",
        f"- **Diagnósticos só reportados:** `M_g2_sfit = {rep['m_g2_sfit_total_mean']:.2f}` "
        f"(vs `M_g1_sfit`: `{rep['m_g2_vs_m_g1_sfit']:+.2f}`), "
        f"`M_g1_s1 = {rep['m_g1_s1_total_mean']:.2f}` (efeito de `s_fit` vs `s1`: `{rep['m_g1_sfit_vs_s1']:+.2f}`)",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e825", type=Path, default=Path("data/T2/E8.25_late.h5ad"))
    p.add_argument("--e85", type=Path, default=Path("data/T2/E8.5.h5ad"))
    p.add_argument("--e875", type=Path, default=Path("data/T2/E8.75.h5ad"))
    p.add_argument("--e95", type=Path, default=Path("data/T2/E9.5.h5ad"))
    p.add_argument("--e105", type=Path, default=Path("data/T2/E10.5.h5ad"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/t2/E114"))
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model-seed", type=int, default=53)
    p.add_argument("--max-embedding-cells", type=int, default=40000)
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
    p.add_argument("--n-out", type=int, default=16786)
    p.add_argument("--target-cells", type=int, default=16786)
    p.add_argument("--ref-cells", type=int, default=5374)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--quick", action="store_true", help="Modo rápido para teste (tamanhos pequenos, 1 réplica, poucas épocas)")
    args = p.parse_args()

    rep_seeds = REPLICATE_SEEDS
    if args.quick:
        rep_seeds = (42,)
        args.max_embedding_cells = 4000
        args.ae_epochs = 5
        args.train_pairs_per_transition = 2
        args.val_pairs_per_transition = 1
        args.train_pair_cells = 256
        args.val_pair_cells = 128
        args.epochs = 10
        args.patience = 5
        args.n_out = 1000
        args.target_cells = 1000
        args.ref_cells = 1000

    train_stages = build_train_stages(args.e825, args.e85, args.e875, args.e95)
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
        "gammas": [1.0, 2.0],
        "beta": 0.0,
        "architecture": "small",
        "train_stages": [
            {"name": s["name"], "stage": s["stage"], "path": str(s["path"])} for s in train_stages
        ],
    }
    (args.output_dir / "config.json").write_text(json.dumps(config_payload, indent=2, default=str) + "\n")

    # 1. Leitura dos 4 estágios de treino + verificação de genes de E10.5 (sem carregar X de E10.5)
    t0 = time.time()
    adata_e105_ro = ad.read_h5ad(args.e105, backed="r")
    try:
        genes_e105 = adata_e105_ro.var_names.to_numpy(dtype=str)
    finally:
        if getattr(adata_e105_ro, "file", None) is not None:
            adata_e105_ro.file.close()
        del adata_e105_ro

    genes: np.ndarray | None = None
    x_tr_list: list[np.ndarray] = []
    x_val_list: list[np.ndarray] = []
    stage_meta: list[dict[str, object]] = []
    partition_arrays: dict[str, np.ndarray] = {}
    x95_full: np.ndarray | None = None
    xyz95_full: np.ndarray | None = None
    ct95_full: np.ndarray | None = None

    for st in train_stages:
        x_st, xyz_st, ct_st, genes_st = _load_t2_stage(Path(st["path"]))
        if genes is None:
            genes = genes_st
            if len(genes) != 500 or not np.array_equal(genes, genes_e105):
                raise ValueError("Painel de genes incompatível ou diferente de 500 genes")
        elif not np.array_equal(genes, genes_st):
            raise ValueError(f"Painel de genes incompatível em {st['name']}")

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
        })
        if st["name"] == "E9.5":
            x95_full = x_st
            xyz95_full = xyz_st
            ct95_full = ct_st
        else:
            del x_st, xyz_st, ct_st

    assert genes is not None and x95_full is not None and xyz95_full is not None and ct95_full is not None
    genes_sha = hashlib.sha256("\n".join(genes).encode()).hexdigest()
    timings["load_and_split_s"] = round(time.time() - t0, 2)
    log(
        "estágios de treino carregados (90/10): "
        + ", ".join(f"{m['name']}({m['n_train']}/{m['n_val']})" for m in stage_meta)
    )

    # 2. Normalização por gene (média/desvio): apenas células de treino dos 4 estágios
    t0 = time.time()
    stacked_tr = np.concatenate(x_tr_list, axis=0)
    mean = stacked_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = (stacked_tr.std(axis=0, dtype=np.float64) + 1e-4).astype(np.float32)
    del stacked_tr
    normalize = lambda arr: ((arr - mean) / scale).astype(np.float32)

    # 3. Autoencoder + decoder Ridge (40.000 células = 10.000 por estágio de treino)
    per_stage_emb = args.max_embedding_cells // len(train_stages)
    rng_emb = np.random.default_rng(args.seed)
    emb_indices = [
        np.sort(rng_emb.choice(len(x_tr), min(per_stage_emb, len(x_tr)), replace=False))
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

    # 4. K-means (K=32, seed 42) nas mesmas células de embedding
    t0 = time.time()
    z_kmeans = np.concatenate([z_tr[idx] for z_tr, idx in zip(z_tr_list, emb_indices)], axis=0)
    clusterer = MiniBatchKMeans(
        n_clusters=args.groups, random_state=args.seed, n_init=5, batch_size=512
    ).fit(z_kmeans)
    del z_kmeans
    timings["kmeans_s"] = round(time.time() - t0, 2)

    # 5. Transformer (small, 3 transições: E8.25→E8.5, E8.5→E8.75, E8.75→E9.5)
    t0 = time.time()
    pairs_train, pairs_val = build_temporal_transitions(
        z_tr_list,
        z_val_list,
        clusterer,
        train_pairs_per_transition=args.train_pairs_per_transition,
        val_pairs_per_transition=args.val_pairs_per_transition,
        train_pair_cells=args.train_pair_cells,
        val_pair_cells=args.val_pair_cells,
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

    # 7. Escala extrapolada s_fit (regressão linear de log(rms) nos 4 estágios de treino)
    scale_reg = fit_log_rms_scale(
        [float(m["stage"]) for m in stage_meta],
        [float(m["rms"]) for m in stage_meta],
        dt=1.0,
    )
    s_fit = scale_reg["s_fit"]
    log(
        f"regressão escala (treino): slope={scale_reg['slope']:.6f}, "
        f"intercept={scale_reg['intercept']:.6f}, s_fit={s_fit:.6f}"
    )

    # 6a. Referência oficial do placar: 5.374 células (10%) de E9.5 (seed 0)
    rng_ref = np.random.default_rng(args.split_seed)
    ref_idx = np.sort(rng_ref.choice(len(x95_full), min(args.ref_cells, len(x95_full)), replace=False))
    partition_arrays["e95_ref"] = ref_idx
    ref_path = args.output_dir / "reference.h5ad"
    _save_t2_h5ad(
        ref_path, x95_full[ref_idx], xyz95_full[ref_idx], genes,
        [f"E95_ref_{i}" for i in range(len(ref_idx))],
        obs={"celltype": ct95_full[ref_idx]},
        uns={"experiment": "E114", "role": "reference", "stage": "E9.5_10pct", "seed": args.split_seed},
        validate=False,
    )

    # 8 & 9a. Geração a partir de E9.5 inteiro (B0_copy, B1_copy_sfit, M_g1_s1, M_g1_sfit, M_g2_sfit)
    t0 = time.time()
    sup95_tr = group_support_of(x_tr_list[3], clusterer.predict(z_tr_list[3]), args.groups)
    pred_dir = args.output_dir / "predictions"
    pred_paths: dict[str, dict[int, Path]] = {arm: {} for arm in ARMS}
    contracts: dict[str, dict[str, object]] = {}
    rollout_infos: dict[str, dict[str, object]] = {"g1": {}, "g2": {}}

    for rep_seed in rep_seeds:
        b0_idx = np.sort(np.random.default_rng(rep_seed).choice(len(x95_full), args.n_out, replace=False))
        x_b0 = x95_full[b0_idx]
        xyz_b0 = xyz95_full[b0_idx]
        xyz_b1 = inherit_positions(xyz_b0, np.arange(len(xyz_b0)), scale=s_fit)

        for arm, x_arm, xyz_arm in (
            ("B0_copy", x_b0, xyz_b0),
            ("B1_copy_sfit", x_b0, xyz_b1),
        ):
            p_out = pred_dir / f"{arm}_seed{rep_seed}.h5ad"
            pred_paths[arm][rep_seed] = p_out
            contracts[f"{arm}_seed{rep_seed}"] = _save_t2_h5ad(
                p_out, x_arm, xyz_arm, genes,
                [f"{arm}_{rep_seed}_{i}" for i in range(args.n_out)],
                uns={"experiment": "E114", "arm": arm, "seed": rep_seed},
            )

        # γ = 1 (M_g1_s1 e M_g1_sfit)
        x_m1, g_m1, info_g1, sel_g1 = rollout_step(
            model, encoder, normalize, clusterer, x95_full, sup95_tr,
            args.n_out, rep_seed, 1.0, 0.0, args.groups, device, return_selected=True,
        )
        rollout_infos["g1"][str(rep_seed)] = info_g1
        for arm, sc in (("M_g1_s1", 1.0), ("M_g1_sfit", s_fit)):
            xyz_arm = inherit_positions(xyz95_full, sel_g1, scale=sc)
            p_out = pred_dir / f"{arm}_seed{rep_seed}.h5ad"
            pred_paths[arm][rep_seed] = p_out
            contracts[f"{arm}_seed{rep_seed}"] = _save_t2_h5ad(
                p_out, x_m1, xyz_arm, genes,
                [f"{arm}_{rep_seed}_{i}" for i in range(args.n_out)],
                obs={"group_id": g_m1.astype(str)},
                uns={"experiment": "E114", "arm": arm, "seed": rep_seed, "gamma": 1.0, "scale": sc},
            )

        # γ = 2 (M_g2_sfit)
        x_m2, g_m2, info_g2, sel_g2 = rollout_step(
            model, encoder, normalize, clusterer, x95_full, sup95_tr,
            args.n_out, rep_seed, 2.0, 0.0, args.groups, device, return_selected=True,
        )
        rollout_infos["g2"][str(rep_seed)] = info_g2
        xyz_m2 = inherit_positions(xyz95_full, sel_g2, scale=s_fit)
        p_out = pred_dir / f"M_g2_sfit_seed{rep_seed}.h5ad"
        pred_paths["M_g2_sfit"][rep_seed] = p_out
        contracts[f"M_g2_sfit_seed{rep_seed}"] = _save_t2_h5ad(
            p_out, x_m2, xyz_m2, genes,
            [f"M_g2_sfit_{rep_seed}_{i}" for i in range(args.n_out)],
            obs={"group_id": g_m2.astype(str)},
            uns={"experiment": "E114", "arm": "M_g2_sfit", "seed": rep_seed, "gamma": 2.0, "scale": s_fit},
        )

    del x_tr_list, x_val_list, z_tr_list, z_val_list, x95_full, xyz95_full, ct95_full

    # 6b & 9b. Carrega E10.5 SOMENTE agora para alvo, C_ceiling disjunto e diagnóstico s_oracle
    x105, xyz105, ct105, _ = _load_t2_stage(args.e105)
    rms_e105_diag = compute_rms(xyz105)
    rms_e95 = float(stage_meta[3]["rms"])
    s_oracle_diag = float(rms_e105_diag / rms_e95)
    scale_reg["rms_e105_diag"] = rms_e105_diag
    scale_reg["s_oracle_diag"] = s_oracle_diag
    log(f"diagnóstico E10.5 (nunca usado): rms={rms_e105_diag:.4f}, s_oracle={s_oracle_diag:.6f}")

    rng_tgt = np.random.default_rng(args.split_seed)
    tgt_idx = np.sort(rng_tgt.choice(len(x105), args.target_cells, replace=False))
    tgt_mask = np.zeros(len(x105), dtype=bool)
    tgt_mask[tgt_idx] = True
    ceil_pool_idx = np.flatnonzero(~tgt_mask)
    partition_arrays["e105_target"] = tgt_idx
    partition_arrays["e105_ceiling_pool"] = ceil_pool_idx
    np.savez(args.output_dir / "partitions.npz", **partition_arrays)

    target_path = args.output_dir / "target.h5ad"
    _save_t2_h5ad(
        target_path, x105[tgt_idx], xyz105[tgt_idx], genes,
        [f"E105_target_{i}" for i in range(len(tgt_idx))],
        obs={"celltype": ct105[tgt_idx]},
        uns={"experiment": "E114", "role": "target", "stage": "E10.5_10pct", "seed": args.split_seed},
        validate=False,
    )

    for rep_seed in rep_seeds:
        c_pick = np.sort(np.random.default_rng(rep_seed).choice(ceil_pool_idx, args.n_out, replace=False))
        p_out = pred_dir / f"C_ceiling_seed{rep_seed}.h5ad"
        pred_paths["C_ceiling"][rep_seed] = p_out
        contracts[f"C_ceiling_seed{rep_seed}"] = _save_t2_h5ad(
            p_out, x105[c_pick], xyz105[c_pick], genes,
            [f"C_ceiling_{rep_seed}_{i}" for i in range(args.n_out)],
            uns={"experiment": "E114", "arm": "C_ceiling", "seed": rep_seed},
        )
    del x105, xyz105, ct105
    timings["generation_s"] = round(time.time() - t0, 2)
    log(f"geração e contratos concluídos ({timings['generation_s']:.1f}s)")

    # 10. Placar via veckit.score("T2", ...)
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
                setting="heart",
                seed=0,
            )
            if not printed_keys:
                log(f"chaves veckit.score('T2'): {sorted(res['metrics'].keys())}")
                printed_keys = True
            raw_by_arm[arm][rep_seed] = res["metrics"]
    timings["scoring_s"] = round(time.time() - t0, 2)
    timings["total_s"] = round(time.time() - t_start, 2)

    official_arm_summaries, official_replicates_out = _summarize_all_arms(
        raw_by_arm, rep_seeds, OFFICIAL_VAL_EXTRAP_FLOOR, OFFICIAL_VAL_EXTRAP_CEILING,
    )
    local_floor_means, local_ceiling_means = compute_floor_ceiling(
        [raw_by_arm["B0_copy"][s] for s in rep_seeds],
        [raw_by_arm["C_ceiling"][s] for s in rep_seeds],
    )
    local_arm_summaries, local_replicates_out = _summarize_all_arms(
        raw_by_arm, rep_seeds, local_floor_means, local_ceiling_means,
    )
    criteria = evaluate_e114_criteria(official_arm_summaries)

    results = {
        "experiment": "E114",
        "task": "T2_heart_temporal",
        "quick": bool(args.quick),
        "caveat": (
            "validação temporal honesta E8.25…E9.5 → E10.5 (E10.5 nunca entra no treino, normalização, "
            "encoder, K-means ou escala); o tamanho RMS dos estágios não é monotônico, portanto s_fit é aproximado"
        ),
        "genes_count": int(len(genes)),
        "genes_sha256": genes_sha,
        "train_stages": stage_meta,
        "embedding_cells": int(emb_total),
        "scale_regression": scale_reg,
        "official_anchors": {
            "panel": "T2:heart:val_extrap",
            "floor": OFFICIAL_VAL_EXTRAP_FLOOR,
            "ceiling": OFFICIAL_VAL_EXTRAP_CEILING,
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
        "rollout_infos": rollout_infos,
        "contracts": contracts,
        "timings_s": timings,
    }
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=2, default=str) + "\n")
    summary_md = _format_summary_md(results)
    (args.output_dir / "summary.md").write_text(summary_md)
    log("resumo:\n" + summary_md)


if __name__ == "__main__":
    main()
