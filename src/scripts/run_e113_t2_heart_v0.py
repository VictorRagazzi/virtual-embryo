"""E113 — Task 2 coração, v0: Transformer de população da Task 1 + posição herdada.

Avaliação local na transição E8.5 → E10.5 em células disjuntas (não é validação temporal).

    uv run --no-sync python -m src.scripts.run_e113_t2_heart_v0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch
import veckit
from common.core_metrics import skill
from sklearn.cluster import MiniBatchKMeans

from src.approaches.population_transformer.nonlinear_pca import build_encoder
from src.m0_contract import validate_task2_output
from src.scripts.run_e028_official_only import seed_all
from src.scripts.run_e029_grouped_official import group_state
from src.scripts.run_e075_rollout_e125 import fit_multi, group_support_of, rollout_step

ARMS = ("B0_copy", "B1_copy_scale", "M1_model", "M2_model_scale", "C_ceiling")
REPLICATE_SEEDS = (42, 43, 44)

# Mapeamento oficial dos 4 blocos (25% cada) da Task 2 (docs/E113_T2_HEART_V0.md).
TASK2_BLOCKS: dict[str, dict] = {
    "expression_change": {
        "label": "Mudanca de expressao",
        "block_weight": 0.25,
        "metrics": {
            "de_score": {"weight": 0.5, "lower_is_better": False, "abs_val": False},
            "de_direction": {"weight": 0.5, "lower_is_better": False, "abs_val": False},
        },
    },
    "state_distribution": {
        "label": "Distribuicao de estados",
        "block_weight": 0.25,
        "metrics": {
            "mmd_u": {"weight": 0.6, "lower_is_better": True, "abs_val": False},
            "variogram": {"weight": 0.4, "lower_is_better": True, "abs_val": False},
        },
    },
    "shape_scale": {
        "label": "Forma e escala",
        "block_weight": 0.25,
        "metrics": {
            "d2_shape": {"weight": 1.0 / 3.0, "lower_is_better": True, "abs_val": False},
            "occupancy_dice": {"weight": 1.0 / 3.0, "lower_is_better": False, "abs_val": False},
            "scale_log_ratio": {"weight": 1.0 / 3.0, "lower_is_better": True, "abs_val": True},
        },
    },
    "local_organization": {
        "label": "Organizacao local",
        "block_weight": 0.25,
        "metrics": {
            "neighborhood_mmd": {"weight": 1.0, "lower_is_better": True, "abs_val": False},
        },
    },
}

RAW_METRIC_SPECS: dict[str, dict] = {
    m_key: m_spec
    for b_spec in TASK2_BLOCKS.values()
    for m_key, m_spec in b_spec["metrics"].items()
}


def split_indices(
    n_obs: int,
    seed: int = 0,
    train_frac: float = 0.6,
    val_frac: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Particiona [0, n_obs) em treino / validação / teste disjuntos (índices ordenados)."""
    if n_obs <= 0:
        raise ValueError("n_obs deve ser positivo")
    perm = np.random.default_rng(seed).permutation(n_obs)
    n_train = int(round(n_obs * train_frac))
    n_val = int(round(n_obs * val_frac))
    if n_train <= 0 or n_val <= 0 or n_train + n_val >= n_obs:
        raise ValueError(f"Frações ({train_frac}, {val_frac}) inválidas para n_obs={n_obs}")
    train_idx = np.sort(perm[:n_train])
    val_idx = np.sort(perm[n_train : n_train + n_val])
    test_idx = np.sort(perm[n_train + n_val :])
    return train_idx, val_idx, test_idx


def compute_rms(coords: np.ndarray) -> float:
    """Raiz da média do quadrado da distância ao centróide 3D."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"coords deve ter shape (n, 3) com n > 0; recebido {pts.shape}")
    centered = pts - pts.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))


def inherit_positions(
    xyz_source: np.ndarray,
    selected: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """Herda coordenadas centradas no centróide da fonte e escaladas por `scale`."""
    src = np.asarray(xyz_source, dtype=np.float64)
    centroid = src.mean(axis=0)
    pts = src[np.asarray(selected, dtype=np.int64)]
    return ((pts - centroid) * float(scale)).astype(np.float32)


def _metric_value(metrics: dict[str, float], key: str) -> float:
    val = float(metrics[key])
    return abs(val) if RAW_METRIC_SPECS[key]["abs_val"] else val


def compute_floor_ceiling(
    b0_replicates: list[dict[str, float]],
    c_replicates: list[dict[str, float]],
) -> tuple[dict[str, float], dict[str, float]]:
    """Calcula piso (média B0) e teto (média C) por métrica (usando |scale_log_ratio|)."""
    floor_means: dict[str, float] = {}
    ceiling_means: dict[str, float] = {}
    for key in RAW_METRIC_SPECS:
        floor_means[key] = float(np.mean([_metric_value(rep, key) for rep in b0_replicates]))
        ceiling_means[key] = float(np.mean([_metric_value(rep, key) for rep in c_replicates]))
    return floor_means, ceiling_means


def score_replicate_skills(
    raw_metrics: dict[str, float],
    floor_means: dict[str, float],
    ceiling_means: dict[str, float],
) -> dict[str, object]:
    """Calcula skills por métrica, os 4 blocos (0–100) e o total oficial (0–100)."""
    metric_skills: dict[str, float] = {}
    blocks: dict[str, float] = {}
    total = 0.0
    for b_key, b_spec in TASK2_BLOCKS.items():
        block_val = 0.0
        for m_key, m_spec in b_spec["metrics"].items():
            val = _metric_value(raw_metrics, m_key)
            sk = skill(
                val,
                float(floor_means[m_key]),
                float(ceiling_means[m_key]),
                lower_is_better=bool(m_spec["lower_is_better"]),
            )
            metric_skills[m_key] = float(100.0 * sk)
            block_val += float(m_spec["weight"]) * float(sk)
        blocks[b_key] = float(100.0 * block_val)
        total += float(b_spec["block_weight"]) * blocks[b_key]
    return {"metric_skills": metric_skills, "blocks": blocks, "total": float(total)}


def summarize_arm_replicates(
    rep_entries: list[dict[str, object]],
) -> dict[str, object]:
    """Agrega média e desvio padrão amostral (ddof=1) across réplicas para blocos, total e brutas."""
    raw_keys = [k for k, v in rep_entries[0]["raw"].items() if isinstance(v, (int, float)) and not k.startswith("_")]
    raw_summary: dict[str, dict[str, float]] = {}
    for key in raw_keys:
        vals = [float(r["raw"][key]) for r in rep_entries if r["raw"][key] is not None and np.isfinite(float(r["raw"][key]))]
        if vals:
            raw_summary[key] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
    blocks_summary: dict[str, dict[str, float]] = {}
    for b_key in TASK2_BLOCKS:
        vals = [float(r["blocks"][b_key]) for r in rep_entries]
        blocks_summary[b_key] = {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }
    skill_summary: dict[str, dict[str, float]] = {}
    for m_key in RAW_METRIC_SPECS:
        vals = [float(r["metric_skills"][m_key]) for r in rep_entries]
        skill_summary[m_key] = {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }
    totals = [float(r["total"]) for r in rep_entries]
    return {
        "total_mean": float(np.mean(totals)),
        "total_sd": float(np.std(totals, ddof=1)) if len(totals) > 1 else 0.0,
        "blocks": blocks_summary,
        "metric_skills": skill_summary,
        "raw": raw_summary,
    }


def evaluate_criteria(arm_summaries: dict[str, dict[str, object]]) -> dict[str, object]:
    """Avalia os 3 critérios declarados em docs/E113_T2_HEART_V0.md."""
    b0 = arm_summaries["B0_copy"]
    b1 = arm_summaries["B1_copy_scale"]
    m2 = arm_summaries["M2_model_scale"]

    c1_diff = float(m2["total_mean"] - b1["total_mean"])
    c1_pass = bool(c1_diff >= 2.0)

    m2_shape = float(m2["blocks"]["shape_scale"]["mean"])
    b1_shape = float(b1["blocks"]["shape_scale"]["mean"])
    m2_local = float(m2["blocks"]["local_organization"]["mean"])
    b1_local = float(b1["blocks"]["local_organization"]["mean"])
    c2_shape_diff = m2_shape - b1_shape
    c2_local_diff = m2_local - b1_local
    c2_pass = bool(c2_shape_diff >= -1.0 and c2_local_diff >= -1.0)

    b0_shape = float(b0["blocks"]["shape_scale"]["mean"])
    c3_diff = b1_shape - b0_shape
    c3_pass = bool(c3_diff > 0.0)

    return {
        "modelo_agrega_sobre_copiar": {
            "passed": c1_pass,
            "rule": "M2_model_scale.total_mean >= B1_copy_scale.total_mean + 2.0",
            "m2_total_mean": float(m2["total_mean"]),
            "b1_total_mean": float(b1["total_mean"]),
            "delta": c1_diff,
        },
        "posicao_herdada_nao_estraga_espaco": {
            "passed": c2_pass,
            "rule": "M2 shape_scale & local_organization >= B1 - 1.0",
            "shape_scale_delta": c2_shape_diff,
            "local_organization_delta": c2_local_diff,
        },
        "escala_ajuda": {
            "passed": c3_pass,
            "rule": "B1_copy_scale.shape_scale > B0_copy.shape_scale",
            "b1_shape_scale": b1_shape,
            "b0_shape_scale": b0_shape,
            "delta": c3_diff,
        },
        "all_passed": bool(c1_pass and c2_pass and c3_pass),
    }


def _load_t2_stage(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lê e densifica um .h5ad da Task 2 uma única vez (sem modificar data/)."""
    adata = ad.read_h5ad(path)
    try:
        x = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
        x = np.asarray(x, dtype=np.float32)
        xyz = np.asarray(adata.obsm["spatial_3D"], dtype=np.float32)
        celltype = adata.obs["celltype"].to_numpy(dtype=str)
        genes = adata.var_names.to_numpy(dtype=str)
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()
        del adata
    return x, xyz, celltype, genes


def _save_t2_h5ad(
    path: Path,
    matrix: np.ndarray,
    coords: np.ndarray,
    genes: np.ndarray,
    obs_names: list[str],
    *,
    obs: dict | None = None,
    uns: dict | None = None,
    validate: bool = True,
    min_cells: int = 1000,
    max_cells: int = 25179,
) -> dict[str, object] | None:
    adata = ad.AnnData(
        X=np.asarray(matrix, dtype=np.float32),
        obs=obs if obs is not None else {},
        var={"gene": genes},
    )
    adata.var_names = genes
    adata.obs_names = obs_names
    adata.obsm["spatial_3D"] = np.asarray(coords, dtype=np.float32)
    if uns:
        adata.uns.update(uns)
    contract = (
        validate_task2_output(adata, genes, min_cells=min_cells, max_cells=max_cells)
        if validate
        else None
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path, compression="gzip")
    return contract


def _build_pairs(
    z_src: np.ndarray,
    z_tgt: np.ndarray,
    clusterer: MiniBatchKMeans,
    n_pairs: int,
    n_cells: int,
    base_seed: int,
    allow_replace: bool = False,
) -> list[tuple[np.ndarray, dict[str, np.ndarray]]]:
    pairs = []
    replace_src = bool(allow_replace and len(z_src) < n_cells)
    replace_tgt = bool(allow_replace and len(z_tgt) < n_cells)
    for i in range(n_pairs):
        rng_src = np.random.default_rng(base_seed + 2 * i)
        rng_tgt = np.random.default_rng(base_seed + 2 * i + 1)
        idx_src = rng_src.choice(len(z_src), n_cells, replace=replace_src)
        idx_tgt = rng_tgt.choice(len(z_tgt), n_cells, replace=replace_tgt)
        _, features_src, _ = group_state(z_src[idx_src], clusterer)
        state_tgt, _, _ = group_state(z_tgt[idx_tgt], clusterer)
        pairs.append((features_src, state_tgt))
    return pairs


def _format_summary_md(results: dict[str, object]) -> str:
    arms_summary = results["arms"]
    criteria = results["criteria"]
    lines = [
        "# E113 — Task 2 coração, v0: Transformer de população da Task 1 + posição herdada",
        "",
        f"> **Ressalva obrigatória:** {results['caveat']}",
        "",
        f"- **ŝ (escala espacial E10.5-treino / E8.5-treino):** `{results['s_hat']:.6f}` "
        f"(RMS E8.5-treino = `{results['rms_e85_train']:.4f}`, RMS E10.5-treino = `{results['rms_e105_train']:.4f}`)",
        f"- **Checkpoint Transformer:** época `{results['training']['checkpoint']['epoch']}`, "
        f"val_loss `{results['training']['checkpoint']['validation_loss']:.6f}`, "
        f"épocas rodadas `{results['training']['checkpoint']['epochs_run']}`",
        "",
        "## Placar local por braço (média ± dp das 3 réplicas; 0–100)",
        "",
        "| Braço | Total | Mudança de expressão (25%) | Distribuição de estados (25%) | Forma e escala (25%) | Organização local (25%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        s = arms_summary[arm]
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
        "## Métricas brutas (média ± dp das 3 réplicas)",
        "",
        "| Braço | `de_score` | `de_direction` | `mmd_u` | `variogram` | `d2_shape` | `occupancy_dice` | `scale_log_ratio` | `neighborhood_mmd` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in ARMS:
        r = arms_summary[arm]["raw"]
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
    lines.extend([
        "",
        "## Critérios declarados",
        "",
        f"- **Modelo agrega sobre copiar** (`M2 >= B1 + 2,0`): **{'PASSOU' if criteria['modelo_agrega_sobre_copiar']['passed'] else 'FALHOU'}** "
        f"(Δ = `{criteria['modelo_agrega_sobre_copiar']['delta']:+.2f}`)",
        f"- **Posição herdada não estraga o espaço** (`M2 >= B1 - 1,0` em forma/escala e organização local): "
        f"**{'PASSOU' if criteria['posicao_herdada_nao_estraga_espaco']['passed'] else 'FALHOU'}** "
        f"(Δ forma/escala = `{criteria['posicao_herdada_nao_estraga_espaco']['shape_scale_delta']:+.2f}`, "
        f"Δ org. local = `{criteria['posicao_herdada_nao_estraga_espaco']['local_organization_delta']:+.2f}`)",
        f"- **Escala ajuda** (`B1 > B0` em forma e escala): **{'PASSOU' if criteria['escala_ajuda']['passed'] else 'FALHOU'}** "
        f"(Δ = `{criteria['escala_ajuda']['delta']:+.2f}`)",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e85", type=Path, default=Path("data/T2/E8.5.h5ad"))
    p.add_argument("--e105", type=Path, default=Path("data/T2/E10.5.h5ad"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/t2/E113"))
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
    p.add_argument("--train-pairs", type=int, default=16)
    p.add_argument("--val-pairs", type=int, default=4)
    p.add_argument("--train-pair-cells", type=int, default=1024)
    p.add_argument("--val-pair-cells", type=int, default=256)
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--n-out", type=int, default=5000)
    p.add_argument("--target-cells", type=int, default=16786)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args()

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
        "replicate_seeds": list(REPLICATE_SEEDS),
        "arms": list(ARMS),
        "magnitude_gamma": 1.0,
        "beta": 0.0,
        "architecture": "small",
    }
    (args.output_dir / "config.json").write_text(json.dumps(config_payload, indent=2, default=str) + "\n")

    # 1. Leitura única + partição 60/10/30 por estágio (seed 0)
    t0 = time.time()
    x85, xyz85, ct85, genes85 = _load_t2_stage(args.e85)
    x105, xyz105, ct105, genes105 = _load_t2_stage(args.e105)
    if not np.array_equal(genes85, genes105) or len(genes85) != 500:
        raise ValueError("Painel de genes incompatível ou diferente de 500 genes")
    genes = genes85
    genes_sha = hashlib.sha256("\n".join(genes).encode()).hexdigest()

    e85_tr, e85_val, e85_te = split_indices(len(x85), seed=args.split_seed)
    e105_tr, e105_val, e105_te = split_indices(len(x105), seed=args.split_seed)

    x85_tr, x85_val, x85_te = x85[e85_tr], x85[e85_val], x85[e85_te]
    xyz85_tr, xyz85_te = xyz85[e85_tr], xyz85[e85_te]
    ct85_te = ct85[e85_te]
    del x85, xyz85, ct85

    x105_tr, x105_val, x105_te = x105[e105_tr], x105[e105_val], x105[e105_te]
    xyz105_tr, xyz105_te = xyz105[e105_tr], xyz105[e105_te]
    ct105_te = ct105[e105_te]
    del x105, xyz105, ct105

    # Alvo (16.786 de E10.5-teste, seed 0) e pool disjunto do teto
    rng_tgt = np.random.default_rng(args.split_seed)
    tgt_local_idx = np.sort(rng_tgt.choice(len(x105_te), args.target_cells, replace=False))
    tgt_mask = np.zeros(len(x105_te), dtype=bool)
    tgt_mask[tgt_local_idx] = True
    ceil_local_idx = np.flatnonzero(~tgt_mask)

    np.savez(
        args.output_dir / "partitions.npz",
        e85_train=e85_tr, e85_val=e85_val, e85_test=e85_te,
        e105_train=e105_tr, e105_val=e105_val, e105_test=e105_te,
        e105_test_target_local=tgt_local_idx,
        e105_test_ceiling_pool_local=ceil_local_idx,
    )
    timings["load_and_split_s"] = round(time.time() - t0, 2)
    log(
        f"partições: E8.5 ({len(x85_tr)}/{len(x85_val)}/{len(x85_te)}), "
        f"E10.5 ({len(x105_tr)}/{len(x105_val)}/{len(x105_te)}), "
        f"alvo={len(tgt_local_idx)}, pool_teto={len(ceil_local_idx)}"
    )

    # 2. Padronização por gene nos dois estágios de treino (todos os 500 genes)
    t0 = time.time()
    stacked_tr = np.concatenate([x85_tr, x105_tr], axis=0)
    mean = stacked_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = (stacked_tr.std(axis=0, dtype=np.float64) + 1e-4).astype(np.float32)
    del stacked_tr
    normalize = lambda arr: ((arr - mean) / scale).astype(np.float32)

    # 3. Autoencoder + decoder Ridge
    half = args.max_embedding_cells // 2
    rng_emb = np.random.default_rng(args.seed)
    emb85_idx = np.sort(rng_emb.choice(len(x85_tr), min(half, len(x85_tr)), replace=False))
    emb105_idx = np.sort(rng_emb.choice(len(x105_tr), min(half, len(x105_tr)), replace=False))
    encoder = build_encoder(
        "autoencoder", args.landmarks, args.latent_dim, args.gamma, args.ridge, args.seed,
        hidden=args.ae_hidden, epochs=args.ae_epochs, layers=args.ae_layers,
        noise=args.ae_noise, lr=args.ae_lr, dropout=args.ae_dropout,
    )
    emb_input = np.concatenate([normalize(x85_tr[emb85_idx]), normalize(x105_tr[emb105_idx])], axis=0)
    encoder.fit_embedding(emb_input)
    del emb_input

    z85_tr = encoder.transform(normalize(x85_tr))
    z105_tr = encoder.transform(normalize(x105_tr))
    z85_val = encoder.transform(normalize(x85_val))
    z105_val = encoder.transform(normalize(x105_val))
    encoder.fit_decoder([z85_tr, z105_tr], [x85_tr, x105_tr])
    timings["autoencoder_s"] = round(time.time() - t0, 2)
    log(f"autoencoder e decoder ajustados em {len(emb85_idx) + len(emb105_idx)} células ({timings['autoencoder_s']:.1f}s)")

    # 4. K-means (K=32, seed 42) nas mesmas células de embedding
    t0 = time.time()
    z_kmeans = np.concatenate([z85_tr[emb85_idx], z105_tr[emb105_idx]], axis=0)
    clusterer = MiniBatchKMeans(
        n_clusters=args.groups, random_state=args.seed, n_init=5, batch_size=512
    ).fit(z_kmeans)
    del z_kmeans
    timings["kmeans_s"] = round(time.time() - t0, 2)

    # 5. Transformer (small, 16 pares de treino, 4 de validação)
    t0 = time.time()
    pairs_train = _build_pairs(z85_tr, z105_tr, clusterer, args.train_pairs, args.train_pair_cells, base_seed=1000)
    pairs_val = _build_pairs(z85_val, z105_val, clusterer, args.val_pairs, args.val_pair_cells, base_seed=3000)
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
    log(f"transformer treinado: {ckpt_info} ({timings['transformer_s']:.1f}s)")

    # Escala espacial ŝ (RMS treino E10.5 / RMS treino E8.5)
    rms_e85_train = compute_rms(xyz85_tr)
    rms_e105_train = compute_rms(xyz105_tr)
    s_hat = float(rms_e105_train / rms_e85_train)
    log(f"rms_e85_train={rms_e85_train:.4f}, rms_e105_train={rms_e105_train:.4f}, s_hat={s_hat:.6f}")

    # Salva reference.h5ad e target.h5ad
    ref_path = args.output_dir / "reference.h5ad"
    target_path = args.output_dir / "target.h5ad"
    _save_t2_h5ad(
        ref_path, x85_te, xyz85_te, genes,
        [f"E85_test_{i}" for i in range(len(x85_te))],
        obs={"celltype": ct85_te},
        uns={"experiment": "E113", "role": "reference", "stage": "E8.5_test"},
        validate=False,
    )
    _save_t2_h5ad(
        target_path, x105_te[tgt_local_idx], xyz105_te[tgt_local_idx], genes,
        [f"E105_target_{i}" for i in range(len(tgt_local_idx))],
        obs={"celltype": ct105_te[tgt_local_idx]},
        uns={"experiment": "E113", "role": "target", "stage": "E10.5_test_10pct", "seed": args.split_seed},
        validate=False,
    )

    # 6 & 7. Geração de todos os braços (3 réplicas: 42, 43, 44) e validação do contrato
    t0 = time.time()
    sup85_tr = group_support_of(x85_tr, clusterer.predict(z85_tr), args.groups)
    pred_dir = args.output_dir / "predictions"
    pred_paths: dict[str, dict[int, Path]] = {arm: {} for arm in ARMS}
    contracts: dict[str, dict[str, object]] = {}
    rollout_infos: dict[str, object] = {}

    for rep_seed in REPLICATE_SEEDS:
        # B0_copy & B1_copy_scale (sorteio uniforme de E8.5-teste)
        b0_idx = np.sort(np.random.default_rng(rep_seed).choice(len(x85_te), args.n_out, replace=False))
        x_b0 = x85_te[b0_idx]
        xyz_b0 = xyz85_te[b0_idx]
        xyz_b1 = inherit_positions(xyz_b0, np.arange(len(xyz_b0)), scale=s_hat)

        for arm, x_arm, xyz_arm in (
            ("B0_copy", x_b0, xyz_b0),
            ("B1_copy_scale", x_b0, xyz_b1),
        ):
            p_out = pred_dir / f"{arm}_seed{rep_seed}.h5ad"
            pred_paths[arm][rep_seed] = p_out
            contracts[f"{arm}_seed{rep_seed}"] = _save_t2_h5ad(
                p_out, x_arm, xyz_arm, genes,
                [f"{arm}_{rep_seed}_{i}" for i in range(args.n_out)],
                uns={"experiment": "E113", "arm": arm, "seed": rep_seed},
            )

        # M1_model & M2_model_scale (rollout_step com return_selected=True, γ=1, β=0)
        x_m, out_groups, info, selected = rollout_step(
            model, encoder, normalize, clusterer, x85_te, sup85_tr,
            args.n_out, rep_seed, 1.0, 0.0, args.groups, device, return_selected=True,
        )
        rollout_infos[str(rep_seed)] = info
        xyz_m1 = inherit_positions(xyz85_te, selected, scale=1.0)
        xyz_m2 = inherit_positions(xyz85_te, selected, scale=s_hat)
        for arm, xyz_arm in (("M1_model", xyz_m1), ("M2_model_scale", xyz_m2)):
            p_out = pred_dir / f"{arm}_seed{rep_seed}.h5ad"
            pred_paths[arm][rep_seed] = p_out
            contracts[f"{arm}_seed{rep_seed}"] = _save_t2_h5ad(
                p_out, x_m, xyz_arm, genes,
                [f"{arm}_{rep_seed}_{i}" for i in range(args.n_out)],
                obs={"group_id": out_groups.astype(str)},
                uns={"experiment": "E113", "arm": arm, "seed": rep_seed, "s_hat": s_hat if arm == "M2_model_scale" else 1.0},
            )

        # C_ceiling (5.000 células de E10.5-teste disjuntas do alvo)
        c_pick = np.sort(np.random.default_rng(rep_seed).choice(ceil_local_idx, args.n_out, replace=False))
        p_out = pred_dir / f"C_ceiling_seed{rep_seed}.h5ad"
        pred_paths["C_ceiling"][rep_seed] = p_out
        contracts[f"C_ceiling_seed{rep_seed}"] = _save_t2_h5ad(
            p_out, x105_te[c_pick], xyz105_te[c_pick], genes,
            [f"C_ceiling_{rep_seed}_{i}" for i in range(args.n_out)],
            uns={"experiment": "E113", "arm": "C_ceiling", "seed": rep_seed},
        )
    timings["generation_s"] = round(time.time() - t0, 2)
    log(f"geração e contratos concluídos ({timings['generation_s']:.1f}s)")

    # 8. Placar oficial local via veckit.score("T2", ...)
    t0 = time.time()
    raw_by_arm: dict[str, dict[int, dict[str, float]]] = {arm: {} for arm in ARMS}
    printed_keys = False
    for arm in ARMS:
        for rep_seed in REPLICATE_SEEDS:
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

    floor_means, ceiling_means = compute_floor_ceiling(
        [raw_by_arm["B0_copy"][s] for s in REPLICATE_SEEDS],
        [raw_by_arm["C_ceiling"][s] for s in REPLICATE_SEEDS],
    )

    replicates_out: dict[str, dict[str, object]] = {}
    arm_summaries: dict[str, dict[str, object]] = {}
    for arm in ARMS:
        rep_list = []
        replicates_out[arm] = {}
        for rep_seed in REPLICATE_SEEDS:
            raw_m = raw_by_arm[arm][rep_seed]
            sk = score_replicate_skills(raw_m, floor_means, ceiling_means)
            entry = {"raw": raw_m, **sk}
            replicates_out[arm][str(rep_seed)] = entry
            rep_list.append(entry)
        arm_summaries[arm] = summarize_arm_replicates(rep_list)

    criteria = evaluate_criteria(arm_summaries)

    results = {
        "experiment": "E113",
        "task": "T2_heart_v0",
        "caveat": "avaliação na própria transição de treino (células disjuntas); não é validação temporal",
        "genes_count": int(len(genes)),
        "genes_sha256": genes_sha,
        "embedding_cells": int(len(emb85_idx) + len(emb105_idx)),
        "rms_e85_train": rms_e85_train,
        "rms_e105_train": rms_e105_train,
        "s_hat": s_hat,
        "floor_means": floor_means,
        "ceiling_means": ceiling_means,
        "arms": arm_summaries,
        "replicates": replicates_out,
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
