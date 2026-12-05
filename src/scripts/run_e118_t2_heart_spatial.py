"""E118 — Task 2 coração: posição no token do Transformer (prever deslocamento espacial dos grupos).

Dois subcomandos independentes (`val` e `prod`):
    uv run --no-sync python -m src.scripts.run_e118_t2_heart_spatial val
    uv run --no-sync python -m src.scripts.run_e118_t2_heart_spatial prod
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
import scipy.sparse as sp
import torch
import veckit
from sklearn.cluster import MiniBatchKMeans

from src.approaches.population_transformer.nonlinear_pca import (
    SpatialGroupTransitionTransformer,
    build_encoder,
)
from src.scripts.run_e028_official_only import ARCHITECTURES, seed_all
from src.scripts.run_e029_generate import normalize_log1p_cp10k
from src.scripts.run_e029_grouped_official import generate_zero_weighted, group_state, state_loss
from src.scripts.run_e031_selective_activation import scale_prediction
from src.scripts.run_e075_rollout_e125 import group_support_of
from src.scripts.run_e113_t2_heart_v0 import (
    _load_t2_stage,
    _save_t2_h5ad,
    compute_rms,
    inherit_positions,
    score_replicate_skills,
    summarize_arm_replicates,
)
from src.scripts.run_e114_t2_heart_temporal import (
    EXTRA_RAW_METRICS,
    OFFICIAL_VAL_EXTRAP_CEILING,
    OFFICIAL_VAL_EXTRAP_FLOOR,
    build_train_stages,
    fit_log_rms_scale,
    split_train_val,
)
from src.scripts.run_e115_t2_embryo_interp import select_panel_genes
from src.scripts.run_e116_t2_production import (
    HEART_MAX_CELLS,
    HEART_MIN_CELLS,
    _file_sha256,
    build_heart_prod_stages,
    fit_gene_standardization,
    load_panel_genes,
    run_veckit_diagnostic,
    sample_decoder_blocks,
)

VAL_ARMS_BASE = ("M_inherit", "M_spatial", "M_spatial_center")
REPLICATE_SEEDS = (42, 43, 44)
DEFAULT_E114_REFERENCES = {"B1_copy_sfit": 49.79, "M_g1_sfit": 52.00}


def canonical_frame(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Calcula referencial canônico próprio (mu, R, rms) para uma nuvem 3D.

    - ``mu``: centróide (3,).
    - ``R``: eixos principais em ordem decrescente de variância, sinal pelo 3º momento >= 0,
      e 3º eixo invertido se det(R) < 0 para garantir rotação própria (det(R) = +1).
    - ``rms``: raiz da média do quadrado da distância ao centróide.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"xyz deve ter shape (n, 3) com n > 0; recebido {pts.shape}")
    if not np.isfinite(pts).all():
        raise ValueError("xyz contém NaN ou infinito")

    mu = pts.mean(axis=0)
    centered = pts - mu
    cov = (centered.T @ centered) / float(len(centered))
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    R = evecs[:, order].copy()

    rotated = centered @ R
    third_moment = np.mean(rotated ** 3, axis=0)
    signs = np.where(third_moment < 0.0, -1.0, 1.0)
    R = R * signs[None, :]

    if float(np.linalg.det(R)) < 0.0:
        R[:, 2] *= -1.0

    rms = float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))
    if not np.isfinite(rms) or rms <= 0.0:
        raise ValueError(f"RMS inválido na canonicalização: {rms}")
    return mu, R, rms


def apply_canonical_frame(
    xyz: np.ndarray,
    mu: np.ndarray,
    R: np.ndarray,
    rms: float,
) -> np.ndarray:
    """Projeta coordenadas 3D para o referencial canônico ``z = (xyz - mu) @ R / rms``."""
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"xyz deve ter shape (n, 3) com n > 0; recebido {pts.shape}")
    if not np.isfinite(pts).all():
        raise ValueError("xyz contém NaN ou infinito")
    rms_f = float(rms)
    if not np.isfinite(rms_f) or rms_f <= 0.0:
        raise ValueError(f"rms deve ser finito e > 0; recebido {rms}")
    z = (pts - np.asarray(mu, dtype=np.float64)) @ np.asarray(R, dtype=np.float64) / rms_f
    return z.astype(np.float32)


def spatial_group_state(
    latent: np.ndarray,
    canon_coords: np.ndarray,
    clusterer: MiniBatchKMeans,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Estende ``group_state`` com centróide (3) e desvio-padrão (3) canônicos por grupo."""
    state, features, labels = group_state(latent, clusterer)
    coords = np.asarray(canon_coords, dtype=np.float32)
    if coords.ndim != 2 or coords.shape != (len(latent), 3):
        raise ValueError(f"canon_coords deve ter shape ({len(latent)}, 3); recebido {coords.shape}")
    if not np.isfinite(coords).all():
        raise ValueError("canon_coords contém NaN ou infinito")

    groups = int(clusterer.n_clusters)
    counts = np.bincount(labels, minlength=groups)
    sp_center = np.zeros((groups, 3), dtype=np.float32)
    sp_disp = np.zeros((groups, 3), dtype=np.float32)
    for group in np.flatnonzero(counts):
        pts = coords[labels == group]
        sp_center[group] = pts.mean(axis=0)
        sp_disp[group] = pts.std(axis=0)

    state["spatial_center"] = sp_center
    state["spatial_dispersion"] = sp_disp
    spatial_features = np.concatenate([features, sp_center, sp_disp], axis=1).astype(np.float32)
    return state, spatial_features, labels


def spatial_state_loss(
    prediction: dict[str, torch.Tensor],
    target: dict[str, torch.Tensor],
    observed: torch.Tensor,
    w_sp: float = 1.0,
) -> torch.Tensor:
    """``state_loss`` + ``w_sp * [MSE(spatial_center) + MSE(spatial_dispersion)]`` nos grupos observados."""
    base = state_loss(prediction, target, observed)
    sp_center_mse = (prediction["spatial_center"][:, observed] - target["spatial_center"][observed]).square().mean()
    sp_disp_mse = (
        prediction["spatial_dispersion"][:, observed] - target["spatial_dispersion"][observed]
    ).square().mean()
    return base + float(w_sp) * (sp_center_mse + sp_disp_mse)


def _build_spatial_pairs(
    z_src: np.ndarray,
    canon_src: np.ndarray,
    z_tgt: np.ndarray,
    canon_tgt: np.ndarray,
    clusterer: MiniBatchKMeans,
    n_pairs: int,
    n_cells: int,
    base_seed: int,
    allow_replace: bool = False,
) -> list[tuple[np.ndarray, dict[str, np.ndarray]]]:
    pairs: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    replace_src = bool(allow_replace and len(z_src) < n_cells)
    replace_tgt = bool(allow_replace and len(z_tgt) < n_cells)
    for i in range(n_pairs):
        rng_src = np.random.default_rng(base_seed + 2 * i)
        rng_tgt = np.random.default_rng(base_seed + 2 * i + 1)
        idx_src = rng_src.choice(len(z_src), n_cells, replace=replace_src)
        idx_tgt = rng_tgt.choice(len(z_tgt), n_cells, replace=replace_tgt)
        _, features_src, _ = spatial_group_state(z_src[idx_src], canon_src[idx_src], clusterer)
        state_tgt, _, _ = spatial_group_state(z_tgt[idx_tgt], canon_tgt[idx_tgt], clusterer)
        pairs.append((features_src, state_tgt))
    return pairs


def build_spatial_temporal_transitions(
    z_tr_by_stage: Sequence[np.ndarray],
    canon_tr_by_stage: Sequence[np.ndarray],
    z_val_by_stage: Sequence[np.ndarray],
    canon_val_by_stage: Sequence[np.ndarray],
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
    """Constrói pares de treino e validação com features espaciais para transições consecutivas."""
    n_st = len(z_tr_by_stage)
    if not (len(canon_tr_by_stage) == len(z_val_by_stage) == len(canon_val_by_stage) == n_st):
        raise ValueError("Todas as listas por estágio devem ter o mesmo comprimento")
    if expected_stages is not None and n_st != expected_stages:
        raise ValueError(f"Esperados {expected_stages} estágios de treino; recebido {n_st}")
    if n_st < 2:
        raise ValueError(f"São necessários pelo menos 2 estágios; recebido {n_st}")

    pairs_train: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    pairs_val: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    for t_idx in range(n_st - 1):
        pairs_train.extend(
            _build_spatial_pairs(
                z_tr_by_stage[t_idx],
                canon_tr_by_stage[t_idx],
                z_tr_by_stage[t_idx + 1],
                canon_tr_by_stage[t_idx + 1],
                clusterer,
                train_pairs_per_transition,
                train_pair_cells,
                base_seed=train_base_seed + 100 * t_idx,
                allow_replace=allow_replace,
            )
        )
        pairs_val.extend(
            _build_spatial_pairs(
                z_val_by_stage[t_idx],
                canon_val_by_stage[t_idx],
                z_val_by_stage[t_idx + 1],
                canon_val_by_stage[t_idx + 1],
                clusterer,
                val_pairs_per_transition,
                val_pair_cells,
                base_seed=val_base_seed + 100 * t_idx,
                allow_replace=allow_replace,
            )
        )
    return pairs_train, pairs_val


def fit_multi_spatial(
    pairs_train: list[tuple[np.ndarray, dict[str, np.ndarray]]],
    pairs_val: list[tuple[np.ndarray, dict[str, np.ndarray]]],
    args: SimpleNamespace,
    device: torch.device,
    *,
    w_sp: float = 1.0,
) -> tuple[SpatialGroupTransitionTransformer, dict[str, object]]:
    """Treina ``SpatialGroupTransitionTransformer`` sobre múltiplas transições com ``spatial_state_loss``."""
    torch.manual_seed(args.model_seed)
    arch = ARCHITECTURES["small"]
    model = SpatialGroupTransitionTransformer(
        args.latent_dim,
        args.groups,
        arch["model_dim"],
        arch["heads"],
        arch["layers"],
        args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    ids = torch.arange(args.groups, device=device)[None]

    def _to_tensors(pairs):
        return [
            (torch.tensor(f[None], device=device), {k: torch.tensor(v, device=device) for k, v in t.items()})
            for f, t in pairs
        ]

    train = _to_tensors(pairs_train)
    val = _to_tensors(pairs_val)
    observed = lambda t: t["proportion"] > 0
    best = float("inf")
    bad = 0
    history: list[dict[str, object]] = []
    checkpoint = Path(args.output_dir) / "small_spatial_checkpoint.pt"

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        preds_tr = [model(x, ids) for x, _ in train]
        losses = [spatial_state_loss(p, t, observed(t), w_sp=w_sp) for p, (_, t) in zip(preds_tr, train)]
        base_tr = [float(state_loss(p, t, observed(t)).detach()) for p, (_, t) in zip(preds_tr, train)]
        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            preds_val = [model(x, ids) for x, _ in val]
            val_losses = [
                float(spatial_state_loss(p, t, observed(t), w_sp=w_sp))
                for p, (_, t) in zip(preds_val, val)
            ]
            val_base = [float(state_loss(p, t, observed(t))) for p, (_, t) in zip(preds_val, val)]

        validation = float(np.mean(val_losses))
        train_total = float(loss.detach())
        train_base_mean = float(np.mean(base_tr))
        val_base_mean = float(np.mean(val_base))
        history.append({
            "epoch": epoch,
            "train_loss": train_total,
            "train_base_loss": train_base_mean,
            "train_spatial_loss": train_total - train_base_mean,
            "train_losses": [float(v.detach()) for v in losses],
            "validation_loss": validation,
            "validation_base_loss": val_base_mean,
            "validation_spatial_loss": validation - val_base_mean,
            "validation_losses": val_losses,
        })
        if validation < best - 1e-8:
            best = validation
            bad = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_loss": validation,
                    "validation_losses": val_losses,
                    "w_sp": float(w_sp),
                },
                checkpoint,
            )
        else:
            bad += 1
            if bad >= args.patience:
                break

    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    (Path(args.output_dir) / "small_spatial_history.json").write_text(json.dumps(history, indent=1) + "\n")
    return model, {
        "epoch": int(saved["epoch"]),
        "validation_loss": float(saved["validation_loss"]),
        "validation_losses": saved["validation_losses"],
        "epochs_run": len(history),
        "w_sp": float(w_sp),
    }


def apply_spatial_group_transform(
    canon_coords: np.ndarray,
    groups: np.ndarray,
    source_state: dict[str, np.ndarray],
    pred_state: dict[str, np.ndarray],
    rms_src: float,
    scale: float,
    *,
    use_dispersion: bool = True,
    clip_min: float = 0.5,
    clip_max: float = 2.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Aplica ``z' = ĉ_g + (z_src - c_g) * clip(ŝ_g / s_g, 0.5, 2.0)`` e retorna ``z' * rms_src * scale``."""
    z_src = np.asarray(canon_coords, dtype=np.float64)
    grp = np.asarray(groups, dtype=np.int64)
    if z_src.ndim != 2 or z_src.shape[1] != 3:
        raise ValueError(f"canon_coords deve ter shape (n, 3); recebido {z_src.shape}")
    if grp.shape != (len(z_src),):
        raise ValueError(f"groups deve ter shape ({len(z_src)},); recebido {grp.shape}")

    c_src = np.asarray(source_state["spatial_center"], dtype=np.float64)[grp]
    c_hat = np.asarray(pred_state["spatial_center"], dtype=np.float64)[grp]
    if use_dispersion:
        s_src = np.asarray(source_state["spatial_dispersion"], dtype=np.float64)[grp]
        s_hat = np.asarray(pred_state["spatial_dispersion"], dtype=np.float64)[grp]
        ratio = np.clip(s_hat / np.maximum(s_src, float(eps)), float(clip_min), float(clip_max))
        z_prime = c_hat + (z_src - c_src) * ratio
    else:
        z_prime = c_hat + (z_src - c_src)

    xyz = z_prime * float(rms_src) * float(scale)
    return xyz.astype(np.float32)


def spatial_rollout_step(
    model: SpatialGroupTransitionTransformer,
    encoder,
    normalize,
    clusterer: MiniBatchKMeans,
    source: np.ndarray,
    canon_source: np.ndarray,
    support: np.ndarray,
    n_out: int,
    gen_seed: int,
    gamma: float,
    beta: float,
    groups: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, object], np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Executa um passo do modelo espacial: gera expressão exatamente como ``rollout_step`` (γ, β)
    e retorna também ``selected``, ``pred`` e ``input_state`` com campos espaciais.
    """
    ids = torch.arange(groups, device=device)[None]
    src_latent = encoder.transform(normalize(source))
    input_state, features, labels = spatial_group_state(src_latent, canon_source, clusterer)
    with torch.no_grad():
        raw = model(torch.tensor(features[None], device=device), ids)
    raw_np = {k: v[0].cpu().numpy().astype(np.float32) for k, v in raw.items()}
    pred = scale_prediction(raw_np, input_state, gamma)
    mats, out_groups, selected = generate_zero_weighted(
        pred,
        input_state,
        src_latent,
        source,
        labels,
        encoder,
        n_out,
        gen_seed,
        support,
        [beta],
        return_selected=True,
    )
    out = normalize_log1p_cp10k(mats[float(beta)])
    del mats
    info: dict[str, object] = {
        "input_proportion": input_state["proportion"].round(5).tolist(),
        "predicted_proportion": pred["proportion"].round(5).tolist(),
        "mean_center_shift_norm": float(
            np.linalg.norm(pred["latent_mean"] - input_state["latent_mean"], axis=1).mean()
        ),
        "mean_spatial_center_shift_norm": float(
            np.linalg.norm(pred["spatial_center"] - input_state["spatial_center"], axis=1).mean()
        ),
    }
    return out, out_groups, info, selected, pred, input_state


def compute_spatial_transition_diagnostics(
    source_state: dict[str, np.ndarray],
    pred_state: dict[str, np.ndarray],
    target_state: dict[str, np.ndarray],
) -> dict[str, object]:
    """Erro previsto vs 'não mover' (estado da fonte) nos grupos observados do alvo."""
    p_src = np.asarray(source_state["proportion"], dtype=np.float64)
    p_tgt = np.asarray(target_state["proportion"], dtype=np.float64)
    obs = p_tgt > 0.0
    obs_both = obs & (p_src > 0.0)
    if not np.any(obs):
        raise ValueError("Nenhum grupo observado no estado alvo")

    c_src = np.asarray(source_state["spatial_center"], dtype=np.float64)
    c_hat = np.asarray(pred_state["spatial_center"], dtype=np.float64)
    c_tgt = np.asarray(target_state["spatial_center"], dtype=np.float64)

    s_src = np.asarray(source_state["spatial_dispersion"], dtype=np.float64)
    s_hat = np.asarray(pred_state["spatial_dispersion"], dtype=np.float64)
    s_tgt = np.asarray(target_state["spatial_dispersion"], dtype=np.float64)

    pred_c_mse = float(np.mean((c_hat[obs] - c_tgt[obs]) ** 2))
    nomove_c_mse = float(np.mean((c_src[obs] - c_tgt[obs]) ** 2))
    pred_s_mse = float(np.mean((s_hat[obs] - s_tgt[obs]) ** 2))
    nomove_s_mse = float(np.mean((s_src[obs] - s_tgt[obs]) ** 2))

    weights = p_tgt[obs] / float(np.sum(p_tgt[obs]))
    pred_c_wmse = float(np.sum(weights[:, None] * ((c_hat[obs] - c_tgt[obs]) ** 2)) / 3.0)
    nomove_c_wmse = float(np.sum(weights[:, None] * ((c_src[obs] - c_tgt[obs]) ** 2)) / 3.0)
    pred_s_wmse = float(np.sum(weights[:, None] * ((s_hat[obs] - s_tgt[obs]) ** 2)) / 3.0)
    nomove_s_wmse = float(np.sum(weights[:, None] * ((s_src[obs] - s_tgt[obs]) ** 2)) / 3.0)

    pred_c_l2 = float(np.mean(np.linalg.norm(c_hat[obs] - c_tgt[obs], axis=1)))
    nomove_c_l2 = float(np.mean(np.linalg.norm(c_src[obs] - c_tgt[obs], axis=1)))

    out: dict[str, object] = {
        "n_groups_total": int(len(p_tgt)),
        "n_groups_observed_target": int(obs.sum()),
        "n_groups_observed_both": int(obs_both.sum()),
        "pred_center_mse": pred_c_mse,
        "nomove_center_mse": nomove_c_mse,
        "center_mse_delta": pred_c_mse - nomove_c_mse,
        "pred_center_rmse": float(np.sqrt(pred_c_mse)),
        "nomove_center_rmse": float(np.sqrt(nomove_c_mse)),
        "pred_center_l2_mean": pred_c_l2,
        "nomove_center_l2_mean": nomove_c_l2,
        "pred_center_weighted_mse": pred_c_wmse,
        "nomove_center_weighted_mse": nomove_c_wmse,
        "pred_disp_mse": pred_s_mse,
        "nomove_disp_mse": nomove_s_mse,
        "disp_mse_delta": pred_s_mse - nomove_s_mse,
        "pred_disp_rmse": float(np.sqrt(pred_s_mse)),
        "nomove_disp_rmse": float(np.sqrt(nomove_s_mse)),
        "pred_disp_weighted_mse": pred_s_wmse,
        "nomove_disp_weighted_mse": nomove_s_wmse,
    }
    if np.any(obs_both):
        out["pred_center_mse_both"] = float(np.mean((c_hat[obs_both] - c_tgt[obs_both]) ** 2))
        out["nomove_center_mse_both"] = float(np.mean((c_src[obs_both] - c_tgt[obs_both]) ** 2))
    return out


def evaluate_e118_criteria(
    official_arm_summaries: dict[str, dict[str, object]],
    spatial_diag: dict[str, object],
) -> dict[str, object]:
    """Avalia os critérios declarados em docs/E118_T2_HEART_SPATIAL_TOKEN.md."""
    m_inh = official_arm_summaries["M_inherit"]
    m_sp = official_arm_summaries["M_spatial"]

    inh_shape = float(m_inh["blocks"]["shape_scale"]["mean"])
    inh_local = float(m_inh["blocks"]["local_organization"]["mean"])
    inh_expr = float(m_inh["blocks"]["expression_change"]["mean"])
    inh_space_mean = 0.5 * (inh_shape + inh_local)

    sp_shape = float(m_sp["blocks"]["shape_scale"]["mean"])
    sp_local = float(m_sp["blocks"]["local_organization"]["mean"])
    sp_expr = float(m_sp["blocks"]["expression_change"]["mean"])
    sp_space_mean = 0.5 * (sp_shape + sp_local)

    space_delta = sp_space_mean - inh_space_mean
    expr_delta = sp_expr - inh_expr
    c1_pass = bool(space_delta >= 1.0 and expr_delta >= -0.5)

    pred_c_mse = float(spatial_diag["pred_center_mse"])
    nomove_c_mse = float(spatial_diag["nomove_center_mse"])
    c2_pass = bool(pred_c_mse < nomove_c_mse)

    return {
        "posicao_prevista_ajuda": {
            "passed": c1_pass,
            "rule": "mean(shape_scale, local_organization) de M_spatial >= M_inherit + 1.0 e expression_change >= M_inherit - 0.5",
            "m_inherit_space_mean": inh_space_mean,
            "m_spatial_space_mean": sp_space_mean,
            "space_delta": space_delta,
            "m_inherit_expr_mean": inh_expr,
            "m_spatial_expr_mean": sp_expr,
            "expr_delta": expr_delta,
        },
        "movimento_aprendido": {
            "passed": c2_pass,
            "rule": "pred_center_mse < nomove_center_mse em E9.5 -> E10.5",
            "pred_center_mse": pred_c_mse,
            "nomove_center_mse": nomove_c_mse,
            "delta": pred_c_mse - nomove_c_mse,
        },
        "propose_production": bool(c1_pass and c2_pass),
        "all_passed": bool(c1_pass and c2_pass),
    }


def _summarize_selected_arms(
    raw_by_arm: dict[str, dict[int, dict[str, float]]],
    rep_seeds: Sequence[int],
    floor_means: dict[str, float],
    ceiling_means: dict[str, float],
    arms: Sequence[str],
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


def _load_e114_refs(e114_dir: Path) -> dict[str, float]:
    res_path = e114_dir / "results.json"
    if not res_path.exists():
        return dict(DEFAULT_E114_REFERENCES)
    data = json.loads(res_path.read_text(encoding="utf-8"))
    arms = data.get("arms", {})
    out = dict(DEFAULT_E114_REFERENCES)
    for key in ("B1_copy_sfit", "M_g1_sfit"):
        if key in arms and "total_mean" in arms[key]:
            out[key] = float(arms[key]["total_mean"])
    return out


def _resolve_e117_val_arm(
    e117_val_dir: Path,
    arm_override: str | None,
    rep_seeds: Sequence[int],
) -> tuple[str | None, list[Path], dict[str, object] | None, str | None]:
    """Resolve o braço escolhido do E117 e verifica os arquivos de predição por seed."""
    e117_results: dict[str, object] | None = None
    res_path = e117_val_dir / "results.json"
    if res_path.exists():
        e117_results = json.loads(res_path.read_text(encoding="utf-8"))

    chosen_arm = arm_override
    if chosen_arm is None and e117_results is not None:
        crit = e117_results.get("criteria", {})
        if isinstance(crit, dict) and crit.get("chosen_arm"):
            chosen_arm = str(crit["chosen_arm"])

    if not chosen_arm:
        return None, [], None, "braço escolhido do E117 indisponível (results.json ausente ou chosen_arm nulo)"

    paths = [e117_val_dir / "predictions" / f"{chosen_arm}_seed{s}.h5ad" for s in rep_seeds]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        return chosen_arm, paths, None, f"arquivos do E117 ausentes: {missing}"

    e117_arm_summary = None
    if e117_results is not None:
        arms_dict = e117_results.get("arms", {})
        if isinstance(arms_dict, dict) and chosen_arm in arms_dict:
            e117_arm_summary = arms_dict[chosen_arm]
    return chosen_arm, paths, e117_arm_summary, None


def _load_h5ad_for_spatial(
    path: Path,
    expected_genes: np.ndarray,
    default_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    adata = ad.read_h5ad(path)
    try:
        genes = adata.var_names.to_numpy(dtype=str)
        if not np.array_equal(genes, expected_genes):
            raise ValueError(f"Painel de genes incompatível em {path}")
        x = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
        x = np.asarray(x, dtype=np.float32)
        xyz = np.asarray(adata.obsm["spatial_3D"], dtype=np.float32)
        ct = adata.obs["celltype"].to_numpy(dtype=str) if "celltype" in adata.obs else None
        scale_val = float(adata.uns.get("scale", adata.uns.get("s_day", default_scale)))
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()
        del adata
    return x, xyz, ct, scale_val


def _format_val_summary_md(results: dict[str, object]) -> str:
    reg = results["scale_regression"]
    ckpt = results["training"]["checkpoint"]
    crit = results["criteria"]
    sp_diag = results["spatial_transition_diagnostic"]
    e114_refs = results["e114_references"]
    arms_order = list(results["arms_order"])

    lines = [
        "# E118 — Task 2 coração: posição no token do Transformer (`T2:heart:val_extrap`)",
        "",
        f"- **Escala `s_fit`:** `{reg['s_fit']:.6f}` | **`w_sp`:** `{results['w_sp']}` | **Seeds:** `{results['replicate_seeds']}`",
        f"- **Checkpoint Transformer espacial:** época `{ckpt['epoch']}`, val_loss `{ckpt['validation_loss']:.6f}`, "
        f"épocas rodadas `{ckpt['epochs_run']}`",
        f"- **Referências E114 (não rodadas de novo):** `B1_copy_sfit` = `{e114_refs['B1_copy_sfit']:.2f}`, "
        f"`M_g1_sfit` = `{e114_refs['M_g1_sfit']:.2f}`",
        "",
        "## Placar — âncoras oficiais `T2:heart:val_extrap` (média ± dp; 0–100)",
        "",
        "| Braço | Total | Expressão (25%) | Estados (25%) | Forma/escala (25%) | Org. local (25%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in arms_order:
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
        "## Métricas brutas oficiais (média ± dp)",
        "",
        "| Braço | `de_score` | `de_direction` | `mmd_u` | `variogram` | `d2_shape` | `occupancy_dice` | `scale_log_ratio` | `neighborhood_mmd` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in arms_order:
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

    extra_cols = [k for k in EXTRA_RAW_METRICS if k in results["arms"][arms_order[0]]["raw"]]
    if extra_cols:
        header = "| Braço | " + " | ".join(f"`{k}`" for k in extra_cols) + " |"
        sep = "|---|" + "|".join("---:" for _ in extra_cols) + "|"
        lines.extend(["", "## Métricas extras do `veckit` (média ± dp)", "", header, sep])
        for arm in arms_order:
            r = results["arms"][arm]["raw"]
            vals = " | ".join(f"{r[k]['mean']:.4f} ± {r[k]['sd']:.4f}" for k in extra_cols)
            lines.append(f"| `{arm}` | {vals} |")

    r_info = results["r_spatial"]
    lines.extend(["", "## Braço condicional `R_spatial` (E117 + posição prevista)", ""])
    if r_info["ran"]:
        s_r = results["arms"]["R_spatial"]
        lines.append(f"- **Braço E117 base:** `{r_info['chosen_arm']}` | **`R_spatial` total:** `{s_r['total_mean']:.2f}`")
        if r_info.get("e117_baseline_summary") is not None:
            b_e117 = r_info["e117_baseline_summary"]
            lines.append(
                f"- **Comparação contra E117 correspondente:** `{r_info['chosen_arm']}` = `{b_e117['total_mean']:.2f}` "
                f"(Δ total = `{s_r['total_mean'] - b_e117['total_mean']:+.2f}`, "
                f"Δ forma/escala = `{s_r['blocks']['shape_scale']['mean'] - b_e117['blocks']['shape_scale']['mean']:+.2f}`, "
                f"Δ org. local = `{s_r['blocks']['local_organization']['mean'] - b_e117['blocks']['local_organization']['mean']:+.2f}`)"
            )
    else:
        lines.append(f"- **Pulado:** {r_info['reason']}")

    lines.extend([
        "",
        "## Diagnóstico extra E9.5 → E10.5 (somente leitura pós-predições)",
        "",
        f"- **Grupos observados no E10.5:** `{sp_diag['n_groups_observed_target']}/{sp_diag['n_groups_total']}`",
        f"- **Centróide MSE:** previsto = `{sp_diag['pred_center_mse']:.6f}` vs não mover = `{sp_diag['nomove_center_mse']:.6f}` "
        f"(RMSE `{sp_diag['pred_center_rmse']:.4f}` vs `{sp_diag['nomove_center_rmse']:.4f}`)",
        f"- **Dispersão MSE:** previsto = `{sp_diag['pred_disp_mse']:.6f}` vs não mover = `{sp_diag['nomove_disp_mse']:.6f}` "
        f"(RMSE `{sp_diag['pred_disp_rmse']:.4f}` vs `{sp_diag['nomove_disp_rmse']:.4f}`)",
        "",
        "## Critérios declarados",
        "",
    ])
    c1 = crit["posicao_prevista_ajuda"]
    c2 = crit["movimento_aprendido"]
    lines.extend([
        f"- **1. Posição prevista ajuda:** **{'PASSOU' if c1['passed'] else 'FALHOU'}** "
        f"(Δ espaço = `{c1['space_delta']:+.2f}`, Δ expressão = `{c1['expr_delta']:+.2f}`)",
        f"- **2. Movimento aprendido:** **{'PASSOU' if c2['passed'] else 'FALHOU'}** "
        f"(MSE centróide previsto `{c2['pred_center_mse']:.6f}` vs não mover `{c2['nomove_center_mse']:.6f}`)",
        f"- **Propor produção (`prod`):** **{'SIM' if crit['propose_production'] else 'NÃO'}**",
        "",
    ])
    return "\n".join(lines)


def run_val(args: argparse.Namespace) -> None:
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

    val_dir = args.output_dir / "val"
    val_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else args.device if args.device != "auto" else "cpu"
    )
    t_start = time.time()
    timings: dict[str, float] = {}
    log = lambda msg: print(f"[{time.time() - t_start:7.1f}s] [val] {msg}", flush=True)

    target_path = args.e114_dir / "target.h5ad"
    ref_path = args.e114_dir / "reference.h5ad"
    if not target_path.exists() or not ref_path.exists():
        raise FileNotFoundError(f"target.h5ad ou reference.h5ad ausente em {args.e114_dir}")

    train_stages = build_train_stages(args.e825, args.e85, args.e875, args.e95)
    config_payload = vars(args) | {
        "subcommand": "val",
        "replicate_seeds": list(rep_seeds),
        "arms_base": list(VAL_ARMS_BASE),
        "gamma": 1.0,
        "beta": 0.0,
        "architecture": "small",
        "train_stages": [{"name": s["name"], "stage": s["stage"], "path": str(s["path"])} for s in train_stages],
    }
    (val_dir / "config.json").write_text(json.dumps(config_payload, indent=2, default=str) + "\n", encoding="utf-8")

    # 1. Carregamento dos 4 estágios de treino, referencial canônico por estágio e partição 90/10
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
    canon_tr_list: list[np.ndarray] = []
    canon_val_list: list[np.ndarray] = []
    stage_meta: list[dict[str, object]] = []

    x95_full: np.ndarray | None = None
    xyz95_full: np.ndarray | None = None
    canon95_full: np.ndarray | None = None
    frame95: tuple[np.ndarray, np.ndarray, float] | None = None

    for st in train_stages:
        x_st, xyz_st, ct_st, genes_st = _load_t2_stage(Path(st["path"]))
        if genes is None:
            genes = genes_st
            if len(genes) != 500 or not np.array_equal(genes, genes_e105):
                raise ValueError("Painel de genes incompatível ou diferente de 500 genes")
        elif not np.array_equal(genes, genes_st):
            raise ValueError(f"Painel de genes incompatível em {st['name']}")

        mu_st, R_st, rms_st = canonical_frame(xyz_st)
        canon_st = apply_canonical_frame(xyz_st, mu_st, R_st, rms_st)
        tr_idx, val_idx = split_train_val(len(x_st), seed=args.split_seed, train_frac=0.9)

        x_tr_list.append(x_st[tr_idx])
        x_val_list.append(x_st[val_idx])
        canon_tr_list.append(canon_st[tr_idx])
        canon_val_list.append(canon_st[val_idx])
        stage_meta.append({
            "name": st["name"],
            "stage": st["stage"],
            "path": str(st["path"]),
            "n_total": int(len(x_st)),
            "n_train": int(len(tr_idx)),
            "n_val": int(len(val_idx)),
            "rms": rms_st,
            "det_R": float(np.linalg.det(R_st)),
        })
        if st["name"] == "E9.5":
            x95_full = x_st
            xyz95_full = xyz_st
            canon95_full = canon_st
            frame95 = (mu_st, R_st, rms_st)
        else:
            del x_st, xyz_st
        del ct_st

    assert genes is not None and x95_full is not None and xyz95_full is not None
    assert canon95_full is not None and frame95 is not None
    genes_sha = hashlib.sha256("\n".join(genes).encode()).hexdigest()
    timings["load_and_split_s"] = round(time.time() - t0, 2)
    log(
        "estágios de treino carregados (90/10, frame canônico por estágio): "
        + ", ".join(f"{m['name']}({m['n_train']}/{m['n_val']})" for m in stage_meta)
    )

    # 2. Normalização, AE e decoder Ridge
    t0 = time.time()
    mean, scale = fit_gene_standardization(x_tr_list)
    normalize = lambda arr: ((arr - mean) / scale).astype(np.float32)

    per_stage_emb = args.max_embedding_cells // len(train_stages)
    rng_emb = np.random.default_rng(args.seed)
    emb_indices = [
        np.sort(rng_emb.choice(len(x_tr), min(per_stage_emb, len(x_tr)), replace=False))
        for x_tr in x_tr_list
    ]
    encoder = build_encoder(
        "autoencoder", args.landmarks, args.latent_dim, args.ae_kernel_gamma, args.ridge, args.seed,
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

    # 3. K-means (K=32, seed 42)
    t0 = time.time()
    z_kmeans = np.concatenate([z_tr[idx] for z_tr, idx in zip(z_tr_list, emb_indices)], axis=0)
    clusterer = MiniBatchKMeans(
        n_clusters=args.groups, random_state=args.seed, n_init=5, batch_size=512,
    ).fit(z_kmeans)
    del z_kmeans
    timings["kmeans_s"] = round(time.time() - t0, 2)

    # 4. SpatialGroupTransitionTransformer (small, 3 transições)
    t0 = time.time()
    pairs_train, pairs_val = build_spatial_temporal_transitions(
        z_tr_list,
        canon_tr_list,
        z_val_list,
        canon_val_list,
        clusterer,
        train_pairs_per_transition=args.train_pairs_per_transition,
        val_pairs_per_transition=args.val_pairs_per_transition,
        train_pair_cells=args.train_pair_cells,
        val_pair_cells=args.val_pair_cells,
        expected_stages=4,
    )
    fit_args = SimpleNamespace(
        model_seed=args.model_seed,
        latent_dim=args.latent_dim,
        groups=args.groups,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        patience=args.patience,
        output_dir=val_dir,
    )
    model, ckpt_info = fit_multi_spatial(pairs_train, pairs_val, fit_args, device, w_sp=args.w_sp)
    history = json.loads((val_dir / "small_spatial_history.json").read_text(encoding="utf-8"))
    timings["transformer_s"] = round(time.time() - t0, 2)
    log(
        f"transformer espacial treinado ({len(pairs_train)} pares treino, {len(pairs_val)} val, "
        f"w_sp={args.w_sp}): {ckpt_info} ({timings['transformer_s']:.1f}s)"
    )

    # 5. Escala s_fit
    scale_reg = fit_log_rms_scale(
        [float(m["stage"]) for m in stage_meta],
        [float(m["rms"]) for m in stage_meta],
        dt=1.0,
    )
    s_fit = float(args.scale) if args.scale is not None else float(scale_reg["s_fit"])
    log(f"escala s_fit = {s_fit:.6f}")

    # 6. Geração (M_inherit, M_spatial, M_spatial_center) + R_spatial (se E117 existir)
    t0 = time.time()
    sup95_tr = group_support_of(x_tr_list[3], clusterer.predict(z_tr_list[3]), args.groups)
    del x_tr_list, x_val_list, z_tr_list, z_val_list, canon_tr_list, canon_val_list

    _, R95, rms95 = frame95
    pred_dir = val_dir / "predictions"
    pred_paths: dict[str, dict[int, Path]] = {arm: {} for arm in VAL_ARMS_BASE}
    contracts: dict[str, dict[str, object]] = {}
    rollout_infos: dict[str, object] = {}

    pred95_ref: dict[str, np.ndarray] | None = None
    input_state95_ref: dict[str, np.ndarray] | None = None

    for rep_seed in rep_seeds:
        x_m, g_m, info_m, sel_m, pred_m, input_state_m = spatial_rollout_step(
            model,
            encoder,
            normalize,
            clusterer,
            x95_full,
            canon95_full,
            sup95_tr,
            args.n_out,
            rep_seed,
            1.0,
            0.0,
            args.groups,
            device,
        )
        rollout_infos[str(rep_seed)] = info_m
        if pred95_ref is None:
            pred95_ref = pred_m
            input_state95_ref = input_state_m

        xyz_inherit = inherit_positions(xyz95_full, sel_m, scale=s_fit)
        xyz_spatial = apply_spatial_group_transform(
            canon95_full[sel_m], g_m, input_state_m, pred_m, rms_src=rms95, scale=s_fit, use_dispersion=True,
        )
        xyz_center = apply_spatial_group_transform(
            canon95_full[sel_m], g_m, input_state_m, pred_m, rms_src=rms95, scale=s_fit, use_dispersion=False,
        )
        for arm, xyz_arm in (
            ("M_inherit", xyz_inherit),
            ("M_spatial", xyz_spatial),
            ("M_spatial_center", xyz_center),
        ):
            p_out = pred_dir / f"{arm}_seed{rep_seed}.h5ad"
            pred_paths[arm][rep_seed] = p_out
            contracts[f"{arm}_seed{rep_seed}"] = _save_t2_h5ad(
                p_out,
                x_m,
                xyz_arm,
                genes,
                [f"{arm}_{rep_seed}_{i}" for i in range(args.n_out)],
                obs={"group_id": g_m.astype(str)},
                uns={
                    "experiment": "E118",
                    "subcommand": "val",
                    "arm": arm,
                    "seed": rep_seed,
                    "gamma": 1.0,
                    "scale": s_fit,
                    "w_sp": args.w_sp,
                },
            )
        del x_m

    assert pred95_ref is not None and input_state95_ref is not None
    del x95_full, xyz95_full, canon95_full

    chosen_arm, e117_paths, e117_arm_summary, e117_skip_reason = _resolve_e117_val_arm(
        args.e117_val_dir, args.e117_arm, rep_seeds,
    )
    arms_order = list(VAL_ARMS_BASE)
    r_spatial_meta: dict[str, object]
    if e117_skip_reason is None:
        pred_paths["R_spatial"] = {}
        r_cell_counts: list[int] = []
        for rep_seed, e117_p in zip(rep_seeds, e117_paths):
            x_r, xyz_r, ct_r, s_r = _load_h5ad_for_spatial(e117_p, genes, s_fit)
            if not np.isfinite(s_r) or s_r <= 0.0:
                raise ValueError(f"Escala inválida em {e117_p}: {s_r}")
            g_r = clusterer.predict(encoder.transform(normalize(x_r)))
            z_canon_r = ((xyz_r.astype(np.float64) / s_r) @ R95 / rms95).astype(np.float32)
            xyz_r_sp = apply_spatial_group_transform(
                z_canon_r, g_r, input_state95_ref, pred95_ref, rms_src=rms95, scale=s_fit, use_dispersion=True,
            )
            obs_r: dict[str, object] = {"group_id": g_r.astype(str)}
            if ct_r is not None:
                obs_r["celltype"] = ct_r
            p_out = pred_dir / f"R_spatial_seed{rep_seed}.h5ad"
            pred_paths["R_spatial"][rep_seed] = p_out
            contracts[f"R_spatial_seed{rep_seed}"] = _save_t2_h5ad(
                p_out,
                x_r,
                xyz_r_sp,
                genes,
                [f"R_spatial_{rep_seed}_{i}" for i in range(len(x_r))],
                obs=obs_r,
                uns={
                    "experiment": "E118",
                    "subcommand": "val",
                    "arm": "R_spatial",
                    "e117_arm": chosen_arm,
                    "seed": rep_seed,
                    "scale": s_fit,
                },
            )
            r_cell_counts.append(int(len(x_r)))
            del x_r, xyz_r
        arms_order.append("R_spatial")
        r_spatial_meta = {
            "ran": True,
            "chosen_arm": chosen_arm,
            "e117_paths": [str(p) for p in e117_paths],
            "n_cells_per_seed": r_cell_counts,
            "e117_baseline_summary": e117_arm_summary,
        }
        log(f"R_spatial gerado a partir de E117 ({chosen_arm})")
    else:
        r_spatial_meta = {
            "ran": False,
            "chosen_arm": chosen_arm,
            "reason": e117_skip_reason,
        }
        log(f"R_spatial pulado: {e117_skip_reason}")

    timings["generation_s"] = round(time.time() - t0, 2)

    # 7. Placar via veckit.score("T2", ...)
    t0 = time.time()
    raw_by_arm: dict[str, dict[int, dict[str, float]]] = {arm: {} for arm in arms_order}
    for arm in arms_order:
        for rep_seed in rep_seeds:
            res = veckit.score(
                "T2",
                input=pred_paths[arm][rep_seed],
                target=target_path,
                reference=ref_path,
                setting="heart",
                seed=0,
            )
            raw_by_arm[arm][rep_seed] = res["metrics"]
    timings["scoring_s"] = round(time.time() - t0, 2)

    official_arm_summaries, official_replicates_out = _summarize_selected_arms(
        raw_by_arm, rep_seeds, OFFICIAL_VAL_EXTRAP_FLOOR, OFFICIAL_VAL_EXTRAP_CEILING, arms_order,
    )

    # 8. Diagnóstico extra em E10.5 (somente leitura, após todas as predições e placar)
    t0 = time.time()
    x105, xyz105, _, _ = _load_t2_stage(args.e105)
    z105 = encoder.transform(normalize(x105))
    mu105, R105, rms105 = canonical_frame(xyz105)
    canon105 = apply_canonical_frame(xyz105, mu105, R105, rms105)
    state105, _, _ = spatial_group_state(z105, canon105, clusterer)
    del x105, xyz105, z105, canon105
    spatial_diag = compute_spatial_transition_diagnostics(input_state95_ref, pred95_ref, state105)
    spatial_diag["rms_e105_diag"] = rms105
    spatial_diag["det_R_e105"] = float(np.linalg.det(R105))
    timings["e105_diag_s"] = round(time.time() - t0, 2)
    timings["total_s"] = round(time.time() - t_start, 2)

    criteria = evaluate_e118_criteria(official_arm_summaries, spatial_diag)
    e114_refs = _load_e114_refs(args.e114_dir)

    results: dict[str, object] = {
        "experiment": "E118",
        "subcommand": "val",
        "task": "T2_heart_spatial_token",
        "quick": bool(args.quick),
        "genes_count": int(len(genes)),
        "genes_sha256": genes_sha,
        "w_sp": float(args.w_sp),
        "replicate_seeds": list(rep_seeds),
        "arms_order": arms_order,
        "train_stages": stage_meta,
        "embedding_cells": int(emb_total),
        "scale_regression": scale_reg | {"s_used": s_fit},
        "e114_references": e114_refs,
        "official_anchors": {
            "panel": "T2:heart:val_extrap",
            "floor": OFFICIAL_VAL_EXTRAP_FLOOR,
            "ceiling": OFFICIAL_VAL_EXTRAP_CEILING,
        },
        "arms": official_arm_summaries,
        "replicates": official_replicates_out,
        "r_spatial": r_spatial_meta,
        "spatial_transition_diagnostic": spatial_diag,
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
    (val_dir / "results.json").write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    summary_md = _format_val_summary_md(results)
    (val_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    log("resumo:\n" + summary_md)


def _resolve_e117_prod_file(e117_dir: Path, override: Path | None) -> Path | None:
    if override is not None:
        return override if override.exists() else None
    matches = sorted(e117_dir.glob("heart_v2_a*.h5ad"))
    return matches[0] if matches else None


def run_prod(args: argparse.Namespace) -> None:
    if args.quick:
        args.max_embedding_cells_per_stage = 1000
        args.max_decoder_cells_per_stage = 2000
        args.ae_epochs = 5
        args.train_pairs_per_transition = 2
        args.val_pairs_per_transition = 1
        args.train_pair_cells = 256
        args.val_pair_cells = 128
        args.epochs = 10
        args.patience = 5
        args.n_out = 1000

    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else args.device if args.device != "auto" else "cpu"
    )
    t_start = time.time()
    timings: dict[str, float] = {}
    log = lambda msg: print(f"[{time.time() - t_start:7.1f}s] [prod] {msg}", flush=True)

    panel_genes = load_panel_genes(args.panel)
    if len(panel_genes) != 500:
        raise ValueError(f"Esperados 500 genes no painel do coração; recebido {len(panel_genes)}")
    genes_sha = hashlib.sha256("\n".join(panel_genes).encode()).hexdigest()

    stages = build_heart_prod_stages(args.e825, args.e85, args.e875, args.e95, args.e105)

    # 1. Carregamento dos 5 estágios (alinhados ao painel) + referencial canônico por estágio + partição 90/10
    t0 = time.time()
    x_tr_list: list[np.ndarray] = []
    x_val_list: list[np.ndarray] = []
    canon_tr_list: list[np.ndarray] = []
    canon_val_list: list[np.ndarray] = []
    stage_meta: list[dict[str, object]] = []
    discarded_by_stage: dict[str, list[str]] = {}

    x105_full: np.ndarray | None = None
    canon105_full: np.ndarray | None = None
    frame105: tuple[np.ndarray, np.ndarray, float] | None = None

    for st in stages:
        x_st, xyz_st, _, genes_st = _load_t2_stage(Path(st["path"]))
        x_st, discarded = select_panel_genes(x_st, genes_st, panel_genes)
        discarded_by_stage[str(st["name"])] = discarded

        mu_st, R_st, rms_st = canonical_frame(xyz_st)
        canon_st = apply_canonical_frame(xyz_st, mu_st, R_st, rms_st)
        tr_idx, val_idx = split_train_val(len(x_st), seed=args.split_seed, train_frac=0.9)

        x_tr_list.append(x_st[tr_idx])
        x_val_list.append(x_st[val_idx])
        canon_tr_list.append(canon_st[tr_idx])
        canon_val_list.append(canon_st[val_idx])
        stage_meta.append({
            "name": st["name"],
            "stage": st["stage"],
            "path": str(st["path"]),
            "n_total": int(len(x_st)),
            "n_train": int(len(tr_idx)),
            "n_val": int(len(val_idx)),
            "rms": rms_st,
            "det_R": float(np.linalg.det(R_st)),
            "discarded_genes": discarded,
        })
        if st["name"] == "E10.5":
            x105_full = x_st
            canon105_full = canon_st
            frame105 = (mu_st, R_st, rms_st)
        else:
            del x_st
        del xyz_st

    assert x105_full is not None and canon105_full is not None and frame105 is not None
    timings["load_and_split_s"] = round(time.time() - t0, 2)
    log(
        "estágios carregados (90/10, 500 genes, frame canônico): "
        + ", ".join(f"{m['name']}({m['n_train']}/{m['n_val']})" for m in stage_meta)
    )

    # 2. Padronização, AE, decoder Ridge (até 60.000/estágio) e K-means 32
    t0 = time.time()
    mean, scale = fit_gene_standardization(x_tr_list)
    normalize = lambda arr: ((arr - mean) / scale).astype(np.float32)

    rng_emb = np.random.default_rng(args.seed)
    emb_indices = [
        np.sort(rng_emb.choice(len(x_tr), min(args.max_embedding_cells_per_stage, len(x_tr)), replace=False))
        for x_tr in x_tr_list
    ]
    encoder = build_encoder(
        "autoencoder", args.landmarks, args.latent_dim, args.ae_kernel_gamma, args.ridge, args.seed,
        hidden=args.ae_hidden, epochs=args.ae_epochs, layers=args.ae_layers,
        noise=args.ae_noise, lr=args.ae_lr, dropout=args.ae_dropout,
    )
    emb_input = np.concatenate([normalize(x_tr[idx]) for x_tr, idx in zip(x_tr_list, emb_indices)], axis=0)
    encoder.fit_embedding(emb_input)
    del emb_input

    z_tr_list = [encoder.transform(normalize(x_tr)) for x_tr in x_tr_list]
    z_val_list = [encoder.transform(normalize(x_val)) for x_val in x_val_list]

    stage_names = [str(st["name"]) for st in stages]
    z_dec_list, x_dec_list, decoder_sampling = sample_decoder_blocks(
        z_tr_list, x_tr_list, stage_names, args.max_decoder_cells_per_stage, seed=args.seed,
    )
    encoder.fit_decoder(z_dec_list, x_dec_list)
    del z_dec_list, x_dec_list
    timings["autoencoder_s"] = round(time.time() - t0, 2)
    emb_total = sum(len(idx) for idx in emb_indices)

    t0 = time.time()
    z_kmeans = np.concatenate([z_tr[idx] for z_tr, idx in zip(z_tr_list, emb_indices)], axis=0)
    clusterer = MiniBatchKMeans(
        n_clusters=args.groups, random_state=args.seed, n_init=5, batch_size=512,
    ).fit(z_kmeans)
    del z_kmeans
    timings["kmeans_s"] = round(time.time() - t0, 2)

    # 3. SpatialGroupTransitionTransformer (4 transições: E8.25->E8.5->E8.75->E9.5->E10.5)
    t0 = time.time()
    pairs_train, pairs_val = build_spatial_temporal_transitions(
        z_tr_list,
        canon_tr_list,
        z_val_list,
        canon_val_list,
        clusterer,
        train_pairs_per_transition=args.train_pairs_per_transition,
        val_pairs_per_transition=args.val_pairs_per_transition,
        train_pair_cells=args.train_pair_cells,
        val_pair_cells=args.val_pair_cells,
        expected_stages=5,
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
    model, ckpt_info = fit_multi_spatial(pairs_train, pairs_val, fit_args, device, w_sp=args.w_sp)
    history = json.loads((args.output_dir / "small_spatial_history.json").read_text(encoding="utf-8"))
    timings["transformer_s"] = round(time.time() - t0, 2)
    log(
        f"transformer espacial treinado ({len(pairs_train)} pares treino, {len(pairs_val)} val): "
        f"{ckpt_info} ({timings['transformer_s']:.1f}s)"
    )

    sup105_tr = group_support_of(x_tr_list[4], clusterer.predict(z_tr_list[4]), args.groups)
    del x_tr_list, x_val_list, z_tr_list, z_val_list, canon_tr_list, canon_val_list

    # 4. Escala s_day = rms(E10.5) / rms(E9.5)
    rms_e95 = float(stage_meta[3]["rms"])
    rms_e105 = float(stage_meta[4]["rms"])
    s_day = float(args.scale) if args.scale is not None else float(rms_e105 / rms_e95)
    log(f"escala s_day = {s_day:.6f}")

    # 5. Geração de heart_sp.h5ad e (condicionalmente) heart_v2_sp.h5ad
    t0 = time.time()
    _, R105, rms105 = frame105
    diag_tgt = args.e116_heart_dir / "diagnostic_target.h5ad"
    diag_ref = args.e116_heart_dir / "diagnostic_reference.h5ad"
    has_diag = diag_tgt.exists() and diag_ref.exists()

    file_entries: dict[str, dict[str, object]] = {}

    x_sp, g_sp, info_sp, sel_sp, pred_105, input_state_105 = spatial_rollout_step(
        model,
        encoder,
        normalize,
        clusterer,
        x105_full,
        canon105_full,
        sup105_tr,
        args.n_out,
        args.seed,
        1.0,
        0.0,
        args.groups,
        device,
    )
    xyz_sp = apply_spatial_group_transform(
        canon105_full[sel_sp], g_sp, input_state_105, pred_105, rms_src=rms105, scale=s_day, use_dispersion=True,
    )
    sp_path = args.output_dir / "heart_sp.h5ad"
    sp_contract = _save_t2_h5ad(
        sp_path,
        x_sp,
        xyz_sp,
        panel_genes,
        [f"heart_sp_{i}" for i in range(args.n_out)],
        obs={"group_id": g_sp.astype(str)},
        uns={
            "experiment": "E118",
            "subcommand": "prod",
            "candidate": "heart_sp",
            "seed": args.seed,
            "gamma": 1.0,
            "s_day": s_day,
            "w_sp": args.w_sp,
        },
        min_cells=HEART_MIN_CELLS,
        max_cells=HEART_MAX_CELLS,
    )
    del x_sp, x105_full, canon105_full
    sp_diag = (
        run_veckit_diagnostic(sp_path, diag_tgt, diag_ref, setting="heart")
        if has_diag
        else {"note": "arquivos diagnósticos ausentes; pulado", "all_finite": None}
    )
    file_entries["heart_sp"] = {
        "path": str(sp_path),
        "sha256": _file_sha256(sp_path),
        "n_cells": int(args.n_out),
        "n_genes": int(len(panel_genes)),
        "genes_sha256": genes_sha,
        "rms_coords": compute_rms(xyz_sp),
        "contract": sp_contract,
        "generation_info": info_sp,
        "veckit_diagnostic": sp_diag,
    }
    log(f"heart_sp.h5ad gerado: n={args.n_out}, rms={file_entries['heart_sp']['rms_coords']:.2f}")

    e117_prod_path = _resolve_e117_prod_file(args.e117_dir, args.e117_prod)
    v2_sp_status: dict[str, object]
    if e117_prod_path is not None:
        x_v2, xyz_v2, ct_v2, s_v2 = _load_h5ad_for_spatial(e117_prod_path, panel_genes, s_day)
        if not np.isfinite(s_v2) or s_v2 <= 0.0:
            raise ValueError(f"Escala inválida em {e117_prod_path}: {s_v2}")
        g_v2 = clusterer.predict(encoder.transform(normalize(x_v2)))
        z_canon_v2 = ((xyz_v2.astype(np.float64) / s_v2) @ R105 / rms105).astype(np.float32)
        xyz_v2_sp = apply_spatial_group_transform(
            z_canon_v2, g_v2, input_state_105, pred_105, rms_src=rms105, scale=s_day, use_dispersion=True,
        )
        obs_v2: dict[str, object] = {"group_id": g_v2.astype(str)}
        if ct_v2 is not None:
            obs_v2["celltype"] = ct_v2
        v2_sp_path = args.output_dir / "heart_v2_sp.h5ad"
        v2_contract = _save_t2_h5ad(
            v2_sp_path,
            x_v2,
            xyz_v2_sp,
            panel_genes,
            [f"heart_v2_sp_{i}" for i in range(len(x_v2))],
            obs=obs_v2,
            uns={
                "experiment": "E118",
                "subcommand": "prod",
                "candidate": "heart_v2_sp",
                "source_e117": str(e117_prod_path),
                "seed": args.seed,
                "s_day": s_day,
                "w_sp": args.w_sp,
            },
            min_cells=HEART_MIN_CELLS,
            max_cells=HEART_MAX_CELLS,
        )
        v2_diag = (
            run_veckit_diagnostic(v2_sp_path, diag_tgt, diag_ref, setting="heart")
            if has_diag
            else {"note": "arquivos diagnósticos ausentes; pulado", "all_finite": None}
        )
        file_entries["heart_v2_sp"] = {
            "path": str(v2_sp_path),
            "sha256": _file_sha256(v2_sp_path),
            "source_e117": str(e117_prod_path),
            "n_cells": int(len(x_v2)),
            "n_genes": int(len(panel_genes)),
            "genes_sha256": genes_sha,
            "rms_coords": compute_rms(xyz_v2_sp),
            "contract": v2_contract,
            "veckit_diagnostic": v2_diag,
        }
        v2_sp_status = {"generated": True, "source_e117": str(e117_prod_path)}
        del x_v2, xyz_v2
        log(f"heart_v2_sp.h5ad gerado a partir de {e117_prod_path.name}")
    else:
        v2_sp_status = {
            "generated": False,
            "reason": f"nenhum arquivo heart_v2_a*.h5ad encontrado em {args.e117_dir}",
        }
        log(f"heart_v2_sp.h5ad pulado: {v2_sp_status['reason']}")

    timings["generation_s"] = round(time.time() - t0, 2)
    timings["total_s"] = round(time.time() - t_start, 2)

    prod_config = vars(args) | {
        "subcommand": "prod",
        "panel_genes_count": int(len(panel_genes)),
        "genes_sha256": genes_sha,
        "limits": {"min_cells": HEART_MIN_CELLS, "max_cells": HEART_MAX_CELLS},
        "gamma": 1.0,
        "beta": 0.0,
        "s_day": s_day,
        "architecture": "small",
        "stages": [{"name": s["name"], "stage": s["stage"], "path": str(s["path"])} for s in stages],
    }
    cfg_path = args.output_dir / "config.json"
    cfg_path.write_text(json.dumps(prod_config, indent=2, default=str) + "\n", encoding="utf-8")

    manifest = {
        "experiment": "E118",
        "subcommand": "prod",
        "quick": bool(args.quick),
        "config": prod_config,
        "train_stages": stage_meta,
        "embedding_cells": int(emb_total),
        "decoder_cells_per_stage": decoder_sampling,
        "discarded_genes_by_stage": discarded_by_stage,
        "rms_e95": rms_e95,
        "rms_e105": rms_e105,
        "s_day": s_day,
        "training": {
            "checkpoint": ckpt_info,
            "history_summary": {
                "epochs_run": len(history),
                "first_epoch": history[0],
                "best_epoch": history[int(ckpt_info["epoch"])],
                "last_epoch": history[-1],
            },
        },
        "heart_v2_sp_status": v2_sp_status,
        "files": file_entries,
        "timings_s": timings,
    }
    man_path = args.output_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    log(f"concluído; manifest={man_path}, config={cfg_path}")


def _add_shared_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--e825", type=Path, default=Path("data/T2/E8.25_late.h5ad"))
    parser.add_argument("--e85", type=Path, default=Path("data/T2/E8.5.h5ad"))
    parser.add_argument("--e875", type=Path, default=Path("data/T2/E8.75.h5ad"))
    parser.add_argument("--e95", type=Path, default=Path("data/T2/E9.5.h5ad"))
    parser.add_argument("--e105", type=Path, default=Path("data/T2/E10.5.h5ad"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/t2/E118"))
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-seed", type=int, default=53)
    parser.add_argument("--landmarks", type=int, default=256)
    parser.add_argument("--latent-dim", type=int, default=48)
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument("--gamma", dest="ae_kernel_gamma", type=float, default=0.002)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--ae-hidden", type=int, default=256)
    parser.add_argument("--ae-epochs", type=int, default=200)
    parser.add_argument("--ae-layers", type=int, default=1)
    parser.add_argument("--ae-noise", type=float, default=0.0)
    parser.add_argument("--ae-lr", type=float, default=1e-3)
    parser.add_argument("--ae-dropout", type=float, default=0.0)
    parser.add_argument("--train-pairs-per-transition", type=int, default=8)
    parser.add_argument("--val-pairs-per-transition", type=int, default=2)
    parser.add_argument("--train-pair-cells", type=int, default=1024)
    parser.add_argument("--val-pair-cells", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--w-sp", type=float, default=1.0, help="Peso da perda espacial na spatial_state_loss")
    parser.add_argument("--scale", type=float, default=None, help="Override da escala espacial")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--quick", action="store_true", help="Modo rápido para teste")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    pv = subparsers.add_parser("val", help="Validação temporal T2:heart:val_extrap (E8.25..E9.5 -> E10.5)")
    _add_shared_model_args(pv)
    pv.add_argument("--e114-dir", type=Path, default=Path("outputs/t2/E114"))
    pv.add_argument("--e117-val-dir", type=Path, default=Path("outputs/t2/E117/val"))
    pv.add_argument("--e117-arm", type=str, default=None, help="Override do braço escolhido do E117 para R_spatial")
    pv.add_argument("--max-embedding-cells", type=int, default=40000)
    pv.add_argument("--n-out", type=int, default=16786)
    pv.set_defaults(func=run_val)

    pp = subparsers.add_parser("prod", help="Produção E12.5 do coração com modelo espacial")
    _add_shared_model_args(pp)
    pp.add_argument("--panel", type=Path, default=Path("data/T2/panels/T2__heart__test_extrap.genes.txt"))
    pp.add_argument("--e116-heart-dir", type=Path, default=Path("outputs/t2/E116/heart"))
    pp.add_argument("--e117-dir", type=Path, default=Path("outputs/t2/E117"))
    pp.add_argument("--e117-prod", type=Path, default=None, help="Override de heart_v2_a*.h5ad do E117")
    pp.add_argument("--max-embedding-cells-per-stage", type=int, default=10000)
    pp.add_argument("--max-decoder-cells-per-stage", type=int, default=60000)
    pp.add_argument("--n-out", type=int, default=11547)
    pp.set_defaults(func=run_prod)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
