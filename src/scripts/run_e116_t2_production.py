"""E116 — Task 2: geração dos arquivos candidatos de submissão (coração E12.5 e embrião E7.75).

Dois subcomandos independentes (`heart` e `embryo`):
    uv run --no-sync python -m src.scripts.run_e116_t2_production heart
    uv run --no-sync python -m src.scripts.run_e116_t2_production embryo
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import veckit
from sklearn.cluster import MiniBatchKMeans

from src.approaches.population_transformer.nonlinear_pca import build_encoder
from src.scripts.run_e028_official_only import seed_all
from src.scripts.run_e075_rollout_e125 import fit_multi, group_support_of, rollout_step
from src.scripts.run_e113_t2_heart_v0 import (
    _load_t2_stage,
    _save_t2_h5ad,
    compute_rms,
    inherit_positions,
)
from src.scripts.run_e114_t2_heart_temporal import build_temporal_transitions, split_train_val
from src.scripts.run_e115_t2_embryo_interp import (
    compute_interpolated_scale,
    mix_cells_prediction,
    select_panel_genes,
)

HEART_MIN_CELLS = 1000
HEART_MAX_CELLS = 34641
EMBRYO_MIN_CELLS = 1000
EMBRYO_MAX_CELLS = 5000


def load_panel_genes(panel_path: Path) -> np.ndarray:
    """Lê a lista oficial de genes de um arquivo de painel (um gene por linha)."""
    lines = [line.strip() for line in Path(panel_path).read_text(encoding="utf-8").splitlines()]
    genes = [line for line in lines if line]
    if not genes:
        raise ValueError(f"Painel vazio em {panel_path}")
    arr = np.asarray(genes, dtype=str)
    if len(np.unique(arr)) != len(arr):
        raise ValueError(f"Painel contém genes duplicados: {panel_path}")
    return arr


def build_heart_prod_stages(
    e825_path: Path = Path("data/T2/E8.25_late.h5ad"),
    e85_path: Path = Path("data/T2/E8.5.h5ad"),
    e875_path: Path = Path("data/T2/E8.75.h5ad"),
    e95_path: Path = Path("data/T2/E9.5.h5ad"),
    e105_path: Path = Path("data/T2/E10.5.h5ad"),
) -> tuple[dict[str, object], ...]:
    """Monta os 5 estágios ordenados de produção do coração (E8.25..E10.5)."""
    return (
        {"name": "E8.25", "stage": 8.25, "path": Path(e825_path)},
        {"name": "E8.5", "stage": 8.5, "path": Path(e85_path)},
        {"name": "E8.75", "stage": 8.75, "path": Path(e875_path)},
        {"name": "E9.5", "stage": 9.5, "path": Path(e95_path)},
        {"name": "E10.5", "stage": 10.5, "path": Path(e105_path)},
    )


def fit_gene_standardization(
    x_blocks: Sequence[np.ndarray],
    chunk_size: int = 20000,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula média e desvio padrão (+ 1e-4) por gene em blocos, sem concatenar matrizes."""
    if not x_blocks:
        raise ValueError("x_blocks não pode ser vazio")
    total = sum(len(x) for x in x_blocks)
    if total <= 0:
        raise ValueError("x_blocks não contém células")
    n_genes = int(x_blocks[0].shape[1])
    sum_x = np.zeros(n_genes, dtype=np.float64)
    for x in x_blocks:
        if x.ndim != 2 or x.shape[1] != n_genes:
            raise ValueError(f"Shape incompatível em x_blocks: {x.shape}, esperado (*, {n_genes})")
        for start in range(0, len(x), chunk_size):
            sum_x += x[start : start + chunk_size].sum(axis=0, dtype=np.float64)
    mean64 = sum_x / float(total)

    sum_sq = np.zeros(n_genes, dtype=np.float64)
    for x in x_blocks:
        for start in range(0, len(x), chunk_size):
            diff = x[start : start + chunk_size].astype(np.float64) - mean64
            sum_sq += np.square(diff).sum(axis=0)
    std64 = np.sqrt(sum_sq / float(total))
    return mean64.astype(np.float32), (std64 + 1e-4).astype(np.float32)


def sample_decoder_blocks(
    z_tr_list: Sequence[np.ndarray],
    x_tr_list: Sequence[np.ndarray],
    stage_names: Sequence[str],
    max_cells_per_stage: int,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, dict[str, int | bool]]]:
    """Limita as células por estágio passadas ao fit_decoder para controlar uso de memória."""
    if not (len(z_tr_list) == len(x_tr_list) == len(stage_names)):
        raise ValueError("z_tr_list, x_tr_list e stage_names devem ter o mesmo tamanho")
    rng = np.random.default_rng(seed)
    z_out: list[np.ndarray] = []
    x_out: list[np.ndarray] = []
    info: dict[str, dict[str, int | bool]] = {}
    for name, z_tr, x_tr in zip(stage_names, z_tr_list, x_tr_list):
        n_avail = int(len(x_tr))
        if max_cells_per_stage > 0 and n_avail > max_cells_per_stage:
            idx = np.sort(rng.choice(n_avail, max_cells_per_stage, replace=False))
            z_out.append(z_tr[idx])
            x_out.append(x_tr[idx])
            info[str(name)] = {
                "available_train": n_avail,
                "used_for_decoder": int(max_cells_per_stage),
                "subsampled": True,
            }
        else:
            z_out.append(z_tr)
            x_out.append(x_tr)
            info[str(name)] = {
                "available_train": n_avail,
                "used_for_decoder": n_avail,
                "subsampled": False,
            }
    return z_out, x_out, info


def chain_inherit_positions(
    xyz_source: np.ndarray,
    selections: Sequence[np.ndarray],
    scales: Sequence[float],
) -> np.ndarray:
    """Encadeia inherit_positions em múltiplos passos (cada passo centra, indexa e escala)."""
    if len(selections) == 0 or len(selections) != len(scales):
        raise ValueError("selections e scales devem ser não vazios e ter o mesmo tamanho")
    coords = np.asarray(xyz_source, dtype=np.float32)
    for sel, sc in zip(selections, scales):
        coords = inherit_positions(coords, sel, scale=float(sc))
    return coords


def run_veckit_diagnostic(
    pred_path: Path,
    target_path: Path,
    ref_path: Path,
    *,
    setting: str,
) -> dict[str, object]:
    """Executa veckit.score('T2') apenas como checagem de carga e finitude."""
    res = veckit.score(
        "T2",
        input=pred_path,
        target=target_path,
        reference=ref_path,
        setting=setting,
        seed=0,
    )
    metrics = res["metrics"]
    clean_metrics: dict[str, float | int | str] = {}
    non_finite: list[str] = []
    for k, v in metrics.items():
        if isinstance(v, (int, float, np.number)):
            fv = float(v)
            clean_metrics[k] = fv
            if not np.isfinite(fv):
                non_finite.append(k)
        else:
            clean_metrics[k] = str(v)
    if non_finite:
        raise ValueError(f"Métricas não finitas no diagnóstico veckit ({pred_path.name}): {non_finite}")
    return {
        "note": "diagnóstico apenas (não é validação; não usar para escolher)",
        "setting": setting,
        "metrics": clean_metrics,
        "all_finite": True,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json_dict(path: Path) -> dict[str, object]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {}


def _update_config_and_manifest(
    output_dir: Path,
    subcommand: str,
    sub_config: dict[str, object],
    file_entries: dict[str, dict[str, object]],
    sub_summary: dict[str, object],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = output_dir / "config.json"
    cfg_all = _read_json_dict(cfg_path)
    cfg_all[subcommand] = sub_config
    cfg_path.write_text(json.dumps(cfg_all, indent=2, default=str) + "\n", encoding="utf-8")

    man_path = output_dir / "manifest.json"
    man = _read_json_dict(man_path)
    files_dict = dict(man.get("files", {})) if isinstance(man.get("files"), dict) else {}
    files_dict.update(file_entries)
    subs_dict = dict(man.get("subcommands", {})) if isinstance(man.get("subcommands"), dict) else {}
    subs_dict[subcommand] = sub_summary
    man["experiment"] = "E116"
    man["files"] = files_dict
    man["subcommands"] = subs_dict
    man_path.write_text(json.dumps(man, indent=2, default=str) + "\n", encoding="utf-8")
    return cfg_path, man_path


def run_heart(args: argparse.Namespace) -> None:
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
        args.n_e115 = 1500
        args.n_out = 1000
        args.diag_target_cells = 1000
        args.diag_ref_cells = 1000

    heart_dir = args.output_dir / "heart"
    heart_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else args.device if args.device != "auto" else "cpu"
    )
    t_start = time.time()
    timings: dict[str, float] = {}
    log = lambda msg: print(f"[{time.time() - t_start:7.1f}s] [heart] {msg}", flush=True)

    panel_genes = load_panel_genes(args.panel)
    if len(panel_genes) != 500:
        raise ValueError(f"Esperados 500 genes no painel do coração; recebido {len(panel_genes)}")
    genes_sha = hashlib.sha256("\n".join(panel_genes).encode()).hexdigest()

    stages = build_heart_prod_stages(args.e825, args.e85, args.e875, args.e95, args.e105)
    sub_config: dict[str, object] = vars(args) | {
        "subcommand": "heart",
        "panel_genes_count": int(len(panel_genes)),
        "genes_sha256": genes_sha,
        "limits": {"min_cells": HEART_MIN_CELLS, "max_cells": HEART_MAX_CELLS},
        "gamma": 1.0,
        "beta": 0.0,
        "architecture": "small",
        "stages": [{"name": s["name"], "stage": s["stage"], "path": str(s["path"])} for s in stages],
    }

    # 1. Carregamento dos 5 estágios (alinhados ao painel) + partição 90/10 (seed 0)
    t0 = time.time()
    x_tr_list: list[np.ndarray] = []
    x_val_list: list[np.ndarray] = []
    stage_meta: list[dict[str, object]] = []
    partition_arrays: dict[str, np.ndarray] = {}
    discarded_by_stage: dict[str, list[str]] = {}

    x95_ref_sub: np.ndarray | None = None
    xyz95_ref_sub: np.ndarray | None = None
    ct95_ref_sub: np.ndarray | None = None
    ref95_idx_saved: np.ndarray | None = None

    x105_full: np.ndarray | None = None
    xyz105_full: np.ndarray | None = None
    ct105_full: np.ndarray | None = None

    for st in stages:
        x_st, xyz_st, ct_st, genes_st = _load_t2_stage(Path(st["path"]))
        x_st, discarded = select_panel_genes(x_st, genes_st, panel_genes)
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
        if st["name"] == "E9.5":
            rng_ref = np.random.default_rng(args.split_seed)
            ref_idx = np.sort(rng_ref.choice(len(x_st), min(args.diag_ref_cells, len(x_st)), replace=False))
            ref95_idx_saved = ref_idx
            partition_arrays["e95_diag_ref"] = ref_idx
            x95_ref_sub = x_st[ref_idx].copy()
            xyz95_ref_sub = xyz_st[ref_idx].copy()
            ct95_ref_sub = ct_st[ref_idx].copy()
            del x_st, xyz_st, ct_st
        elif st["name"] == "E10.5":
            x105_full, xyz105_full, ct105_full = x_st, xyz_st, ct_st
        else:
            del x_st, xyz_st, ct_st

    assert x95_ref_sub is not None and xyz95_ref_sub is not None and ct95_ref_sub is not None and ref95_idx_saved is not None
    assert x105_full is not None and xyz105_full is not None and ct105_full is not None
    timings["load_and_split_s"] = round(time.time() - t0, 2)
    log(
        "estágios carregados (90/10, 500 genes): "
        + ", ".join(f"{m['name']}({m['n_train']}/{m['n_val']})" for m in stage_meta)
    )

    # 2. Padronização por gene, AE, decoder Ridge e K-means 32
    t0 = time.time()
    mean, scale = fit_gene_standardization(x_tr_list)
    normalize = lambda arr: ((arr - mean) / scale).astype(np.float32)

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

    stage_names = [str(st["name"]) for st in stages]
    z_dec_list, x_dec_list, decoder_sampling = sample_decoder_blocks(
        z_tr_list, x_tr_list, stage_names, args.max_decoder_cells_per_stage, seed=args.seed,
    )
    encoder.fit_decoder(z_dec_list, x_dec_list)
    del z_dec_list, x_dec_list
    timings["autoencoder_s"] = round(time.time() - t0, 2)
    emb_total = sum(len(idx) for idx in emb_indices)
    log(
        f"autoencoder ({emb_total} células) e decoder ({ {k: v['used_for_decoder'] for k, v in decoder_sampling.items()} }) "
        f"ajustados ({timings['autoencoder_s']:.1f}s)"
    )

    t0 = time.time()
    z_kmeans = np.concatenate([z_tr[idx] for z_tr, idx in zip(z_tr_list, emb_indices)], axis=0)
    clusterer = MiniBatchKMeans(
        n_clusters=args.groups, random_state=args.seed, n_init=5, batch_size=512,
    ).fit(z_kmeans)
    del z_kmeans
    timings["kmeans_s"] = round(time.time() - t0, 2)

    # 3. Transformer small (4 transições: E8.25→E8.5→E8.75→E9.5→E10.5)
    t0 = time.time()
    pairs_train, pairs_val = build_temporal_transitions(
        z_tr_list,
        z_val_list,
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
        output_dir=heart_dir,
    )
    model, ckpt_info = fit_multi(pairs_train, pairs_val, fit_args, device)
    history = json.loads((heart_dir / "small_history.json").read_text(encoding="utf-8"))
    timings["transformer_s"] = round(time.time() - t0, 2)
    log(
        f"transformer treinado ({len(pairs_train)} pares treino, {len(pairs_val)} val): "
        f"{ckpt_info} ({timings['transformer_s']:.1f}s)"
    )

    sup105_tr = group_support_of(x_tr_list[4], clusterer.predict(z_tr_list[4]), args.groups)
    del x_tr_list, x_val_list, z_tr_list, z_val_list

    # 4. Escala: s_day = rms(E10.5) / rms(E9.5)
    rms_e95 = float(stage_meta[3]["rms"])
    rms_e105 = float(stage_meta[4]["rms"])
    s_day = float(rms_e105 / rms_e95)
    log(f"escala s_day = rms(E10.5)/rms(E9.5) = {rms_e105:.4f} / {rms_e95:.4f} = {s_day:.6f}")

    # 5. Geração dos 3 candidatos (fonte = E10.5 inteiro, n_out = 10.000, seed = 42)
    t0 = time.time()
    candidates: dict[str, dict[str, object]] = {}

    # heart_P1: 1 passo, gamma=1, xyz herdado * s_day
    x_p1, g_p1, info_p1, sel_p1 = rollout_step(
        model, encoder, normalize, clusterer, x105_full, sup105_tr,
        args.n_out, args.seed, 1.0, 0.0, args.groups, device, return_selected=True,
    )
    xyz_p1 = inherit_positions(xyz105_full, sel_p1, scale=s_day)
    p1_path = heart_dir / "heart_P1.h5ad"
    p1_contract = _save_t2_h5ad(
        p1_path, x_p1, xyz_p1, panel_genes,
        [f"heart_P1_{i}" for i in range(args.n_out)],
        obs={"group_id": g_p1.astype(str)},
        uns={"experiment": "E116", "candidate": "heart_P1", "seed": args.seed, "gamma": 1.0, "s_day": s_day},
        min_cells=HEART_MIN_CELLS, max_cells=HEART_MAX_CELLS,
    )
    candidates["heart_P1"] = {
        "path": p1_path,
        "coords": xyz_p1,
        "contract": p1_contract,
        "config": sub_config | {"candidate": "heart_P1", "steps": 1, "n_out": args.n_out, "scale_total": s_day},
        "info": info_p1,
    }
    del x_p1

    # heart_P2: 2 passos (E10.5 -> E11.5 previsto [20.000] -> E12.5 previsto [10.000]), posição encadeada * s_day^2
    x_115, g_115, info_115, sel_1 = rollout_step(
        model, encoder, normalize, clusterer, x105_full, sup105_tr,
        args.n_e115, args.seed, 1.0, 0.0, args.groups, device, return_selected=True,
    )
    lab_115 = clusterer.predict(encoder.transform(normalize(x_115)))
    sup_115 = group_support_of(x_115, lab_115, args.groups)
    x_p2, g_p2, info_p2, sel_2 = rollout_step(
        model, encoder, normalize, clusterer, x_115, sup_115,
        args.n_out, args.seed, 1.0, 0.0, args.groups, device, return_selected=True,
    )
    del x_115
    xyz_p2 = chain_inherit_positions(xyz105_full, [sel_1, sel_2], [s_day, s_day])
    p2_path = heart_dir / "heart_P2.h5ad"
    p2_contract = _save_t2_h5ad(
        p2_path, x_p2, xyz_p2, panel_genes,
        [f"heart_P2_{i}" for i in range(args.n_out)],
        obs={"group_id": g_p2.astype(str)},
        uns={
            "experiment": "E116",
            "candidate": "heart_P2",
            "seed": args.seed,
            "gamma": 1.0,
            "s_day": s_day,
            "s_total": s_day ** 2,
            "n_e115": args.n_e115,
        },
        min_cells=HEART_MIN_CELLS, max_cells=HEART_MAX_CELLS,
    )
    candidates["heart_P2"] = {
        "path": p2_path,
        "coords": xyz_p2,
        "contract": p2_contract,
        "config": sub_config | {
            "candidate": "heart_P2",
            "steps": 2,
            "n_e115": args.n_e115,
            "n_out": args.n_out,
            "scale_per_step": s_day,
            "scale_total": s_day ** 2,
        },
        "info": {"step1": info_115, "step2": info_p2},
    }
    del x_p2

    # heart_B: copiar E10.5 (10.000 células sorteadas) * s_day
    b_idx = np.sort(np.random.default_rng(args.seed).choice(len(x105_full), args.n_out, replace=False))
    x_b = x105_full[b_idx]
    xyz_b = inherit_positions(xyz105_full[b_idx], np.arange(len(b_idx)), scale=s_day)
    pb_path = heart_dir / "heart_B.h5ad"
    pb_contract = _save_t2_h5ad(
        pb_path, x_b, xyz_b, panel_genes,
        [f"heart_B_{i}" for i in range(args.n_out)],
        uns={"experiment": "E116", "candidate": "heart_B", "seed": args.seed, "s_day": s_day},
        min_cells=HEART_MIN_CELLS, max_cells=HEART_MAX_CELLS,
    )
    candidates["heart_B"] = {
        "path": pb_path,
        "coords": xyz_b,
        "contract": pb_contract,
        "config": sub_config | {"candidate": "heart_B", "steps": 0, "n_out": args.n_out, "scale_total": s_day},
        "info": {"n_sampled": int(len(b_idx))},
    }
    del x_b
    timings["generation_s"] = round(time.time() - t0, 2)
    log(f"candidatos gerados e validados ({timings['generation_s']:.1f}s)")

    # 6. Diagnóstico veckit (não é validação; apenas carga e finitude)
    t0 = time.time()
    rng_tgt = np.random.default_rng(args.split_seed)
    diag_tgt_idx = np.sort(rng_tgt.choice(len(x105_full), min(args.diag_target_cells, len(x105_full)), replace=False))
    partition_arrays["e105_diag_target"] = diag_tgt_idx
    np.savez(heart_dir / "partitions.npz", **partition_arrays)

    diag_ref_path = heart_dir / "diagnostic_reference.h5ad"
    _save_t2_h5ad(
        diag_ref_path, x95_ref_sub, xyz95_ref_sub, panel_genes,
        [f"E95_diag_ref_{i}" for i in range(len(x95_ref_sub))],
        obs={"celltype": ct95_ref_sub},
        uns={"experiment": "E116", "role": "diagnostic_reference", "stage": "E9.5", "seed": args.split_seed},
        validate=False,
    )
    diag_tgt_path = heart_dir / "diagnostic_target.h5ad"
    _save_t2_h5ad(
        diag_tgt_path, x105_full[diag_tgt_idx], xyz105_full[diag_tgt_idx], panel_genes,
        [f"E105_diag_target_{i}" for i in range(len(diag_tgt_idx))],
        obs={"celltype": ct105_full[diag_tgt_idx]},
        uns={"experiment": "E116", "role": "diagnostic_target", "stage": "E10.5", "seed": args.split_seed},
        validate=False,
    )
    del x95_ref_sub, xyz95_ref_sub, ct95_ref_sub, x105_full, xyz105_full, ct105_full

    file_entries: dict[str, dict[str, object]] = {}
    for name, entry in candidates.items():
        cand_path = Path(entry["path"])
        diag = run_veckit_diagnostic(cand_path, diag_tgt_path, diag_ref_path, setting="heart")
        diag["target_cells"] = int(len(diag_tgt_idx))
        diag["reference_cells"] = int(len(ref95_idx_saved))
        coords = entry["coords"]
        file_entries[name] = {
            "subcommand": "heart",
            "path": str(cand_path),
            "sha256": _file_sha256(cand_path),
            "n_cells": int(len(coords)),
            "n_genes": int(len(panel_genes)),
            "genes_sha256": genes_sha,
            "rms_coords": compute_rms(coords),
            "contract": entry["contract"],
            "config": entry["config"],
            "veckit_diagnostic": diag,
            "generation_info": entry["info"],
        }
        log(f"diagnóstico {name}: rms={file_entries[name]['rms_coords']:.2f}, sha={file_entries[name]['sha256'][:12]}...")

    timings["diagnostic_s"] = round(time.time() - t0, 2)
    timings["total_s"] = round(time.time() - t_start, 2)

    sub_summary: dict[str, object] = {
        "quick": bool(args.quick),
        "panel": str(args.panel),
        "genes_count": int(len(panel_genes)),
        "genes_sha256": genes_sha,
        "discarded_genes_by_stage": discarded_by_stage,
        "train_stages": stage_meta,
        "embedding_cells": int(emb_total),
        "decoder_cells_per_stage": decoder_sampling,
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
        "diagnostic_files": {
            "target": str(diag_tgt_path),
            "reference": str(diag_ref_path),
            "target_cells": int(len(diag_tgt_idx)),
            "reference_cells": int(len(ref95_idx_saved)),
        },
        "timings_s": timings,
    }
    cfg_path, man_path = _update_config_and_manifest(
        args.output_dir, "heart", sub_config, file_entries, sub_summary,
    )
    log(f"concluído; manifest={man_path}, config={cfg_path}")


def run_embryo(args: argparse.Namespace) -> None:
    if args.quick:
        args.n_out = 1000

    embryo_dir = args.output_dir / "embryo"
    embryo_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads)
    t_start = time.time()
    timings: dict[str, float] = {}
    log = lambda msg: print(f"[{time.time() - t_start:7.1f}s] [embryo] {msg}", flush=True)

    panel_genes = load_panel_genes(args.panel)
    if len(panel_genes) != 497:
        raise ValueError(f"Esperados 497 genes no painel do embrião; recebido {len(panel_genes)}")
    genes_sha = hashlib.sha256("\n".join(panel_genes).encode()).hexdigest()

    sub_config: dict[str, object] = vars(args) | {
        "subcommand": "embryo",
        "panel_genes_count": int(len(panel_genes)),
        "genes_sha256": genes_sha,
        "limits": {"min_cells": EMBRYO_MIN_CELLS, "max_cells": EMBRYO_MAX_CELLS},
    }

    # 1 & 2. Carregamento de E7.25, E7.5, E8.0 alinhados aos 497 genes do painel oficial
    t0 = time.time()
    x725, xyz725, ct725, genes725 = _load_t2_stage(args.e725)
    x725, disc725 = select_panel_genes(x725, genes725, panel_genes)

    x75, xyz75, ct75, genes75 = _load_t2_stage(args.e75)
    x75, disc75 = select_panel_genes(x75, genes75, panel_genes)

    x80, xyz80, _, genes80 = _load_t2_stage(args.e80)
    x80, disc80 = select_panel_genes(x80, genes80, panel_genes)

    discarded_by_stage = {
        "E7.25": disc725,
        "E7.5": disc75,
        "E8.0": disc80,
    }
    rms_e725 = compute_rms(xyz725)
    rms_e75 = compute_rms(xyz75)
    rms_e80 = compute_rms(xyz80)
    timings["load_s"] = round(time.time() - t0, 2)
    log(
        f"estágios carregados (497 genes): E7.25({len(x725)}, rms={rms_e725:.2f}), "
        f"E7.5({len(x75)}, rms={rms_e75:.2f}), E8.0({len(x80)}, rms={rms_e80:.2f}); "
        f"descartados E8.0={disc80}"
    )

    # 3 & 4. Escalas e candidatos (n_out = 2.000, seed = 42)
    t0 = time.time()
    alpha_p1 = (7.75 - 7.5) / (8.0 - 7.5)
    s_p1 = compute_interpolated_scale(rms_e75, rms_e80, alpha_p1)
    target_rms_p1 = float(s_p1 * rms_e75)

    alpha_p2 = (7.75 - 7.25) / (8.0 - 7.25)
    s_p2 = compute_interpolated_scale(rms_e725, rms_e80, alpha_p2)
    target_rms_p2 = float(s_p2 * rms_e725)

    x_p1, xyz_p1, info_p1 = mix_cells_prediction(
        x75, xyz75, x80, xyz80,
        args.n_out, alpha_p1, target_rms=target_rms_p1, seed=args.seed,
    )
    p1_path = embryo_dir / "embryo_P1.h5ad"
    p1_contract = _save_t2_h5ad(
        p1_path, x_p1, xyz_p1, panel_genes,
        [f"embryo_P1_{i}" for i in range(args.n_out)],
        uns={
            "experiment": "E116",
            "candidate": "embryo_P1",
            "seed": args.seed,
            "sources": ["E7.5", "E8.0"],
            "alpha": alpha_p1,
            "scale": s_p1,
            "target_rms": target_rms_p1,
        },
        min_cells=EMBRYO_MIN_CELLS, max_cells=EMBRYO_MAX_CELLS,
    )
    del x_p1

    x_p2, xyz_p2, info_p2 = mix_cells_prediction(
        x725, xyz725, x80, xyz80,
        args.n_out, alpha_p2, target_rms=target_rms_p2, seed=args.seed,
    )
    p2_path = embryo_dir / "embryo_P2.h5ad"
    p2_contract = _save_t2_h5ad(
        p2_path, x_p2, xyz_p2, panel_genes,
        [f"embryo_P2_{i}" for i in range(args.n_out)],
        uns={
            "experiment": "E116",
            "candidate": "embryo_P2",
            "seed": args.seed,
            "sources": ["E7.25", "E8.0"],
            "alpha": alpha_p2,
            "scale": s_p2,
            "target_rms": target_rms_p2,
        },
        min_cells=EMBRYO_MIN_CELLS, max_cells=EMBRYO_MAX_CELLS,
    )
    del x_p2, x80, xyz80
    timings["generation_s"] = round(time.time() - t0, 2)
    log(
        f"candidatos gerados: P1(a={alpha_p1:.4f}, s={s_p1:.4f}, target_rms={target_rms_p1:.2f}), "
        f"P2(a={alpha_p2:.4f}, s={s_p2:.4f}, target_rms={target_rms_p2:.2f})"
    )

    # 5. Diagnóstico veckit (583 de E7.5 como alvo, 1.330 de E7.25 como referência)
    t0 = time.time()
    rng_diag = np.random.default_rng(args.split_seed)
    diag_tgt_idx = np.sort(rng_diag.choice(len(x75), min(args.diag_target_cells, len(x75)), replace=False))
    diag_ref_idx = np.sort(rng_diag.choice(len(x725), min(args.diag_ref_cells, len(x725)), replace=False))

    diag_tgt_path = embryo_dir / "diagnostic_target.h5ad"
    _save_t2_h5ad(
        diag_tgt_path, x75[diag_tgt_idx], xyz75[diag_tgt_idx], panel_genes,
        [f"E75_diag_target_{i}" for i in range(len(diag_tgt_idx))],
        obs={"celltype": ct75[diag_tgt_idx]},
        uns={"experiment": "E116", "role": "diagnostic_target", "stage": "E7.5", "seed": args.split_seed},
        validate=False,
    )
    diag_ref_path = embryo_dir / "diagnostic_reference.h5ad"
    _save_t2_h5ad(
        diag_ref_path, x725[diag_ref_idx], xyz725[diag_ref_idx], panel_genes,
        [f"E725_diag_ref_{i}" for i in range(len(diag_ref_idx))],
        obs={"celltype": ct725[diag_ref_idx]},
        uns={"experiment": "E116", "role": "diagnostic_reference", "stage": "E7.25", "seed": args.split_seed},
        validate=False,
    )
    del x725, xyz725, ct725, x75, xyz75, ct75

    candidates = {
        "embryo_P1": {
            "path": p1_path,
            "coords": xyz_p1,
            "contract": p1_contract,
            "config": sub_config | {
                "candidate": "embryo_P1",
                "sources": ["E7.5", "E8.0"],
                "alpha": alpha_p1,
                "scale": s_p1,
                "target_rms": target_rms_p1,
            },
            "info": info_p1,
        },
        "embryo_P2": {
            "path": p2_path,
            "coords": xyz_p2,
            "contract": p2_contract,
            "config": sub_config | {
                "candidate": "embryo_P2",
                "sources": ["E7.25", "E8.0"],
                "alpha": alpha_p2,
                "scale": s_p2,
                "target_rms": target_rms_p2,
            },
            "info": info_p2,
        },
    }

    file_entries: dict[str, dict[str, object]] = {}
    for name, entry in candidates.items():
        cand_path = Path(entry["path"])
        diag = run_veckit_diagnostic(cand_path, diag_tgt_path, diag_ref_path, setting="embryo")
        diag["target_cells"] = int(len(diag_tgt_idx))
        diag["reference_cells"] = int(len(diag_ref_idx))
        coords = entry["coords"]
        file_entries[name] = {
            "subcommand": "embryo",
            "path": str(cand_path),
            "sha256": _file_sha256(cand_path),
            "n_cells": int(len(coords)),
            "n_genes": int(len(panel_genes)),
            "genes_sha256": genes_sha,
            "rms_coords": compute_rms(coords),
            "contract": entry["contract"],
            "config": entry["config"],
            "veckit_diagnostic": diag,
            "generation_info": entry["info"],
        }
        log(f"diagnóstico {name}: rms={file_entries[name]['rms_coords']:.2f}, sha={file_entries[name]['sha256'][:12]}...")

    timings["diagnostic_s"] = round(time.time() - t0, 2)
    timings["total_s"] = round(time.time() - t_start, 2)

    sub_summary: dict[str, object] = {
        "quick": bool(args.quick),
        "panel": str(args.panel),
        "genes_count": int(len(panel_genes)),
        "genes_sha256": genes_sha,
        "discarded_genes_by_stage": discarded_by_stage,
        "rms_stages": {"E7.25": rms_e725, "E7.5": rms_e75, "E8.0": rms_e80},
        "embryo_P1": {"alpha": alpha_p1, "scale": s_p1, "target_rms": target_rms_p1},
        "embryo_P2": {"alpha": alpha_p2, "scale": s_p2, "target_rms": target_rms_p2},
        "diagnostic_files": {
            "target": str(diag_tgt_path),
            "reference": str(diag_ref_path),
            "target_cells": int(len(diag_tgt_idx)),
            "reference_cells": int(len(diag_ref_idx)),
        },
        "timings_s": timings,
    }
    cfg_path, man_path = _update_config_and_manifest(
        args.output_dir, "embryo", sub_config, file_entries, sub_summary,
    )
    log(f"concluído; manifest={man_path}, config={cfg_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # Subcomando heart
    ph = subparsers.add_parser("heart", help="Produção E12.5 do coração a partir de E10.5")
    ph.add_argument("--e825", type=Path, default=Path("data/T2/E8.25_late.h5ad"))
    ph.add_argument("--e85", type=Path, default=Path("data/T2/E8.5.h5ad"))
    ph.add_argument("--e875", type=Path, default=Path("data/T2/E8.75.h5ad"))
    ph.add_argument("--e95", type=Path, default=Path("data/T2/E9.5.h5ad"))
    ph.add_argument("--e105", type=Path, default=Path("data/T2/E10.5.h5ad"))
    ph.add_argument("--panel", type=Path, default=Path("data/T2/panels/T2__heart__test_extrap.genes.txt"))
    ph.add_argument("--output-dir", type=Path, default=Path("outputs/t2/E116"))
    ph.add_argument("--split-seed", type=int, default=0)
    ph.add_argument("--seed", type=int, default=42)
    ph.add_argument("--model-seed", type=int, default=53)
    ph.add_argument("--max-embedding-cells-per-stage", type=int, default=10000)
    ph.add_argument("--max-decoder-cells-per-stage", type=int, default=60000)
    ph.add_argument("--landmarks", type=int, default=256)
    ph.add_argument("--latent-dim", type=int, default=48)
    ph.add_argument("--groups", type=int, default=32)
    ph.add_argument("--gamma", type=float, default=0.002)
    ph.add_argument("--ridge", type=float, default=0.01)
    ph.add_argument("--ae-hidden", type=int, default=256)
    ph.add_argument("--ae-epochs", type=int, default=200)
    ph.add_argument("--ae-layers", type=int, default=1)
    ph.add_argument("--ae-noise", type=float, default=0.0)
    ph.add_argument("--ae-lr", type=float, default=1e-3)
    ph.add_argument("--ae-dropout", type=float, default=0.0)
    ph.add_argument("--train-pairs-per-transition", type=int, default=8)
    ph.add_argument("--val-pairs-per-transition", type=int, default=2)
    ph.add_argument("--train-pair-cells", type=int, default=1024)
    ph.add_argument("--val-pair-cells", type=int, default=256)
    ph.add_argument("--epochs", type=int, default=250)
    ph.add_argument("--patience", type=int, default=25)
    ph.add_argument("--dropout", type=float, default=0.05)
    ph.add_argument("--learning-rate", type=float, default=1e-3)
    ph.add_argument("--n-e115", type=int, default=20000)
    ph.add_argument("--n-out", type=int, default=10000)
    ph.add_argument("--diag-target-cells", type=int, default=8393)
    ph.add_argument("--diag-ref-cells", type=int, default=5374)
    ph.add_argument("--threads", type=int, default=4)
    ph.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ph.add_argument("--quick", action="store_true", help="Modo rápido para teste (tamanhos pequenos, poucas épocas)")
    ph.set_defaults(func=run_heart)

    # Subcomando embryo
    pe = subparsers.add_parser("embryo", help="Produção E7.75 do embrião via MIX_cells")
    pe.add_argument("--e725", type=Path, default=Path("data/T2/E7.25.h5ad"))
    pe.add_argument("--e75", type=Path, default=Path("data/T2/E7.5.h5ad"))
    pe.add_argument("--e80", type=Path, default=Path("data/T2/E8.0.h5ad"))
    pe.add_argument("--panel", type=Path, default=Path("data/T2/panels/T2__embryo__test_interp.genes.txt"))
    pe.add_argument("--output-dir", type=Path, default=Path("outputs/t2/E116"))
    pe.add_argument("--split-seed", type=int, default=0)
    pe.add_argument("--seed", type=int, default=42)
    pe.add_argument("--n-out", type=int, default=2000)
    pe.add_argument("--diag-target-cells", type=int, default=583)
    pe.add_argument("--diag-ref-cells", type=int, default=1330)
    pe.add_argument("--threads", type=int, default=4)
    pe.add_argument("--quick", action="store_true", help="Modo rápido para teste (n_out=1000)")
    pe.set_defaults(func=run_embryo)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
