"""E045: state_loss + 0.01 * gene-space direction loss, five model seeds (base E036/E043, gamma=1).

Stages: config (pre-registration), train, build, local (diagnostic only).
Model seed varies only Transformer init/dropout; data split, encoder and K-means stay at seed 42.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np
import torch

from src.m0_contract import validate_task1_output

ROOT = Path("outputs/population_transformer/E045")
SEEDS = [42, 43, 44, 45, 53]
WEIGHT = 0.01
COMMON = ["--latent-dim", "32", "--groups", "32", "--seed", "42", "--threads", "4", "--device", "auto"]
FINAL_NAME = "e10_5_small_zero_0.1_1500.h5ad"
OLD_FILES = {42: "outputs/population_transformer/E036/final_pca32_k32_seed42_n1500/e10_5_small_zero_0.1_1500.h5ad",
             43: "outputs/population_transformer/E040/seed43_g1/e10_5_small_zero_0.1_1500.h5ad",
             44: "outputs/population_transformer/E040/seed44_g1/e10_5_small_zero_0.1_1500.h5ad",
             45: "outputs/population_transformer/E040/seed45_g1/e10_5_small_zero_0.1_1500.h5ad",
             53: "outputs/population_transformer/E043/files/F1_lowest_val_seed53/e10_5_small_zero_0.1_1500.h5ad"}
OLD_LB = {42: 51.04, 43: 54.38, 44: 49.1, 45: 51.0, 53: 53.4}
WORKERS = 3


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(module, arguments):
    command = [sys.executable, "-m", module, *map(str, arguments)]
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "commands.jsonl").open("a") as stream:
        stream.write(json.dumps(command) + "\n")
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def train_dir(seed):
    return ROOT / f"train_modelseed{seed}"


def stage_config():
    path = ROOT / "config.json"
    if path.exists():
        raise SystemExit("config.json already exists (pre-registration is immutable)")
    ROOT.mkdir(parents=True, exist_ok=True)
    config = {
        "experiment": "E045", "pre_registered_before_training": True, "date": "2026-10-19",
        "hypothesis": "adding 1-cos between decoder-mapped group-center deltas and real per-group pseudobulk deltas "
                      "(32,285 genes) to state_loss improves the E10.5 leaderboard",
        "model_seeds": SEEDS, "gene_direction_weight": WEIGHT,
        "weight_rule": "owner decision 2026-10-19; ratio state/gene at the end of the old seed-42 training "
                       "(0.0062/0.83 = 0.0075) rounded to 0.01",
        "checkpoint_rule": "lowest validation state_loss only (as before); gene term logged but not used for selection",
        "training": "run_e029_grouped_official --models small --model-seed S --latent-dim 32 --groups 32 --seed 42 "
                    "--gene-direction-weight 0.01 (250 epochs, patience 25, dropout .05, lr 1e-3)",
        "fixed": {"data_seed": 42, "encoder": "Nystrom-RBF 256 landmarks + PCA32 on 512 genes", "kmeans_K": 32,
                  "gamma": 1.0, "beta_zero_change": 0.1, "n_cells": 1500, "final_source_pool_cells": 5000,
                  "generation_seed": 42},
        "criterion": "mean leaderboard total of the 5 new files vs mean of the same 5 seeds with the old loss",
        "old_leaderboard": {str(k): v for k, v in OLD_LB.items()},
        "old_mean": round(float(np.mean(list(OLD_LB.values()))), 3),
        "sanity": "weight 0 reproduces E040 seed43 checkpoint bit-identically (checked 2026-10-19, see EXPERIMENTS E045)",
    }
    path.write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2))


def stage_train():
    def one(seed):
        if not (train_dir(seed) / "metrics.json").exists():
            run("src.scripts.run_e029_grouped_official", ["--output-dir", train_dir(seed), "--models", "small",
                                                          "--model-seed", seed, "--gene-direction-weight", WEIGHT, *COMMON])
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, SEEDS))
    rows = []
    for seed in SEEDS:
        saved = torch.load(train_dir(seed) / "small_checkpoint.pt", map_location="cpu", weights_only=False)
        record = json.loads((train_dir(seed) / "small_history.json").read_text())[int(saved["epoch"])]
        rows.append({"seed": seed, "epoch": int(saved["epoch"]), **{k: record[k] for k in (
            "train_state_loss", "train_gene_loss", "validation_state_loss", "validation_gene_loss")}})
    (ROOT / "seeds_table.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows, indent=1))


def stats(file, reference):
    x, ref = np.asarray(ad.read_h5ad(file).X), np.asarray(ad.read_h5ad(reference).X)
    return {"zero_fraction": float((x == 0).mean()), "old_zero_fraction": float((ref == 0).mean()),
            "mean_abs_pseudobulk_diff_vs_old": float(np.abs(x.mean(0) - ref.mean(0)).mean())}


def stage_build():
    genes = np.asarray(ad.read_h5ad(OLD_FILES[42], backed="r").var_names)
    manifest = []
    for seed in SEEDS:
        out = ROOT / "files" / f"seed{seed}"
        file = out / FINAL_NAME
        if not file.exists():
            run("src.scripts.run_e031_selective_activation",
                ["--output-dir", out, "--small-checkpoint", train_dir(seed) / "small_checkpoint.pt", "--models", "small",
                 "--zero-change-scales", 0.1, "--magnitude-gamma", 1.0, *COMMON,
                 "--final-e10", "--n-cells", 1500, "--final-source-pool-cells", 5000])
        contract = validate_task1_output(ad.read_h5ad(file), genes, min_cells=1500, max_cells=1500)
        manifest.append({"seed": seed, "file": str(file), "sha256": digest(file), "contract": contract,
                         "old_file": OLD_FILES[seed], "old_lb": OLD_LB[seed], **stats(file, OLD_FILES[seed])})
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print(json.dumps([{k: m[k] for k in ("seed", "file", "sha256", "zero_fraction", "mean_abs_pseudobulk_diff_vs_old")}
                      for m in manifest], indent=1))


def stage_local():
    """Diagnostic only (E039: local metrics do not predict the LB). Same protocol as E040/E043."""
    from veckit import score
    reference_dir = Path("outputs/population_transformer/E035/pca32_k32_seed42/train")
    old = json.loads(Path("outputs/population_transformer/E040/diagnostics_local.json").read_text())
    old_key = {42: "g1", 43: "seed43_g1", 44: "seed44_g1", 45: "seed45_g1"}
    old_ckpt53 = Path("outputs/population_transformer/E043/train_modelseed53/small_checkpoint.pt")

    def scored(name, checkpoint):
        path = ROOT / "local" / name / "small_zero_0.1.h5ad"
        if not path.exists():
            run("src.scripts.run_e031_selective_activation",
                ["--output-dir", path.parent, "--small-checkpoint", checkpoint, "--models", "small",
                 "--zero-change-scales", 0.1, "--magnitude-gamma", 1.0, *COMMON])
        return score(task="T1", input=str(path), target=str(reference_dir / "target.h5ad"),
                     reference=str(reference_dir / "reference.h5ad"), seed=0)["metrics"]
    result = {}
    for seed in SEEDS:
        result[seed] = {"new": scored(f"seed{seed}", train_dir(seed) / "small_checkpoint.pt"),
                        "old": old[old_key[seed]]["metrics"] if seed in old_key else scored("old_seed53", old_ckpt53)}
    (ROOT / "diagnostics_local.json").write_text(json.dumps(result, indent=2) + "\n")
    keys = ("de_score", "de_direction", "mmd_u", "energy_distance", "variogram", "pb_rel_err", "composition_JSD")
    for seed, r in result.items():
        print(seed, " ".join(f"{k}={r['old'][k]}->{r['new'][k]}" for k in keys))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["config", "train", "build", "local"])
    a = p.parse_args()
    t = time.time()
    {"config": stage_config, "train": stage_train, "build": stage_build, "local": stage_local}[a.stage]()
    print(f"{a.stage}: {time.time() - t:.0f}s")
