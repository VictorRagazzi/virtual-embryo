"""E040: magnitude gamma sweep and training-seed noise on the frozen E036 pipeline.

Stages: sanity (gamma=1 vs E036 file), train (seeds), generate (7 files), diagnose (local scorer + stats).
Model seed varies only the Transformer init/dropout; data split, encoder and K-means stay at seed 42.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np

from src.m0_contract import validate_task1_output

ROOT = Path("outputs/population_transformer/E040")
E036 = Path("outputs/population_transformer/E036/final_pca32_k32_seed42_n1500/e10_5_small_zero_0.1_1500.h5ad")
E036_SHA = "481f0daee8055073d74bad0098d94f6a275924cbd1b1a0f82a16500eed25aa8d"
CKPT42 = Path("outputs/population_transformer/E035/pca32_k32_seed42/train/small_checkpoint.pt")
GAMMAS = [0.5, 0.75, 1.25, 1.5]
SEEDS = [43, 44, 45]
COMMON = ["--latent-dim", "32", "--groups", "32", "--seed", "42", "--threads", "4", "--device", "auto"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(module, arguments):
    command = [sys.executable, "-m", module, *map(str, arguments)]
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "commands.jsonl").open("a") as stream:
        stream.write(json.dumps(command) + "\n")
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)


def generate(out, checkpoint, gamma, final=True):
    args = ["--output-dir", out, "--small-checkpoint", checkpoint, "--models", "small", "--zero-change-scales", 0.1,
            "--magnitude-gamma", gamma, *COMMON]
    if final:
        args += ["--final-e10", "--n-cells", 1500, "--final-source-pool-cells", 5000]
    run("src.scripts.run_e031_selective_activation", args)
    name = "e10_5_small_zero_0.1_1500.h5ad" if final else "small_zero_0.1.h5ad"
    return Path(out) / name


def compare(left, right):
    a, b = ad.read_h5ad(left), ad.read_h5ad(right)
    return {"same_genes": bool(np.array_equal(a.var_names, b.var_names)), "same_shape": a.shape == b.shape,
            "exact_matrix": bool(np.array_equal(a.X, b.X)), "max_abs_difference": float(np.max(np.abs(a.X - b.X))),
            "same_group_ids": bool(np.array_equal(a.obs["group_id"], b.obs["group_id"]))}


def sanity():
    path = generate(ROOT / "sanity_gamma1", CKPT42, 1.0)
    result = {"e036_sha256_expected": E036_SHA, "e036_sha256_actual": digest(E036), "new_sha256": digest(path),
              "sha_identical": digest(path) == E036_SHA, **compare(E036, path)}
    (ROOT / "sanity.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def train():
    for seed in SEEDS:
        out = ROOT / f"train_modelseed{seed}"
        if (out / "metrics.json").exists():
            continue
        run("src.scripts.run_e029_grouped_official",
            ["--output-dir", out, "--models", "small", "--model-seed", seed, *COMMON])


def checkpoint_info(path):
    import torch
    saved = torch.load(path, map_location="cpu", weights_only=False)
    return {"epoch": int(saved["epoch"]), "validation_loss": float(saved["validation_loss"])}


def points():
    pts = [("g0.5", CKPT42, 42, 0.5), ("g0.75", CKPT42, 42, 0.75), ("g1.25", CKPT42, 42, 1.25), ("g1.5", CKPT42, 42, 1.5)]
    return pts + [(f"seed{s}_g1", ROOT / f"train_modelseed{s}/small_checkpoint.pt", s, 1.0) for s in SEEDS]


def build():
    manifest = []
    for name, ckpt, seed, gamma in points():
        out = ROOT / name
        file = out / "e10_5_small_zero_0.1_1500.h5ad"
        if not file.exists():
            generate(out, ckpt, gamma)
        x = ad.read_h5ad(file)
        genes = ad.read_h5ad(E036, backed="r").var_names
        contract = validate_task1_output(x, np.asarray(genes), min_cells=1500, max_cells=1500)
        manifest.append({"name": name, "file": str(file), "gamma": gamma, "training_seed": seed,
                         "checkpoint": str(ckpt), "checkpoint_sha256": digest(ckpt), **checkpoint_info(ckpt),
                         "sha256": digest(file), "contract": contract})
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def diagnose():
    from veckit import score
    manifest = json.loads((ROOT / "manifest.json").read_text())
    ref = ad.read_h5ad(E036)
    pb_ref = np.asarray(ref.X).mean(0)
    prop_ref = ref.obs["group_id"].value_counts(normalize=True)
    rows = []
    for m in manifest:
        x = ad.read_h5ad(m["file"])
        prop = x.obs["group_id"].value_counts(normalize=True).reindex(prop_ref.index.union(x.obs["group_id"].unique())).fillna(0)
        pr = prop_ref.reindex(prop.index).fillna(0)
        rows.append({"name": m["name"], "zero_fraction": float((x.X == 0).mean()),
                     "pseudobulk_mean_abs_diff_vs_E036": float(np.abs(np.asarray(x.X).mean(0) - pb_ref).mean()),
                     "group_prop_l1_vs_E036": float(np.abs(prop - pr).sum()), "n_groups": int((prop > 0).sum())})
    (ROOT / "diagnostics_e105.json").write_text(json.dumps(rows, indent=2))
    # local E8.5 -> E9.5 scorer, same protocol as E035/E039 (seed 0, E035 train reference/target)
    train_dir = Path("outputs/population_transformer/E035/pca32_k32_seed42/train")
    local = {}
    for name, ckpt, seed, gamma in [("g0.5", CKPT42, 42, .5), ("g0.75", CKPT42, 42, .75), ("g1", CKPT42, 42, 1.0),
                                    ("g1.25", CKPT42, 42, 1.25), ("g1.5", CKPT42, 42, 1.5)] + \
            [(f"seed{s}_g1", ROOT / f"train_modelseed{s}/small_checkpoint.pt", s, 1.0) for s in SEEDS]:
        out = ROOT / "local" / name
        path = out / "small_zero_0.1.h5ad"
        if not path.exists():
            generate(out, ckpt, gamma, final=False)
        local[name] = score(task="T1", input=str(path), target=str(train_dir / "target.h5ad"),
                            reference=str(train_dir / "reference.h5ad"), seed=0)
    (ROOT / "diagnostics_local.json").write_text(json.dumps(local, indent=2, default=str))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["sanity", "train", "build", "diagnose"])
    a = p.parse_args()
    t = time.time()
    {"sanity": sanity, "train": train, "build": build, "diagnose": diagnose}[a.stage]()
    print(f"{a.stage}: {time.time() - t:.0f}s")
