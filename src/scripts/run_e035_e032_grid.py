"""Controlled PCA × K grid using the original E029 training and E032 generation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import platform
import sklearn
import scipy

import anndata as ad
import numpy as np
import torch
from veckit import score


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(root, module, arguments):
    command = [sys.executable, "-m", module, *map(str, arguments)]
    with (root / "commands.jsonl").open("a") as stream:
        stream.write(json.dumps(command) + "\n")
    log = root / f"command_{len(list(root.glob('command_*.log'))):03d}.log"
    with log.open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def compare_matrix(left, right):
    a, b = ad.read_h5ad(left), ad.read_h5ad(right)
    return {"same_genes": bool(np.array_equal(a.var_names, b.var_names)),
            "same_shape": a.shape == b.shape,
            "exact_matrix": bool(np.array_equal(a.X, b.X)),
            "max_abs_difference": float(np.max(np.abs(a.X - b.X)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/population_transformer/E035"))
    parser.add_argument("--resume", action="store_true", help="Resume preserved outputs after auditing baseline reproduction")
    args = parser.parse_args()
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    if (root / "protocol.json").exists() and not args.resume:
        raise ValueError("Use a fresh output directory; historical runs are preserved")
    original = Path("outputs/population_transformer/E032")
    original_checkpoint = Path("outputs/population_transformer/E029/seed42_k32_n512/small_checkpoint.pt")
    protocol = {"experiment": "E035", "requested_as": "controlled repeat of E034",
                "baseline": "E032 small", "grid": [16, 32, 64], "seed": 42,
                "training_config": json.loads(Path("outputs/population_transformer/E029/seed42_k32_n512/config.json").read_text()),
                "generation_config": json.loads((original / "final_small_beta0.2_seed42_n1500/config.json").read_text()),
                "varied_parameters": ["latent_dim", "groups"],
                "models": ["small"], "beta": 0.2, "final_cells": 1500, "scorer_seed": 0,
                "data_sha256": {p: digest(p) for p in ["data/E85.h5ad", "data/E95.h5ad"]},
                "code_sha256": {p: digest(p) for p in [__file__, "src/scripts/run_e029_grouped_official.py", "src/scripts/run_e031_selective_activation.py"]},
                "selection": "Report all four local metrics; no automatic winner or hidden-target claim"}
    if not args.resume:
        (root / "protocol.json").write_text(json.dumps(protocol, indent=2))
    (root / "environment.json").write_text(json.dumps({"python": platform.python_version(),
        "numpy": np.__version__, "torch": torch.__version__, "sklearn": sklearn.__version__,
        "scipy": scipy.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "scorer_seed": 0, "current_driver_sha256": digest(__file__)}, indent=2))
    results = []
    # The original configuration must reproduce before exploring the remaining grid.
    points = [(32, 32)] + [(d, k) for d in [16, 32, 64] for k in [16, 32, 64] if (d, k) != (32, 32)]
    for dim, groups in points:
        point = root / f"pca{dim}_k{groups}_seed42"
        point.mkdir(exist_ok=args.resume)
        train, local, final = [point / name for name in ["train", "local", "final"]]
        common = ["--latent-dim", dim, "--groups", groups, "--seed", 42, "--threads", 4, "--device", "auto"]
        print(f"Training PCA{dim}/K{groups}", flush=True)
        if not (args.resume and (train / "metrics.json").exists()):
            run(root, "src.scripts.run_e029_grouped_official", ["--output-dir", train, "--models", "small", *common])
        checkpoint = train / "small_checkpoint.pt"
        generation = ["--small-checkpoint", checkpoint, "--models", "small", "group_delta", "--zero-change-scales", .2, *common]
        if not (args.resume and (local / "metrics.json").exists()):
            run(root, "src.scripts.run_e031_selective_activation", ["--output-dir", local, *generation])
        if not (args.resume and (final / "metrics.json").exists()):
            run(root, "src.scripts.run_e031_selective_activation", ["--output-dir", final, "--final-e10", "--n-cells", 1500,
                "--final-source-pool-cells", 5000, "--small-checkpoint", checkpoint,
                "--models", "small", "--zero-change-scales", .2, *common])
        if (dim, groups) == (32, 32):
            old = torch.load(original_checkpoint, map_location="cpu", weights_only=False)
            new = torch.load(checkpoint, map_location="cpu", weights_only=False)
            reproduction = {"checkpoint_equal": all(torch.equal(v, new["state_dict"][k]) for k, v in old["state_dict"].items()),
                "old_epoch": old["epoch"], "new_epoch": new["epoch"],
                "old_validation_loss": old["validation_loss"], "new_validation_loss": new["validation_loss"],
                "local": compare_matrix(original / "seed42_k32_n512/small_zero_0.2.h5ad", local / "small_zero_0.2.h5ad"),
                "final": compare_matrix(original / "final_small_beta0.2_seed42_n1500/e10_5_small_zero_0.2_1500.h5ad", final / "e10_5_small_zero_0.2_1500.h5ad")}
            if not (root / "reproduction.json").exists():
                (root / "reproduction.json").write_text(json.dumps(reproduction, indent=2))
            repeat = root / "repeatability.json"
            audited_resume = (args.resume and repeat.exists() and json.loads(repeat.read_text())["exact_matrix"]
                              and reproduction["checkpoint_equal"] and reproduction["local"]["max_abs_difference"] <= .002)
            if not audited_resume and (not reproduction["checkpoint_equal"] or not reproduction["local"]["exact_matrix"] or not reproduction["final"]["exact_matrix"]):
                raise RuntimeError("Baseline failed exact reproduction; inspect reproduction.json before continuing")
        scores = {}
        for model in ["small", "group_delta"]:
            result = score(task="T1", input=str(local / f"{model}_zero_0.2.h5ad"),
                           target=str(train / "target.h5ad"), reference=str(train / "reference.h5ad"), seed=0)
            (local / f"veckit_{model}_zero_0.2.json").write_text(json.dumps(result, indent=2, default=str))
            scores[model] = result
        results.append({"latent_dim": dim, "groups": groups, "scores": scores,
                        "final": json.loads((final / "metrics.json").read_text()),
                        "checkpoint": json.loads((train / "metrics.json").read_text())["checkpoints"]["small"]})
        (root / "summary.json").write_text(json.dumps(results, indent=2, default=str))
        print(f"Completed PCA{dim}/K{groups}: {scores['small']}", flush=True)


if __name__ == "__main__":
    main()
