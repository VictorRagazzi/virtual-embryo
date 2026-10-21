"""E052: Transformers smaller than "small" (64,4,2), 10 training seeds each, on the frozen E040 pipeline.

Stages: sanity (explicit 64/4/2 vs the 55.21 file), train, summary, build (best val-loss seed per arch), diagnose (local scorer).
Model seed varies only the Transformer init/dropout; data split, encoder and K-means stay at seed 42.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np

from src.m0_contract import validate_task1_output

ROOT = Path("outputs/population_transformer/E052")
E040 = Path("outputs/population_transformer/E040")
REF_FILE = E040 / "seed43_g1_beta0.01/e10_5_small_zero_0.01_1500.h5ad"
REF_SHA = "b13b86e5517a09c956fcde4109236156fb2416425f5c29b289123ba9ed7daf17"
REF_LOCAL = E040 / "local/seed43_g1_beta0.01/small_zero_0.01.h5ad"
TRAIN_DIR = Path("outputs/population_transformer/E035/pca32_k32_seed42/train")
ARCHS = {"d32_h4_l2": (32, 4, 2), "d64_h4_l1": (64, 4, 1), "d32_h4_l1": (32, 4, 1), "d16_h2_l1": (16, 2, 1)}
SMALL = (64, 4, 2)
SEEDS = range(42, 52)
COMMON = ["--latent-dim", "32", "--groups", "32", "--seed", "42", "--threads", "4", "--device", "auto"]
FINAL = ["--final-e10", "--n-cells", 1500, "--final-source-pool-cells", 5000]
GEN = ["--models", "small", "--zero-change-scales", 0.01, "--magnitude-gamma", 1.0]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(module, arguments, log=None):
    command = [sys.executable, "-m", module, *map(str, arguments)]
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "commands.jsonl").open("a") as stream:
        stream.write(json.dumps(command) + "\n")
    if log is None:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    else:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with Path(log).open("w") as stream:
            subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)


def checkpoint_info(path):
    import torch
    saved = torch.load(path, map_location="cpu", weights_only=False)
    return {"epoch": int(saved["epoch"]), "validation_loss": float(saved["validation_loss"])}


def parameters(arch):
    from src.approaches.population_transformer.nonlinear_pca import GroupTransitionTransformer
    return int(sum(p.numel() for p in GroupTransitionTransformer(32, 32, *arch[:3], 0.05).parameters()))


def arch_args(arch):
    return ["--small-architecture", *arch]


def ckpt_path(name, seed):
    return ROOT / name / f"train_modelseed{seed}" / "small_checkpoint.pt"


def reference_checkpoint(seed):
    if seed == 42:
        return TRAIN_DIR / "small_checkpoint.pt"
    base = E040 if seed <= 45 else Path("outputs/population_transformer/E043")
    return base / f"train_modelseed{seed}/small_checkpoint.pt"


def sanity():
    out = ROOT / "sanity"
    run("src.scripts.run_e031_selective_activation",
        ["--output-dir", out, *arch_args(SMALL), "--small-checkpoint", E040 / "train_modelseed43/small_checkpoint.pt",
         *GEN, *FINAL, *COMMON])
    path = out / "e10_5_small_zero_0.01_1500.h5ad"
    result = {"expected_sha256": REF_SHA, "ref_file_sha256": digest(REF_FILE), "new_sha256": digest(path),
              "sha_identical": digest(path) == REF_SHA}
    (ROOT / "sanity.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not result["sha_identical"]:
        raise RuntimeError("E052 sanity: explicit 64/4/2 differs from the 55.21 file")


def train(jobs):
    todo = [(n, a, s) for n, a in ARCHS.items() for s in SEEDS if not (ROOT / n / f"train_modelseed{s}/metrics.json").exists()]

    def one(item):
        name, arch, seed = item
        out = ROOT / name / f"train_modelseed{seed}"
        run("src.scripts.run_e029_grouped_official",
            ["--output-dir", out, "--models", "small", "--model-seed", seed, *arch_args(arch), *COMMON], log=out / "train.log")
        return name, seed

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for name, seed in pool.map(one, todo):
            print(f"done {name} seed{seed}", flush=True)


def summary():
    result = {}
    for name, arch in {"small_ref": SMALL, **ARCHS}.items():
        runs = {}
        for seed in SEEDS:
            path = reference_checkpoint(seed) if name == "small_ref" else ckpt_path(name, seed)
            if path.exists():
                runs[seed] = checkpoint_info(path)
        losses = [r["validation_loss"] for r in runs.values()]
        result[name] = {"architecture": list(arch), "parameters": parameters(arch), "runs": runs}
        if losses:
            result[name] |= {"min": min(losses), "median": statistics.median(losses), "mean": statistics.fmean(losses),
                             "max": max(losses), "best_seed": min(runs, key=lambda s: runs[s]["validation_loss"])}
    (ROOT / "summary.json").write_text(json.dumps(result, indent=2))
    print(f"{'arch':<11}{'params':>8}{'n':>3}{'min':>9}{'median':>9}{'mean':>9}{'max':>9}  best")
    for name, r in result.items():
        if "min" in r:
            print(f"{name:<11}{r['parameters']:>8}{len(r['runs']):>3}{r['min']:>9.4f}{r['median']:>9.4f}"
                  f"{r['mean']:>9.4f}{r['max']:>9.4f}  {r['best_seed']}")
    return result


def best_seeds():
    chosen = {}
    for name in ARCHS:
        runs = {s: checkpoint_info(ckpt_path(name, s)) for s in SEEDS if ckpt_path(name, s).exists()}
        seed = min(runs, key=lambda s: runs[s]["validation_loss"])  # pre-registered: lowest val loss
        chosen[name] = (seed, runs[seed])
    return chosen


def build():
    genes = np.asarray(ad.read_h5ad(REF_FILE, backed="r").var_names)
    manifest = []
    for name, (seed, info) in best_seeds().items():
        ckpt = ckpt_path(name, seed)
        out = ROOT / "final" / f"{name}_seed{seed}"
        file = out / "e10_5_small_zero_0.01_1500.h5ad"
        if not file.exists():
            run("src.scripts.run_e031_selective_activation",
                ["--output-dir", out, *arch_args(ARCHS[name]), "--small-checkpoint", ckpt, *GEN, *FINAL, *COMMON])
        contract = validate_task1_output(ad.read_h5ad(file), genes, min_cells=1500, max_cells=1500)
        manifest.append({"arch": name, "architecture": list(ARCHS[name]), "seed": seed, "checkpoint": str(ckpt),
                         "checkpoint_sha256": digest(ckpt), **info, "parameters": parameters(ARCHS[name]),
                         "file": str(file), "sha256": digest(file), "contract": contract})
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))


def diagnose():
    from veckit import score
    points = [(f"{n}_seed{s}", ARCHS[n], ckpt_path(n, s), ROOT / "local" / f"{n}_seed{s}") for n, (s, _) in best_seeds().items()]
    if REF_LOCAL.exists():
        points.append(("small_seed43", SMALL, None, REF_LOCAL.parent))
    else:
        points.append(("small_seed43", SMALL, E040 / "train_modelseed43/small_checkpoint.pt", ROOT / "local/small_seed43"))
    local = {}
    for label, arch, ckpt, out in points:
        path = out / "small_zero_0.01.h5ad"
        if not path.exists():
            run("src.scripts.run_e031_selective_activation",
                ["--output-dir", out, *arch_args(arch), "--small-checkpoint", ckpt, *GEN, *COMMON])
        local[label] = score(task="T1", input=str(path), target=str(TRAIN_DIR / "target.h5ad"),
                             reference=str(TRAIN_DIR / "reference.h5ad"), seed=0)
    (ROOT / "diagnostics_local.json").write_text(json.dumps(local, indent=2, default=str))
    keys = ["de_score", "de_direction", "mmd_u", "variogram", "energy_distance"]
    print(f"{'point':<18}" + "".join(f"{k:>16}" for k in keys))
    for label, r in local.items():
        flat = r if isinstance(r, dict) else {}
        print(f"{label:<18}" + "".join(f"{_find(flat, k):>16}" for k in keys))


def _find(obj, key):
    # scorer output nesting is not fixed: search recursively
    if isinstance(obj, dict):
        if key in obj and not isinstance(obj[key], dict):
            v = obj[key]
            return f"{v:.4f}" if isinstance(v, (int, float)) else str(v)
        for v in obj.values():
            r = _find(v, key)
            if r != "-":
                return r
    return "-"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["sanity", "train", "summary", "build", "diagnose"])
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    t = time.time()
    {"sanity": sanity, "train": lambda: train(a.jobs), "summary": summary, "build": build, "diagnose": diagnose}[a.stage]()
    print(f"{a.stage}: {time.time() - t:.0f}s")
