"""E043: 24 model seeds, validation-loss ranking and prediction-state ensembles (base E036, gamma=1).

Stages: config (pre-registration), train, states, sanity, build, diagnose.
Model seed varies only Transformer init/dropout; data split, encoder and K-means stay at seed 42.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np

from src.approaches.population_transformer.state_ensemble import KEYS, ensemble_states
from src.m0_contract import validate_task1_output

ROOT = Path("outputs/population_transformer/E043")
E040 = Path("outputs/population_transformer/E040")
E036 = Path("outputs/population_transformer/E036/final_pca32_k32_seed42_n1500/e10_5_small_zero_0.1_1500.h5ad")
E036_SHA = "481f0daee8055073d74bad0098d94f6a275924cbd1b1a0f82a16500eed25aa8d"
E035_TRAIN = Path("outputs/population_transformer/E035/pca32_k32_seed42/train")
SEEDS = list(range(42, 66))
NEW_SEEDS = list(range(46, 66))
COMMON = ["--latent-dim", "32", "--groups", "32", "--seed", "42", "--threads", "4", "--device", "auto"]
SCORE_NEW_LOCAL = False
FINAL_NAME = "e10_5_small_zero_0.1_1500.h5ad"
WORKERS = 3
LOCK = threading.Lock()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(module, arguments):
    command = [sys.executable, "-m", module, *map(str, arguments)]
    ROOT.mkdir(parents=True, exist_ok=True)
    with LOCK, (ROOT / "commands.jsonl").open("a") as stream:
        stream.write(json.dumps(command) + "\n")
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def parallel(function, items):
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(function, items))


def train_dir(seed):
    return E035_TRAIN if seed == 42 else (E040 if seed <= 45 else ROOT) / f"train_modelseed{seed}"


def checkpoint(seed):
    return train_dir(seed) / "small_checkpoint.pt"


def state_path(seed):
    return ROOT / "states" / f"seed{seed}.npz"


def generate_final(out, npz):
    args = ["--output-dir", out, "--prediction-npz", npz, "--models", "small", "--zero-change-scales", 0.1,
            "--magnitude-gamma", 1.0, *COMMON, "--final-e10", "--n-cells", 1500, "--final-source-pool-cells", 5000]
    run("src.scripts.run_e031_selective_activation", args)
    return Path(out) / FINAL_NAME


def compare(left, right):
    a, b = ad.read_h5ad(left), ad.read_h5ad(right)
    return {"same_genes": bool(np.array_equal(a.var_names, b.var_names)), "same_shape": a.shape == b.shape,
            "exact_matrix": bool(np.array_equal(a.X, b.X)), "max_abs_difference": float(np.max(np.abs(a.X - b.X))),
            "same_group_ids": bool(np.array_equal(a.obs["group_id"], b.obs["group_id"]))}


def load_state(seed):
    with np.load(state_path(seed)) as stored:
        return {key: stored[key] for key in KEYS}


def read_table():
    with (ROOT / "seeds_table.csv").open() as stream:
        return [{k: (float(v) if k in ("val_loss", "train_loss_at_epoch") else int(v) if k in ("seed", "epoch", "rank_val") else v)
                 for k, v in row.items()} for row in csv.DictReader(stream)]


# ---------------------------------------------------------------- stages
def stage_config():
    path = ROOT / "config.json"
    if path.exists():
        raise SystemExit("config.json already exists (pre-registration is immutable)")
    ROOT.mkdir(parents=True, exist_ok=True)
    config = {
        "experiment": "E043", "pre_registered_before_final_files": True, "date": "2026-10-15",
        "hypotheses": {"H1": "training val loss ranks checkpoints on the leaderboard (select lowest val loss among 24 seeds)",
                       "H2": "averaging predicted E10.5 states over many checkpoints is at least as good as a typical single seed"},
        "model_seeds": SEEDS, "reused_seeds": {"42": "E035 checkpoint (= E036)", "43-45": "E040 train_modelseed*"},
        "new_seeds": NEW_SEEDS, "training": "identical to E040: run_e029_grouped_official --models small --model-seed S "
        "--latent-dim 32 --groups 32 --seed 42 (250 epochs, patience 25, dropout .05, lr 1e-3)",
        "fixed": {"data_seed": 42, "encoder": "Nystrom-RBF 256 landmarks + PCA32 on 512 genes", "kmeans_K": 32,
                  "gamma": 1.0, "beta_zero_change": 0.1, "n_cells": 1500, "final_source_pool_cells": 5000,
                  "generation_seed": 42},
        "files": {
            "F1 lowest_val": "seed with lowest best-val-loss among all 24; if it is seed 43 do not duplicate the E040 file, "
                             "instead generate the 2nd lowest as F1b",
            "F2 ensemble_all": "mean over all 24 seeds of the predicted E10.5 state before generation: arithmetic mean of "
                               "latent_mean and latent_dispersion; proportions averaged arithmetically then renormalised",
            "F3 ensemble_top5": "same averaging over the 5 seeds with lowest val loss"},
        "diagnostics_not_selection": ["Spearman/Pearson of val loss vs local veckit T1 metrics (E8.5->E9.5, E035 train "
                                      "reference/target, scorer seed 0, 512 cells)",
                                      "val loss vs distance of each seed's E10.5 state to the 24-seed ensemble mean "
                                      "(proportion L1; proportion-weighted mean Euclidean displacement of group centers)",
                                      "F2/F3 vs E036 and vs seed43: zero fraction, mean |delta| pseudobulk, group-proportion L1"],
        "submission_order_recommendation": ["seed44_g1", "seed45_g1 (test H1 per E040 pre-registration)", "F1", "F2", "F3"],
        "known_before_run": {"seed42_val": 0.00613003, "seed42_LB": 51.04, "seed43_val": 0.004889453, "seed43_LB": 54.38,
                             "E034_val": 0.006229, "E034_LB": 47.3},
    }
    path.write_text(json.dumps(config, indent=2) + "\n")


def stage_train():
    def one(seed):
        out = train_dir(seed)
        if not (out / "metrics.json").exists():
            run("src.scripts.run_e029_grouped_official",
                ["--output-dir", out, "--models", "small", "--model-seed", seed, *COMMON])
    parallel(one, NEW_SEEDS)


def stage_states():
    def one(seed):
        if not state_path(seed).exists():
            run("src.scripts.run_e031_selective_activation",
                ["--output-dir", ROOT / "states" / f"gen_seed{seed}", "--small-checkpoint", checkpoint(seed), "--models", "small",
                 "--zero-change-scales", 0.1, "--magnitude-gamma", 1.0, *COMMON, "--final-e10", "--n-cells", 1500,
                 "--final-source-pool-cells", 5000, "--dump-prediction", state_path(seed), "--predict-only"])
    parallel(one, SEEDS)
    import torch
    rows = []
    for seed in SEEDS:
        saved = torch.load(checkpoint(seed), map_location="cpu", weights_only=False)
        history = json.loads((train_dir(seed) / "small_history.json").read_text())
        rows.append({"seed": seed, "checkpoint": str(checkpoint(seed)), "epoch": int(saved["epoch"]),
                     "val_loss": float(saved["validation_loss"]),
                     "train_loss_at_epoch": float(history[int(saved["epoch"])]["train_loss"]),
                     "checkpoint_sha256": digest(checkpoint(seed))})
    order = sorted(rows, key=lambda r: r["val_loss"])
    for rank, row in enumerate(order, 1):
        row["rank_val"] = rank
    with (ROOT / "seeds_table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    # the fixed input state (source pool, encoder, K-means) must be identical across seeds
    ref = np.load(state_path(42))
    same = all(all(np.array_equal(np.load(state_path(s))[f"input_{k}"], ref[f"input_{k}"]) for k in KEYS) for s in SEEDS)
    (ROOT / "input_state_check.json").write_text(json.dumps({"input_state_identical_across_seeds": same}) + "\n")
    print("input state identical:", same)


def stage_sanity():
    result = {}
    p42 = generate_final(ROOT / "sanity" / "seed42", state_path(42))
    result["seed42_vs_E036"] = {"expected_sha256": E036_SHA, "new_sha256": digest(p42), "sha_identical": digest(p42) == E036_SHA,
                                **compare(E036, p42)}
    ref43 = E040 / "seed43_g1" / FINAL_NAME
    p43 = generate_final(ROOT / "sanity" / "seed43", state_path(43))
    result["seed43_vs_E040"] = {"expected_sha256": digest(ref43), "new_sha256": digest(p43),
                                "sha_identical": digest(p43) == digest(ref43), **compare(ref43, p43)}
    (ROOT / "sanity.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not all(v["sha_identical"] for v in result.values()):
        raise SystemExit("SANITY FAILED")


def selections(table):
    order = [r["seed"] for r in sorted(table, key=lambda r: r["val_loss"])]
    return order


def stage_build():
    table = read_table(); order = selections(table)
    by_seed = {r["seed"]: r for r in table}
    genes = np.asarray(ad.read_h5ad(E036, backed="r").var_names)
    plan = []  # (name, kind, members, seed or None)
    if order[0] == 43:
        plan.append(("F1_lowest_val_is_seed43_E040_file", "existing", [43], 43))
        plan.append((f"F1b_second_lowest_seed{order[1]}", "single", [order[1]], order[1]))
    else:
        plan.append((f"F1_lowest_val_seed{order[0]}", "single", [order[0]], order[0]))
    plan.append(("F2_ensemble_all24", "ensemble", list(SEEDS), None))
    plan.append(("F3_ensemble_top5", "ensemble", order[:5], None))
    manifest = []
    (ROOT / "files").mkdir(exist_ok=True)
    for name, kind, members, seed in plan:
        out = ROOT / "files" / name
        if kind == "existing":
            file = E040 / "seed43_g1" / FINAL_NAME
        else:
            npz = state_path(seed) if kind == "single" else ROOT / "states" / f"{name}.npz"
            if kind == "ensemble":
                np.savez(npz, **ensemble_states([load_state(s) for s in members]))
            file = out / FINAL_NAME
            if not file.exists():
                generate_final(out, npz)
        x = ad.read_h5ad(file)
        contract = validate_task1_output(x, genes, min_cells=1500, max_cells=1500)
        manifest.append({"name": name, "kind": kind, "members": members, "file": str(file), "sha256": digest(file),
                         "val_loss": by_seed[seed]["val_loss"] if seed else None, "contract": contract})
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps([{k: m[k] for k in ("name", "file", "sha256", "members")} for m in manifest], indent=1))


def e105_stats(file, ref_pb, ref_prop, ref_zero=None):
    x = ad.read_h5ad(file)
    values = np.asarray(x.X)
    prop = x.obs["group_id"].value_counts(normalize=True)
    index = prop.index.union(ref_prop.index)
    return {"zero_fraction": float((values == 0).mean()),
            "mean_abs_pseudobulk_diff": float(np.abs(values.mean(0) - ref_pb).mean()),
            "group_prop_l1": float(np.abs(prop.reindex(index).fillna(0) - ref_prop.reindex(index).fillna(0)).sum()),
            "n_groups": int(len(prop))}


def spearman(a, b):
    from scipy.stats import pearsonr, spearmanr
    return {"spearman": float(spearmanr(a, b).statistic), "spearman_p": float(spearmanr(a, b).pvalue),
            "pearson": float(pearsonr(a, b).statistic)}


def stage_diagnose():
    from veckit import score
    table = read_table()
    # (a) local metrics
    old = json.loads((E040 / "diagnostics_local.json").read_text())
    old_key = {42: "g1", 43: "seed43_g1", 44: "seed44_g1", 45: "seed45_g1"}

    def gen_local(seed):
        path = ROOT / "local" / f"seed{seed}" / "small_zero_0.1.h5ad"
        if not path.exists():
            run("src.scripts.run_e031_selective_activation",
                ["--output-dir", path.parent, "--small-checkpoint", checkpoint(seed), "--models", "small", "--zero-change-scales", 0.1,
                 "--magnitude-gamma", 1.0, *COMMON])
    local = {}
    for seed in SEEDS:
        if seed in old_key:
            local[seed] = old[old_key[seed]]["metrics"]
        elif not SCORE_NEW_LOCAL:
            continue  # owner decision: not scored (only E040 seeds 42-45 have local metrics)
        else:
            gen_local(seed)
            path = ROOT / "local" / f"seed{seed}" / "small_zero_0.1.h5ad"
            local[seed] = score(task="T1", input=str(path), target=str(E035_TRAIN / "target.h5ad"),
                                reference=str(E035_TRAIN / "reference.h5ad"), seed=0)["metrics"]
    # (b) distance to the ensemble mean
    states = {s: load_state(s) for s in SEEDS}
    ens = ensemble_states(list(states.values()))
    dist = {}
    for s, st in states.items():
        w = ens["proportion"][:, None]
        disp = np.linalg.norm(st["latent_mean"] - ens["latent_mean"], axis=1)
        dist[s] = {"prop_l1": float(np.abs(st["proportion"] - ens["proportion"]).sum()),
                   "center_displacement_weighted_mean": float((disp * ens["proportion"]).sum()),
                   "center_displacement_rms_groups": float(np.sqrt((disp ** 2).mean())),
                   "dispersion_mean_abs_diff": float(np.abs(st["latent_dispersion"] - ens["latent_dispersion"]).mean())}
    val = [r["val_loss"] for r in table]
    seeds = [r["seed"] for r in table]
    scored = [i for i, s in enumerate(seeds) if s in local]
    correlations = {"local_n_seeds_scored": len(scored), "local_note": "n=4 (seeds 42-45 only); others nao pontuados por decisao do responsavel",
                    "local": {m: spearman([val[i] for i in scored], [local[seeds[i]][m] for i in scored])
                              for m in ("de_score", "de_direction", "energy_distance", "mmd_u", "variogram", "pb_rel_err", "composition_JSD")},
                    "distance_to_ensemble": {m: spearman(val, [dist[s][m] for s in seeds]) for m in dist[42]}}
    rows = [{"seed": s, "val_loss": r["val_loss"], "rank_val": r["rank_val"], **{f"local_{k}": local[s][k] if s in local else None for k in ("de_score", "de_direction", "energy_distance", "mmd_u", "variogram", "pb_rel_err", "composition_JSD")},
             **{f"dist_{k}": v for k, v in dist[s].items()}} for r in table for s in [r["seed"]]]
    with (ROOT / "seeds_diagnostics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    # F files vs E036 / seed43
    manifest = json.loads((ROOT / "manifest.json").read_text())
    refs = {"E036": E036, "seed43": E040 / "seed43_g1" / FINAL_NAME}
    ref_stats = {}
    for rname, rfile in refs.items():
        x = ad.read_h5ad(rfile)
        ref_stats[rname] = (np.asarray(x.X).mean(0), x.obs["group_id"].value_counts(normalize=True), float((np.asarray(x.X) == 0).mean()))
    files = {}
    for m in manifest:
        files[m["name"]] = {"zero_fraction_own": e105_stats(m["file"], *ref_stats["E036"][:2])["zero_fraction"],
                            **{f"vs_{r}": e105_stats(m["file"], *ref_stats[r][:2]) for r in refs}}
    files["_reference_zero_fractions"] = {"E036": ref_stats["E036"][2], "seed43": ref_stats["seed43"][2]}
    out = {"correlations_val_loss": correlations, "n_seeds": len(seeds), "files_vs_references": files,
           "scorer": "veckit T1, seed 0, 512 cells, E035 train reference/target (diagnostic only)"}
    (ROOT / "diagnostics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(correlations, indent=1)); print(json.dumps(files, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["config", "train", "states", "sanity", "build", "diagnose"])
    a = p.parse_args()
    t = time.time()
    {"config": stage_config, "train": stage_train, "states": stage_states, "sanity": stage_sanity,
     "build": stage_build, "diagnose": stage_diagnose}[a.stage]()
    print(f"{a.stage}: {time.time() - t:.0f}s")
