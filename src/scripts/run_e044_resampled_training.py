"""E044: resampled-transition training, zero-init centre head and multi-subsample validation (base E036).

Stages: setup (cache latents/labels), config (pre-registration), train, evaluate, sanity, build.
Encoder, K-means, gene selection and the E10.5 source pool are identical to E036 (data seed 42).
"""

from __future__ import annotations

import argparse
import csv
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans

from src.approaches.population_transformer.nonlinear_pca import ApproximateKernelPCA, GroupTransitionTransformer
from src.m0_contract import validate_task1_output
from src.scripts.run_e028_official_only import ARCHITECTURES, read_partition, seed_all
from src.scripts.run_e029_grouped_official import group_state, state_loss
from src.scripts.run_e043_multiseed_ensemble import compare, digest

ROOT = Path("outputs/population_transformer/E044")
E043 = Path("outputs/population_transformer/E043")
E040 = Path("outputs/population_transformer/E040")
E036 = Path("outputs/population_transformer/E036/final_pca32_k32_seed42_n1500/e10_5_small_zero_0.1_1500.h5ad")
E036_SHA = "481f0daee8055073d74bad0098d94f6a275924cbd1b1a0f82a16500eed25aa8d"
FINAL_NAME = "e10_5_small_zero_0.1_1500.h5ad"
SEEDS = list(range(42, 66))
KEYS = ("proportion", "latent_mean", "latent_dispersion")
COMMON = ["--latent-dim", "32", "--groups", "32", "--seed", "42", "--threads", "4", "--device", "cpu"]
DATA_SEED, GROUPS, DIM = 42, 32, 32
SIZES85, SIZES95 = (1024, 256, 2048), (1024, 256, 512)
VAL_POOL, VAL_SUBSAMPLE, VAL_REPEATS, VAL_RNG_SEED, TRAIN_CELLS = 2000, 256, 10, 2044, 1024
RESAMPLE_OFFSET = 10_000
ARCH = ARCHITECTURES["small"]


# ------------------------------------------------------------------ pure helpers (tested)
def partition_indices(n_obs: int, sizes: tuple[int, ...], seed: int) -> list[np.ndarray]:
    """Row indices of the partitions that `read_partition` draws (same RNG call, same sort)."""
    rows = np.random.default_rng(seed).choice(n_obs, sum(sizes), replace=False)
    out, offset = [], 0
    for size in sizes:
        out.append(np.sort(rows[offset:offset + size])); offset += size
    return out


def split_pools(n_obs: int, sizes: tuple[int, int, int], seed: int, val_pool: int, val_seed: int):
    """Return dict of disjoint pools: old_train, old_val, local_test, val (new), train (everything else)."""
    old_train, old_val, test = partition_indices(n_obs, sizes, seed)
    free = np.setdiff1d(np.arange(n_obs), np.concatenate([old_train, old_val, test]))
    val = np.sort(np.random.default_rng(val_seed).choice(free, val_pool, replace=False))
    train = np.setdiff1d(np.arange(n_obs), np.concatenate([val, test]))
    return {"old_train": old_train, "old_val": old_val, "local_test": test, "val": val, "train": train}


def state_from_labels(latent: np.ndarray, labels: np.ndarray, groups: int):
    """Same output as `group_state` but with precomputed K-means labels."""
    counts = np.bincount(labels, minlength=groups)
    centers = np.zeros((groups, latent.shape[1]), np.float32); dispersion = np.zeros_like(centers)
    for group in np.flatnonzero(counts):
        values = latent[labels == group]; centers[group] = values.mean(0); dispersion[group] = values.std(0)
    state = {"proportion": (counts / counts.sum()).astype(np.float32), "latent_mean": centers, "latent_dispersion": dispersion}
    features = np.concatenate([state["proportion"][:, None], centers, dispersion, (counts == 0)[:, None].astype(np.float32)], 1)
    return state, features.astype(np.float32)


class Resampler:
    """Draws a fresh `size`-cell subsample (no replacement) of each stage's training pool per call."""

    def __init__(self, model_seed: int, pool85: np.ndarray, pool95: np.ndarray, size: int = TRAIN_CELLS):
        self.rng = np.random.default_rng(model_seed + RESAMPLE_OFFSET)
        self.pool85, self.pool95, self.size = np.asarray(pool85), np.asarray(pool95), size

    def draw(self):
        return (self.rng.choice(self.pool85, self.size, replace=False), self.rng.choice(self.pool95, self.size, replace=False))


def validation_pairs(val85: np.ndarray, val95: np.ndarray, repeats: int = VAL_REPEATS, size: int = VAL_SUBSAMPLE,
                     seed: int = VAL_RNG_SEED):
    """Fixed (same for all seeds) list of (rows85, rows95) subsample pairs drawn from the validation pools."""
    rng = np.random.default_rng(seed)
    return [(rng.choice(val85, size, replace=False), rng.choice(val95, size, replace=False)) for _ in range(repeats)]


def to_tensors(state, device):
    return {k: torch.tensor(v, device=device) for k, v in state.items()}


def make_val_set(pairs, lat85, lab85, lat95, lab95, device, groups=GROUPS):
    out = []
    for r85, r95 in pairs:
        _, feat = state_from_labels(lat85[r85], lab85[r85], groups)
        target, _ = state_from_labels(lat95[r95], lab95[r95], groups)
        out.append((torch.tensor(feat[None], device=device), to_tensors(target, device), torch.tensor(target["proportion"] > 0, device=device)))
    return out


@torch.no_grad()
def multi_val_loss(model, val_set, ids) -> float:
    model.eval()
    return float(np.mean([float(state_loss(model(x, ids), t, o)) for x, t, o in val_set]))


def fit_resampled(seed, lat85, lab85, lat95, lab95, pool85, pool95, val_set, args, device, out_dir, zero_init=True):
    torch.manual_seed(seed)
    model = GroupTransitionTransformer(DIM, GROUPS, ARCH["model_dim"], ARCH["heads"], ARCH["layers"], args.dropout,
                                       zero_init_center=zero_init).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    ids = torch.arange(GROUPS, device=device)[None]
    sampler = Resampler(seed, pool85, pool95)
    best, bad, history, best_state, best_epoch = float("inf"), 0, [], None, -1
    for epoch in range(args.epochs):
        r85, r95 = sampler.draw()
        _, feat = state_from_labels(lat85[r85], lab85[r85], GROUPS)
        target, _ = state_from_labels(lat95[r95], lab95[r95], GROUPS)
        target = to_tensors(target, device)
        model.train(); optimizer.zero_grad(set_to_none=True)
        loss = state_loss(model(torch.tensor(feat[None], device=device), ids), target, target["proportion"] > 0)
        loss.backward(); optimizer.step()
        val = multi_val_loss(model, val_set, ids)
        history.append({"epoch": epoch, "train_loss": float(loss.detach()), "validation_loss": val})
        if val < best - 1e-8:
            best, bad, best_epoch = val, 0, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience: break
    model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "epoch": best_epoch, "validation_loss": best}, out_dir / "small_checkpoint.pt")
    (out_dir / "small_history.json").write_text(json.dumps(history) + "\n")
    ran = len(history)
    return model, {"seed": seed, "best_epoch": best_epoch, "ran_epochs": ran, "val_loss_multi": best,
                   "hit_cap": bool(ran == args.epochs and best_epoch >= args.epochs - args.patience),
                   "train_loss_at_best": history[best_epoch]["train_loss"]}


def pairwise_spread(states: list[dict]) -> dict:
    """Between-seed spread of predicted states: pairwise centre RMS / proportion L1, and distance to own consensus."""
    def rms(a, b): return float(np.sqrt(np.square(np.linalg.norm(a["latent_mean"] - b["latent_mean"], axis=1)).mean()))
    def l1(a, b): return float(np.abs(a["proportion"] - b["proportion"]).sum())
    n = len(states)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    consensus = {k: np.mean([s[k] for s in states], 0) for k in KEYS}
    cons_rms = [rms(s, consensus) for s in states]; cons_l1 = [l1(s, consensus) for s in states]
    return {"n": n, "pairwise_center_rms_mean": float(np.mean([rms(states[i], states[j]) for i, j in pairs])),
            "pairwise_prop_l1_mean": float(np.mean([l1(states[i], states[j]) for i, j in pairs])),
            "consensus_center_rms_mean": float(np.mean(cons_rms)), "consensus_prop_l1_mean": float(np.mean(cons_l1)),
            "consensus_center_rms_per_seed": cons_rms, "consensus_prop_l1_per_seed": cons_l1}, consensus


def summary(values) -> dict:
    v = np.asarray(values, float)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {"mean": float(v.mean()), "median": float(med), "sd": float(v.std(ddof=1)), "min": float(v.min()),
            "max": float(v.max()), "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1)}


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


# ------------------------------------------------------------------ plumbing
def run(module, arguments):
    command = [sys.executable, "-m", module, *map(str, arguments)]
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "commands.jsonl").open("a") as stream:
        stream.write(json.dumps(command) + "\n")
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def generate_final(out, npz):
    run("src.scripts.run_e031_selective_activation",
        ["--output-dir", out, "--prediction-npz", npz, "--models", "small", "--zero-change-scales", 0.1,
         "--magnitude-gamma", 1.0, *COMMON, "--final-e10", "--n-cells", 1500, "--final-source-pool-cells", 5000])
    return Path(out) / FINAL_NAME


def load_cache():
    with np.load(ROOT / "cache.npz") as c:
        return {k: c[k] for k in c.files}


def old_ckpt_path(seed):
    base = Path("outputs/population_transformer/E035/pca32_k32_seed42/train") if seed == 42 else \
        (E040 if seed <= 45 else E043) / f"train_modelseed{seed}"
    return base / "small_checkpoint.pt"


def load_old_model(seed, device):
    model = GroupTransitionTransformer(DIM, GROUPS, ARCH["model_dim"], ARCH["heads"], ARCH["layers"], 0.05).to(device)
    saved = torch.load(old_ckpt_path(seed), map_location=device, weights_only=False)
    model.load_state_dict(saved["state_dict"]); model.eval()
    return model, saved


def input_features(path=E043 / "states" / "seed42.npz"):
    with np.load(path) as s:
        st = {k: s[f"input_{k}"].astype(np.float32) for k in KEYS}
    feat = np.concatenate([st["proportion"][:, None], st["latent_mean"], st["latent_dispersion"],
                           (st["proportion"] == 0)[:, None].astype(np.float32)], 1).astype(np.float32)
    return st, feat


@torch.no_grad()
def predict_state(model, features, device):
    model.eval()
    ids = torch.arange(GROUPS, device=device)[None]
    raw = model(torch.tensor(features[None], device=device), ids)
    return {k: v[0].cpu().numpy().astype(np.float32) for k, v in raw.items()}


def new_dir(seed, tag): return ROOT / f"train{tag}" / f"seed{seed}"


# ------------------------------------------------------------------ stages
def stage_setup(args):
    start = time.time(); seed_all(DATA_SEED, 4); ROOT.mkdir(parents=True, exist_ok=True)
    e85, genes = read_partition(Path("data/E85.h5ad"), SIZES85, DATA_SEED)
    e95, genes95 = read_partition(Path("data/E95.h5ad"), SIZES95, DATA_SEED + 1)
    assert np.array_equal(genes, genes95)
    stacked = np.concatenate([e85[0][0], e95[0][0]]); variance = stacked.var(0)
    selected = np.sort(np.argpartition(variance, -512)[-512:])
    mean = stacked[:, selected].mean(0); scale = stacked[:, selected].std(0) + 1e-4
    normalize = lambda x: ((x[:, selected] - mean) / scale).astype(np.float32)
    encoder = ApproximateKernelPCA(256, DIM, .002, .01, DATA_SEED)
    encoder.fit_embedding(np.concatenate([normalize(e85[0][0]), normalize(e95[0][0])]))
    lat_train85, lat_train95 = encoder.transform(normalize(e85[0][0])), encoder.transform(normalize(e95[0][0]))
    clusterer = MiniBatchKMeans(GROUPS, random_state=DATA_SEED, n_init=5, batch_size=512).fit(np.concatenate([lat_train85, lat_train95]))
    # all cells, only the 512 selected genes (CSC column slicing: no dense 17k x 32,285 matrix)
    pools, latents, labels, cols = {}, {}, {}, {}
    for tag, path, sizes, seed in (("85", "data/E85.h5ad", SIZES85, DATA_SEED), ("95", "data/E95.h5ad", SIZES95, DATA_SEED + 1)):
        d = ad.read_h5ad(path, backed="r")
        x = d.X[:, selected]; x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
        d.file.close()
        cols[tag] = x.astype(np.float32)
        latents[tag] = encoder.transform(((cols[tag] - mean) / scale).astype(np.float32))
        labels[tag] = clusterer.predict(latents[tag]).astype(np.int64)
        pools[tag] = split_pools(len(x), sizes, seed, VAL_POOL, VAL_RNG_SEED + int(tag))
    # consistency with read_partition
    checks = {"train85_expr_equal": bool(np.array_equal(cols["85"][pools["85"]["old_train"]], e85[0][0][:, selected])),
              "train95_expr_equal": bool(np.array_equal(cols["95"][pools["95"]["old_train"]], e95[0][0][:, selected])),
              "test95_expr_equal": bool(np.array_equal(cols["95"][pools["95"]["local_test"]], e95[2][0][:, selected])),
              "test85_expr_equal": bool(np.array_equal(cols["85"][pools["85"]["local_test"]], e85[2][0][:, selected]))}
    # E10.5 source pool state vs the one stored by E043 (identical encoder / K-means)
    d = ad.read_h5ad("data/E95.h5ad", backed="r")
    rows = partition_indices(d.n_obs, (5000, 1, 1), DATA_SEED + 1000)[0]; d.file.close()
    state, _ = state_from_labels(latents["95"][rows], labels["95"][rows], GROUPS)
    ref, _ = input_features()
    diff = {k: float(np.abs(state[k] - ref[k]).max()) for k in KEYS}
    checks["e10_source_state_max_abs_diff_vs_E043_seed42_input"] = diff
    checks["e10_source_state_close"] = all(v < 1e-4 for v in diff.values())
    # group_state (predict inside) equals the label-based state
    s_a, f_a, _ = group_state(latents["85"][pools["85"]["old_train"]], clusterer)
    s_b, f_b = state_from_labels(latents["85"][pools["85"]["old_train"]], labels["85"][pools["85"]["old_train"]], GROUPS)
    checks["state_from_labels_equals_group_state"] = bool(np.array_equal(f_a, f_b))
    cell_counts = {t: {k: int(len(v)) for k, v in pools[t].items()} for t in pools}
    disjoint = {t: bool(not (set(pools[t]["val"]) & set(pools[t]["train"])) and not (set(pools[t]["val"]) & set(pools[t]["local_test"]))
                       and not (set(pools[t]["train"]) & set(pools[t]["local_test"])) and not (set(pools[t]["val"]) & set(pools[t]["old_train"]))
                       and not (set(pools[t]["val"]) & set(pools[t]["old_val"]))) for t in pools}
    arrays = {f"lat{t}": latents[t] for t in latents} | {f"lab{t}": labels[t] for t in labels}
    for t in pools:
        for k, v in pools[t].items(): arrays[f"pool{t}_{k}"] = v
    np.savez(ROOT / "cache.npz", **arrays, kmeans_centers=clusterer.cluster_centers_)
    (ROOT / "setup_checks.json").write_text(json.dumps({"checks": checks, "cell_counts": cell_counts, "val_disjoint_from_train_test_oldtrain_oldval": disjoint}, indent=2) + "\n")
    print(json.dumps({"checks": checks, "cell_counts": cell_counts, "disjoint": disjoint}, indent=1))
    if not (checks["e10_source_state_close"] and checks["state_from_labels_equals_group_state"] and all(disjoint.values())
            and all(v for k, v in checks.items() if k.endswith("_expr_equal"))):
        raise SystemExit("SETUP CHECKS FAILED")
    print(f"setup: {time.time() - start:.0f}s")


def stage_config(args):
    path = ROOT / "config.json"
    if path.exists(): raise SystemExit("config.json already exists (pre-registration is immutable)")
    ROOT.mkdir(parents=True, exist_ok=True)
    config = {
        "experiment": "E044", "pre_registered_before_training": True, "date": "2026-10-19", "target": "E10.5 leaderboard",
        "hypothesis": "model seeds diverge because the model is fit to one fixed sample (memorising its sampling noise) and init picks "
                      "the solution; resampled training + zero-init centre head + multi-subsample validation shrinks between-seed spread "
                      "and lowers val loss toward the seed-43 level",
        "variant_all_three_together": {
            "1_resampled_training": f"each epoch: fresh {TRAIN_CELLS}-cell subsample (no replacement) of each stage training pool "
                                    f"(RNG default_rng(model_seed+{RESAMPLE_OFFSET})), group_state with fixed K-means, one AdamW step "
                                    "(E8.5 state -> E9.5 state); lr 1e-3, wd 1e-4, dropout .05, small architecture (dim 64, 4 heads, 2 layers)",
            "2_zero_init": "GroupTransitionTransformer(zero_init_center=True): center_delta weight and bias = 0",
            "3_multi_subsample_validation": f"held-out validation pool {VAL_POOL} cells/stage; val loss = mean state_loss over R={VAL_REPEATS} fixed "
                                            f"{VAL_SUBSAMPLE}-cell subsample pairs (RNG {VAL_RNG_SEED}, identical for all seeds); early stopping + ranking"},
        "pools": "per stage: local_test = E029/E035 partition 3 (E8.5 source pool 2048 / E9.5 test 512, read_partition seed 42/43); "
                 "val = 2000 cells drawn (RNG seed 2129 E8.5 / 2139 E9.5) from cells in none of {old train 1024, old val 256, local test}; "
                 "train = every other cell (includes the old train/val cells)",
        "fixed": {"data_seed": 42, "encoder": "Nystrom-RBF 256 landmarks + PCA32 on 512 genes", "kmeans_K": 32, "e10_source_pool": "5000 E9.5 cells (E036)",
                  "gamma": 1.0, "beta_zero_change": 0.1, "n_cells": 1500, "generation_seed": 42},
        "model_seeds": SEEDS, "epochs": 250, "patience": 25,
        "cap_contingency": "if most best epochs hit the cap (ran 250 epochs and best_epoch >= 225), rerun all seeds with 500 epochs (train500) and report",
        "comparison": "the 24 old E043 checkpoints are re-evaluated (no retraining) with the same 10-subsample validation metric",
        "success_criteria": {"all_required": [
            "sd of val loss (24 new seeds) < sd of val loss (24 old checkpoints, same new metric)",
            "mean pairwise RMS centre difference of E10.5 predicted states (new set) < old set",
            "median val loss (new) <= 0.0055"]},
        "files": {"N1": "new seed with lowest new val loss", "N2": "second lowest", "generation": "gamma=1, E036 path via --prediction-npz",
                  "note": "generated regardless of success; labelled with criteria outcome"},
        "known_old": {"seed43": [0.004889, 54.38], "seed53": [0.004718, 53.4], "seed42": [0.006130, 51.04], "seed45": [0.007368, 51.0], "seed44": [0.009119, 49.1]},
    }
    path.write_text(json.dumps(config, indent=2) + "\n")


def stage_train(args):
    t = time.time(); seed_all(DATA_SEED, 4); device = torch.device("cpu")
    c = load_cache(); tag = f"_{args.epochs}" if args.epochs != 250 else ""
    val_set = make_val_set(validation_pairs(c["pool85_val"], c["pool95_val"]), c["lat85"], c["lab85"], c["lat95"], c["lab95"], device)
    rows = []
    for seed in SEEDS:
        out = new_dir(seed, tag)
        if (out / "small_checkpoint.pt").exists() and (out / "row.json").exists():
            rows.append(json.loads((out / "row.json").read_text())); continue
        s = time.time()
        _, row = fit_resampled(seed, c["lat85"], c["lab85"], c["lat95"], c["lab95"], c["pool85_train"], c["pool95_train"],
                               val_set, args, device, out)
        row["seconds"] = time.time() - s
        (out / "row.json").write_text(json.dumps(row) + "\n"); rows.append(row)
        print(row, flush=True)
    (ROOT / f"train_rows{tag}.json").write_text(json.dumps(rows, indent=1) + "\n")
    cap = sum(r["hit_cap"] for r in rows)
    print(f"hit_cap: {cap}/{len(rows)}  train: {time.time() - t:.0f}s  maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")


def stage_evaluate(args):
    t = time.time(); device = torch.device("cpu"); tag = f"_{args.epochs}" if args.epochs != 250 else ""
    c = load_cache(); ids = torch.arange(GROUPS)[None]
    val_set = make_val_set(validation_pairs(c["pool85_val"], c["pool95_val"]), c["lat85"], c["lab85"], c["lat95"], c["lab95"], device)
    _, feat = input_features()
    (ROOT / "states").mkdir(exist_ok=True)
    rows, old_states, new_states = [], [], []
    for seed in SEEDS:
        om, saved = load_old_model(seed, device)
        old_val = multi_val_loss(om, val_set, ids)
        ostate = predict_state(om, feat, device)
        with np.load(E043 / "states" / f"seed{seed}.npz") as s:
            drift = max(float(np.abs(s[k] - ostate[k]).max()) for k in KEYS)
        nm = GroupTransitionTransformer(DIM, GROUPS, ARCH["model_dim"], ARCH["heads"], ARCH["layers"], 0.05, zero_init_center=True)
        ns = torch.load(new_dir(seed, tag) / "small_checkpoint.pt", map_location="cpu", weights_only=False)
        nm.load_state_dict(ns["state_dict"]); nm.eval()
        new_val = multi_val_loss(nm, val_set, ids)
        nstate = predict_state(nm, feat, device)
        np.savez(ROOT / "states" / f"new_seed{seed}{tag}.npz", **nstate, **{f"input_{k}": v for k, v in input_features()[0].items()})
        old_states.append(ostate); new_states.append(nstate)
        rows.append({"seed": seed, "old_val_original_metric": float(saved["validation_loss"]), "old_val_new_metric": old_val,
                     "new_val_new_metric": new_val, "new_best_epoch": int(ns["epoch"]), "old_state_vs_E043_npz_max_abs": drift})
    for key in ("old_val_new_metric", "new_val_new_metric"):
        order = sorted(rows, key=lambda r: r[key])
        for rank, r in enumerate(order, 1): r["rank_" + key.split("_")[0]] = rank
    with (ROOT / f"seeds_table{tag}.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    old_v, new_v = [r["old_val_new_metric"] for r in rows], [r["new_val_new_metric"] for r in rows]
    spread_old, cons_old = pairwise_spread(old_states); spread_new, cons_new = pairwise_spread(new_states)
    cross_rms = float(np.sqrt(np.square(np.linalg.norm(cons_old["latent_mean"] - cons_new["latent_mean"], axis=1)).mean()))
    cross_l1 = float(np.abs(cons_old["proportion"] - cons_new["proportion"]).sum())
    # distance of each seed to its own consensus vs val loss
    rho_old = spearman(old_v, spread_old["consensus_center_rms_per_seed"]); rho_new = spearman(new_v, spread_new["consensus_center_rms_per_seed"])
    lb = {43: 54.38, 53: 53.4, 42: 51.04, 45: 51.0, 44: 49.1}
    lb_seeds = sorted(lb, key=lambda s: -lb[s])
    by = {r["seed"]: r for r in rows}
    reranked = {s: {"LB": lb[s], "old_metric_val": by[s]["old_val_original_metric"], "old_ckpt_new_metric_val": by[s]["old_val_new_metric"],
                    "rank_in_24_old_new_metric": by[s]["rank_old"]} for s in lb_seeds}
    lb_vals = [lb[s] for s in lb_seeds]
    sp = {"spearman_LB_vs_neg_original_val": spearman(lb_vals, [-reranked[s]["old_metric_val"] for s in lb_seeds]),
          "spearman_LB_vs_neg_new_metric_val": spearman(lb_vals, [-reranked[s]["old_ckpt_new_metric_val"] for s in lb_seeds])}
    pre = json.loads((ROOT / "config.json").read_text())["success_criteria"]
    crit = {"sd_new_lt_old": summary(new_v)["sd"] < summary(old_v)["sd"],
            "pairwise_center_new_lt_old": spread_new["pairwise_center_rms_mean"] < spread_old["pairwise_center_rms_mean"],
            "median_new_le_0.0055": summary(new_v)["median"] <= 0.0055}
    crit["all_passed"] = bool(all(crit.values()))
    cap = None
    if (ROOT / f"train_rows{tag}.json").exists():
        tr = json.loads((ROOT / f"train_rows{tag}.json").read_text()); cap = {"hit_cap": int(sum(r["hit_cap"] for r in tr)), "n": len(tr),
              "best_epochs": [r["best_epoch"] for r in tr], "ran_epochs": [r["ran_epochs"] for r in tr]}
    out = {"tag": tag or "250", "val_loss_old_checkpoints_new_metric": summary(old_v), "val_loss_new_models_new_metric": summary(new_v),
           "spread_old": spread_old, "spread_new": spread_new, "consensus_old_vs_new": {"center_rms": cross_rms, "prop_l1": cross_l1},
           "spearman_val_vs_consensus_distance": {"old": rho_old, "new": rho_new}, "old_seeds_reranked": reranked, "lb_rank_agreement": sp,
           "criteria": crit, "cap": cap, "max_old_state_reproduction_drift": max(r["old_state_vs_E043_npz_max_abs"] for r in rows),
           "elapsed_seconds": time.time() - t}
    (ROOT / f"evaluation{tag}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in out if not k.startswith("spread_")}, indent=1)); print(json.dumps({"old": {k: v for k, v in spread_old.items() if "per_seed" not in k},
          "new": {k: v for k, v in spread_new.items() if "per_seed" not in k}}, indent=1))


def stage_sanity(args):
    p42 = generate_final(ROOT / "sanity" / "seed42", E043 / "states" / "seed42.npz")
    result = {"seed42_old_state_vs_E036": {"expected_sha256": E036_SHA, "new_sha256": digest(p42), "sha_identical": digest(p42) == E036_SHA, **compare(E036, p42)}}
    (ROOT / "sanity.json").write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2))
    if not result["seed42_old_state_vs_E036"]["sha_identical"]: raise SystemExit("SANITY FAILED")


def stage_build(args):
    tag = f"_{args.epochs}" if args.epochs != 250 else ""
    ev = json.loads((ROOT / f"evaluation{tag}.json").read_text())
    with (ROOT / f"seeds_table{tag}.csv").open() as stream:
        table = [{**r, "seed": int(r["seed"]), "new_val_new_metric": float(r["new_val_new_metric"])} for r in csv.DictReader(stream)]
    order = sorted(table, key=lambda r: r["new_val_new_metric"])
    genes = np.asarray(ad.read_h5ad(E036, backed="r").var_names)
    manifest = []
    for label, row in (("N1", order[0]), ("N2", order[1])):
        seed = row["seed"]; out = ROOT / "files" / f"{label}_seed{seed}{tag}"
        file = out / FINAL_NAME
        if not file.exists(): generate_final(out, ROOT / "states" / f"new_seed{seed}{tag}.npz")
        x = ad.read_h5ad(file); contract = validate_task1_output(x, genes, min_cells=1500, max_cells=1500)
        manifest.append({"name": label, "seed": seed, "new_val_loss": row["new_val_new_metric"], "file": str(file), "sha256": digest(file),
                         "zero_fraction": float((np.asarray(x.X) == 0).mean()), "criteria_all_passed": ev["criteria"]["all_passed"], "contract": contract})
    (ROOT / f"manifest{tag}.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print(json.dumps([{k: m[k] for k in ("name", "seed", "new_val_loss", "file", "sha256", "zero_fraction")} for m in manifest], indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["setup", "config", "train", "evaluate", "sanity", "build"])
    p.add_argument("--epochs", type=int, default=250); p.add_argument("--patience", type=int, default=25)
    p.add_argument("--dropout", type=float, default=.05); p.add_argument("--learning-rate", type=float, default=1e-3)
    a = p.parse_args(); t0 = time.time()
    {"setup": stage_setup, "config": stage_config, "train": stage_train, "evaluate": stage_evaluate,
     "sanity": stage_sanity, "build": stage_build}[a.stage](a)
    print(f"{a.stage}: {time.time() - t0:.0f}s, maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
