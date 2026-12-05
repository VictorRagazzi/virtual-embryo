"""E055: per-group gamma from trajectory continuity (no target, no generation).

Same representation as E036/E040/E054 (seed 42). For each K-means group k:
u_k = predicted E9.5->E10.5 center displacement (given checkpoint, final E9.5 pool),
v_k = observed E8.5->E9.5 center displacement on the training partitions,
c_k = cos(u_k, v_k) (0 if the group has < min cells in any of the three states).
Pre-registered rule: r_k = 1 + alpha c_k, weighted mean 1 over the E9.5 pool proportions,
gamma_k = gamma_lb r_k.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.cluster import MiniBatchKMeans

from src.approaches.population_transformer.nonlinear_pca import ApproximateKernelPCA, GroupTransitionTransformer
from src.scripts.diagnose_e054_group_gamma import default_checkpoints
from src.scripts.run_e028_official_only import ARCHITECTURES, read_partition, seed_all
from src.scripts.run_e029_grouped_official import group_state


def continuity(u: np.ndarray, v: np.ndarray, ok: np.ndarray) -> np.ndarray:
    cos = (u * v).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12)
    return np.where(ok, cos, 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e85", type=Path, default=Path("data/E85.h5ad"))
    parser.add_argument("--e95", type=Path, default=Path("data/E95.h5ad"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/population_transformer/E055"))
    parser.add_argument("--checkpoint-seed", type=int, default=43)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--gamma-lb", type=float, default=1.25)
    parser.add_argument("--min-group-cells", type=int, default=10)
    parser.add_argument("--e054-profile", type=Path, default=Path("outputs/population_transformer/E054/group_gamma_lb1.25.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads)
    groups, dim = 32, 32

    # Representation: identical to run_e031_selective_activation defaults.
    e85, _ = read_partition(args.e85, (1024, 256, 2048), args.seed)
    e95, _ = read_partition(args.e95, (1024, 256, 512), args.seed + 1)
    stacked = np.concatenate([e85[0][0], e95[0][0]])
    selected = np.sort(np.argpartition(stacked.var(0), -512)[-512:])
    mean, scale = stacked[:, selected].mean(0), stacked[:, selected].std(0) + 1e-4
    normalize = lambda values: ((values[:, selected] - mean) / scale).astype(np.float32)
    encoder = ApproximateKernelPCA(256, dim, 0.002, 0.01, args.seed)
    encoder.fit_embedding(np.concatenate([normalize(e85[0][0]), normalize(e95[0][0])]))
    latent85, latent95 = encoder.transform(normalize(e85[0][0])), encoder.transform(normalize(e95[0][0]))
    clusterer = MiniBatchKMeans(groups, random_state=args.seed, n_init=5, batch_size=512).fit(
        np.concatenate([latent85, latent95]))
    train85, _, labels85 = group_state(latent85, clusterer)
    train95, _, labels95 = group_state(latent95, clusterer)
    final_parts, _ = read_partition(args.e95, (5000, 1, 1), args.seed + 1000)
    final_state, final_features, final_labels = group_state(encoder.transform(normalize(final_parts[0][0])), clusterer)
    del e85, e95, final_parts, stacked

    counts = [np.bincount(x, minlength=groups) for x in (labels85, labels95, final_labels)]
    ok = np.all([c >= args.min_group_cells for c in counts], axis=0)
    v = train95["latent_mean"] - train85["latent_mean"]
    ids = torch.arange(groups)[None]
    per_ckpt = {}
    for seed, path in default_checkpoints():
        arch = ARCHITECTURES["small"]
        model = GroupTransitionTransformer(dim, groups, arch["model_dim"], arch["heads"], arch["layers"], 0.05)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"])
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(final_features[None]), ids)["latent_mean"][0].numpy().astype(np.float64)
        per_ckpt[seed] = continuity(pred - final_state["latent_mean"], v, ok)

    c = per_ckpt[args.checkpoint_seed]
    weights = final_state["proportion"].astype(np.float64)
    r = 1 + args.alpha * c
    r /= (weights * r).sum()
    e054 = np.array(json.loads(args.e054_profile.read_text())["r_k"])
    both = ok & (np.abs(e054 - 1) > 1e-9)
    C = np.array(list(per_ckpt.values()))[:, ok]
    pairs = [spearmanr(C[i], C[j]).statistic for i in range(len(C)) for j in range(i + 1, len(C))]
    rho_e054 = float(spearmanr(r[both], e054[both]).statistic)
    report = {
        "valid_groups": np.flatnonzero(ok).tolist(),
        "continuity_checkpoint": c.round(3).tolist(),
        "continuity_median_over_checkpoints": np.median(np.array(list(per_ckpt.values())), 0).round(3).tolist(),
        "spearman_continuity_across_checkpoints_median": float(np.median(pairs)),
        "spearman_r_vs_e054_r": rho_e054, "groups_compared_with_e054": int(both.sum()),
        "gate_submit": rho_e054 <= 0.5,
        "group_gamma_range": [float(args.gamma_lb * r.min()), float(args.gamma_lb * r.max())],
    }
    profile = {"group_gamma": (args.gamma_lb * r).tolist(), "r_k": r.tolist(), "gamma_lb": args.gamma_lb,
               "alpha": args.alpha, "checkpoint_seed": args.checkpoint_seed,
               "source": "E055 continuity cos(pred E9.5->E10.5, observed E8.5->E9.5 train); weighted mean of r over E9.5 pool proportions = 1"}
    (args.output_dir / f"group_gamma_lb{args.gamma_lb:g}.json").write_text(json.dumps(profile, indent=2) + "\n")
    (args.output_dir / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
