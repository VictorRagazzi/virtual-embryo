"""E054: diagnostic of a per-group magnitude gamma (no generation, no new training).

Rebuilds the E036/E040 representation (seed 42: partitions, Nystrom+PCA32, K-means K32),
runs every shared-representation small checkpoint once on the local held-out pair
(E8.5 pool test -> E9.5 test, no cell pairing) and on the final E9.5 pool (E10.5 input),
and measures per K-means group:

- gamma_k* = <d_pred, d_true> / ||d_pred||^2 on latent centers (d = center - source center),
  with a bootstrap over target cells;
- consistency of gamma_k* across checkpoints (Spearman);
- honest gain: gammas fit on one half of the target cells, residual measured on the other half,
  for global gamma, per-group gamma and per-group gamma shrunk toward the global one;
- E10.5 side (no target): ratio ||d_pred(E9.5->E10.5)|| / ||d_true(E8.5->E9.5 train)|| per group.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.cluster import MiniBatchKMeans

from src.approaches.population_transformer.nonlinear_pca import GroupTransitionTransformer, build_encoder
from src.scripts.run_e028_official_only import ARCHITECTURES, read_partition, seed_all
from src.scripts.run_e029_grouped_official import group_state


def default_checkpoints() -> list[tuple[int, Path]]:
    root = Path("outputs/population_transformer")
    found = [(42, root / "E035/pca32_k32_seed42/train/small_checkpoint.pt")]
    found += [(seed, root / f"E040/train_modelseed{seed}/small_checkpoint.pt") for seed in (43, 44, 45)]
    found += [(seed, root / f"E043/train_modelseed{seed}/small_checkpoint.pt") for seed in range(46, 66)]
    return [(seed, path) for seed, path in found if path.exists()]


def optimal_gamma(d_pred: np.ndarray, d_true: np.ndarray) -> np.ndarray:
    """Per-row least-squares scalar: argmin_g ||d_true - g d_pred||^2."""
    return (d_pred * d_true).sum(1) / np.maximum((d_pred * d_pred).sum(1), 1e-12)


def global_gamma(d_pred: np.ndarray, d_true: np.ndarray, weights: np.ndarray) -> float:
    return float((weights * (d_pred * d_true).sum(1)).sum() / max((weights * (d_pred * d_pred).sum(1)).sum(), 1e-12))


def residual(d_pred, d_true, gammas, weights) -> float:
    return float((weights * ((d_true - gammas[:, None] * d_pred) ** 2).sum(1)).sum())


def target_centers(latent: np.ndarray, labels: np.ndarray, groups: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(labels, minlength=groups)
    centers = np.zeros((groups, latent.shape[1]))
    for group in np.flatnonzero(counts):
        centers[group] = latent[labels == group].mean(0)
    return centers, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e85", type=Path, default=Path("data/E85.h5ad"))
    parser.add_argument("--e95", type=Path, default=Path("data/E95.h5ad"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/population_transformer/E054"))
    parser.add_argument("--train-cells", type=int, default=1024)
    parser.add_argument("--validation-cells", type=int, default=256)
    parser.add_argument("--source-pool-cells", type=int, default=2048)
    parser.add_argument("--test-cells", type=int, default=512)
    parser.add_argument("--final-source-pool-cells", type=int, default=5000)
    parser.add_argument("--input-genes", type=int, default=512)
    parser.add_argument("--landmarks", type=int, default=256)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument("--gamma", type=float, default=0.002)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--min-group-cells", type=int, default=10, help="groups with fewer source or target cells are excluded")
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--splits", type=int, default=50)
    parser.add_argument("--shrinkage", nargs="+", type=float, default=[1.0, 4.0, 16.0],
                        help="lambda in gamma_k = (n_k gamma_k* + lambda gamma_g)/(n_k + lambda), n_k in target cells / 10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--checkpoints-dir", type=Path, default=None,
                        help="E061: use <dir>/train_modelseed{S}/small_checkpoint.pt instead of default_checkpoints()")
    parser.add_argument("--checkpoint-seeds", nargs="+", type=int, default=list(range(42, 66)))
    parser.add_argument("--encoder", choices=["nystrom", "linear"], default="nystrom", help="E061: input encoder (nystrom = Nystrom-RBF+PCA, unchanged default; linear = plain PCA)")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads)
    rng = np.random.default_rng(args.seed)

    # Representation: identical to run_e031_selective_activation (E036/E040/E043).
    e85, genes = read_partition(args.e85, (args.train_cells, args.validation_cells, args.source_pool_cells), args.seed)
    e95, _ = read_partition(args.e95, (args.train_cells, args.validation_cells, args.test_cells), args.seed + 1)
    stacked = np.concatenate([e85[0][0], e95[0][0]])
    variance = stacked.var(0)
    selected = np.sort(np.argpartition(variance, -args.input_genes)[-args.input_genes:])
    mean = stacked[:, selected].mean(0)
    scale = stacked[:, selected].std(0) + 1e-4
    normalize = lambda values: ((values[:, selected] - mean) / scale).astype(np.float32)
    encoder = build_encoder(args.encoder, args.landmarks, args.latent_dim, args.gamma, args.ridge, args.seed)
    encoder.fit_embedding(np.concatenate([normalize(e85[0][0]), normalize(e95[0][0])]))
    latent85 = [encoder.transform(normalize(part[0])) for part in e85]
    latent95 = [encoder.transform(normalize(part[0])) for part in e95]
    clusterer = MiniBatchKMeans(args.groups, random_state=args.seed, n_init=5, batch_size=512).fit(
        np.concatenate([latent85[0], latent95[0]]))
    train85, _, _ = group_state(latent85[0], clusterer)
    train95, _, _ = group_state(latent95[0], clusterer)
    local_state, local_features, local_labels = group_state(latent85[2], clusterer)
    target_latent = latent95[2]
    target_labels = clusterer.predict(target_latent)
    final_parts, _ = read_partition(args.e95, (args.final_source_pool_cells, 1, 1), args.seed + 1000)
    final_state, final_features, final_labels = group_state(encoder.transform(normalize(final_parts[0][0])), clusterer)
    del e85, e95, final_parts, stacked

    source_counts = np.bincount(local_labels, minlength=args.groups)
    full_centers, target_counts = target_centers(target_latent, target_labels, args.groups)
    valid = (source_counts >= args.min_group_cells) & (target_counts >= args.min_group_cells)
    weights = np.where(valid, target_counts / target_counts.sum(), 0.0)
    d_true = full_centers - local_state["latent_mean"]

    if args.checkpoints_dir is not None:
        checkpoints = [(seed, args.checkpoints_dir / f"train_modelseed{seed}/small_checkpoint.pt") for seed in args.checkpoint_seeds]
        checkpoints = [(seed, path) for seed, path in checkpoints if path.exists()]
        if not checkpoints:
            raise FileNotFoundError(f"no small_checkpoint.pt found under {args.checkpoints_dir} for seeds {args.checkpoint_seeds}")
    else:
        checkpoints = default_checkpoints()
    ids = torch.arange(args.groups)[None]
    per_ckpt = {}
    for seed, path in checkpoints:
        model = GroupTransitionTransformer(args.latent_dim, args.groups, ARCHITECTURES["small"]["model_dim"],
                                           ARCHITECTURES["small"]["heads"], ARCHITECTURES["small"]["layers"], 0.05)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        with torch.no_grad():
            local_pred = model(torch.tensor(local_features[None]), ids)["latent_mean"][0].numpy().astype(np.float64)
            final_pred = model(torch.tensor(final_features[None]), ids)["latent_mean"][0].numpy().astype(np.float64)
        d_pred = local_pred - local_state["latent_mean"]
        g_k = optimal_gamma(d_pred, d_true)
        g_glob = global_gamma(d_pred[valid], d_true[valid], weights[valid])

        # Bootstrap over target cells (source state fixed, as in inference).
        boot = np.empty((args.bootstrap, args.groups))
        for b in range(args.bootstrap):
            rows = rng.integers(0, len(target_latent), len(target_latent))
            centers, _ = target_centers(target_latent[rows], target_labels[rows], args.groups)
            boot[b] = optimal_gamma(d_pred, centers - local_state["latent_mean"])
        low, high = np.percentile(boot, [2.5, 97.5], axis=0)

        # Split-half honest gain: fit on half A, evaluate on half B.
        gains = {"global": [], "per_group": [], **{f"shrunk_{lam:g}": [] for lam in args.shrinkage}}
        unit = {key: [] for key in gains}
        for _ in range(args.splits):
            perm = rng.permutation(len(target_latent))
            a, b_rows = perm[: len(perm) // 2], perm[len(perm) // 2:]
            ca, na = target_centers(target_latent[a], target_labels[a], args.groups)
            cb, _ = target_centers(target_latent[b_rows], target_labels[b_rows], args.groups)
            ok = valid & (na > 0) & (np.bincount(target_labels[b_rows], minlength=args.groups) > 0)
            wa = np.where(ok, weights, 0.0)
            ta, tb = ca - local_state["latent_mean"], cb - local_state["latent_mean"]
            gg = global_gamma(d_pred[ok], ta[ok], wa[ok])
            gk = np.where(ok, optimal_gamma(d_pred, ta), gg)
            candidates = {"global": np.full(args.groups, gg), "per_group": gk}
            for lam in args.shrinkage:
                n_k = na / 10.0
                candidates[f"shrunk_{lam:g}"] = (n_k * gk + lam * gg) / (n_k + lam)
            base = residual(d_pred[ok], tb[ok], np.ones(ok.sum()), wa[ok])
            for key, gam in candidates.items():
                gains[key].append(1 - residual(d_pred[ok], tb[ok], gam[ok], wa[ok]) / base)
                unit[key].append(residual(d_pred[ok], tb[ok], gam[ok], wa[ok]))

        train_true = np.linalg.norm(train95["latent_mean"] - train85["latent_mean"], axis=1)
        final_norm = np.linalg.norm(final_pred - final_state["latent_mean"], axis=1)
        per_ckpt[seed] = {
            "checkpoint": str(path), "epoch": int(saved["epoch"]), "validation_loss": float(saved["validation_loss"]),
            "gamma_global": g_glob,
            "gamma_group": g_k.tolist(),
            "gamma_group_ci95": [low.tolist(), high.tolist()],
            "groups_ci_excludes_global": int((valid & ((high < g_glob) | (low > g_glob))).sum()),
            "groups_ci_excludes_one": int((valid & ((high < 1) | (low > 1))).sum()),
            "heldout_residual_reduction_vs_gamma1": {key: [float(np.mean(v)), float(np.std(v))] for key, v in gains.items()},
            "per_group_beats_global_fraction": float(np.mean(np.array(unit["per_group"]) < np.array(unit["global"]))),
            "e105_displacement_ratio": (final_norm / np.maximum(train_true, 1e-8)).tolist(),
        }
        print(seed, f"gamma_global={g_glob:.3f}", "reduction",
              {k: round(v[0], 4) for k, v in per_ckpt[seed]["heldout_residual_reduction_vs_gamma1"].items()}, flush=True)

    seeds = list(per_ckpt)
    G = np.array([per_ckpt[s]["gamma_group"] for s in seeds])[:, valid]
    R = np.array([per_ckpt[s]["e105_displacement_ratio"] for s in seeds])[:, valid]
    pair = lambda M: [spearmanr(M[i], M[j]).statistic for i in range(len(M)) for j in range(i + 1, len(M))]
    rho_gamma, rho_ratio = pair(G), pair(R)
    cross_gamma_vs_ratio = [spearmanr(G[i], R[i]).statistic for i in range(len(G))]
    median_gamma = np.median(G, 0)
    summary = {
        "valid_groups": int(valid.sum()),
        "valid_group_ids": np.flatnonzero(valid).tolist(),
        "source_counts": source_counts.tolist(), "target_counts": target_counts.tolist(),
        "spearman_gamma_k_across_checkpoints": {"median": float(np.median(rho_gamma)), "q25": float(np.percentile(rho_gamma, 25)), "q75": float(np.percentile(rho_gamma, 75))},
        "spearman_e105_ratio_across_checkpoints": {"median": float(np.median(rho_ratio)), "q25": float(np.percentile(rho_ratio, 25)), "q75": float(np.percentile(rho_ratio, 75))},
        "spearman_gamma_k_vs_e105_ratio_median": float(np.median(cross_gamma_vs_ratio)),
        "median_gamma_k_over_checkpoints": dict(zip(np.flatnonzero(valid).tolist(), median_gamma.round(3).tolist())),
        "fraction_checkpoints_gamma_k_above_1": dict(zip(np.flatnonzero(valid).tolist(), (G > 1).mean(0).round(3).tolist())),
        "median_heldout_reduction": {key: float(np.median([per_ckpt[s]["heldout_residual_reduction_vs_gamma1"][key][0] for s in seeds]))
                                     for key in per_ckpt[seeds[0]]["heldout_residual_reduction_vs_gamma1"]},
        "median_groups_ci_excludes_global": float(np.median([per_ckpt[s]["groups_ci_excludes_global"] for s in seeds])),
    }
    (args.output_dir / "diagnostics.json").write_text(json.dumps({"summary": summary, "checkpoints": per_ckpt}, indent=2) + "\n")
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
