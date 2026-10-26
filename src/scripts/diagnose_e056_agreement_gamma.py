"""E056: per-group gamma from checkpoint agreement (signal-to-noise across seeds); E057: inverted E054 profile.

Same representation as E036/E040/E054/E055 (seed 42). Per K-means group k, D_sk = predicted
E9.5->E10.5 center displacement of checkpoint s (24 shared-representation seeds, final E9.5 pool).
E056 (pre-registered): SNR_k = ||mean_s D_sk||^2 / sum_dims var_s D_sk, r_k = SNR_k/(SNR_k + lambda),
lambda = median SNR over valid groups (>= min cells in E8.5/E9.5 train and the pool), weighted mean 1
over valid groups; groups that are not valid keep r_k = 1. E057 (post hoc): r_k = 1/r_k(E054).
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e85", type=Path, default=Path("data/E85.h5ad"))
    parser.add_argument("--e95", type=Path, default=Path("data/E95.h5ad"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/population_transformer/E056"))
    parser.add_argument("--e057-dir", type=Path, default=Path("outputs/population_transformer/E057"))
    parser.add_argument("--e055-profile", type=Path, default=Path("outputs/population_transformer/E055/group_gamma_lb1.25.json"))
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
    ids = torch.arange(groups)[None]
    per_ckpt = {}
    for seed, path in default_checkpoints():
        arch = ARCHITECTURES["small"]
        model = GroupTransitionTransformer(dim, groups, arch["model_dim"], arch["heads"], arch["layers"], 0.05)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"])
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(final_features[None]), ids)["latent_mean"][0].numpy().astype(np.float64)
        per_ckpt[seed] = pred - final_state["latent_mean"]

    D = np.array(list(per_ckpt.values()))  # seeds x groups x dim
    signal = (D.mean(0) ** 2).sum(1)
    noise = D.var(0, ddof=1).sum(1)
    snr = signal / np.maximum(noise, 1e-12)
    lam = float(np.median(snr[ok]))
    weights = final_state["proportion"].astype(np.float64)

    def normalized(raw: np.ndarray, valid: np.ndarray, w: np.ndarray) -> np.ndarray:
        r = np.ones(groups)
        r[valid] = raw[valid] / (w[valid] * raw[valid]).sum() * w[valid].sum()
        return r

    r1 = normalized(snr / (snr + lam), ok, weights)
    e054 = json.loads(args.e054_profile.read_text())
    e054_r, e054_valid = np.array(e054["r_k"]), np.array(e054["valid_groups"])
    valid54 = np.zeros(groups, bool); valid54[e054_valid] = True
    d54 = json.loads(Path("outputs/population_transformer/E054/diagnostics.json").read_text())["summary"]
    w54 = np.array(d54["target_counts"], float)
    r3 = normalized(1.0 / e054_r, valid54, w54)
    e055_r = np.array(json.loads(args.e055_profile.read_text())["r_k"])
    rho = lambda a, b, m: float(spearmanr(a[m], b[m]).statistic)
    report = {
        "valid_groups": np.flatnonzero(ok).tolist(), "lambda_median_snr": lam,
        "snr": snr.round(3).tolist(),
        "spearman_snr_vs_group_size": rho(snr, weights, ok),
        "e056_spearman_r_vs_e055_r": rho(r1, e055_r, ok),
        "e056_spearman_r_vs_e054_r": rho(r1, e054_r, ok & valid54),
        "e056_gate_submit": rho(r1, e055_r, ok) <= 0.5,
        "e056_group_gamma_range": [float(args.gamma_lb * r1.min()), float(args.gamma_lb * r1.max())],
        "e057_group_gamma_range": [float(args.gamma_lb * r3.min()), float(args.gamma_lb * r3.max())],
    }
    for out_dir, r, name in ((args.output_dir, r1, "E056 checkpoint agreement snr/(snr+lambda), lambda = median snr, weighted mean 1 over valid groups (E9.5 pool proportions), small groups r=1"),
                             (args.e057_dir, r3, "E057 inverted E054 r_k (1/r), weighted mean 1 over E054 valid groups (E054 target counts), others r=1; post hoc sign check")):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"group_gamma_lb{args.gamma_lb:g}.json").write_text(json.dumps(
            {"group_gamma": (args.gamma_lb * r).tolist(), "r_k": r.tolist(), "gamma_lb": args.gamma_lb, "source": name}, indent=2) + "\n")
        (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    (args.output_dir / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
