"""E031: selectively activate high-confidence zeros in grouped transitions."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans

from src.approaches.population_transformer.anchored import weighted_population_without_replacement
from src.approaches.population_transformer.gene_correlation_decoder import (
    correlation_preservation, fit_correlation_slopes_full)
from src.approaches.population_transformer.marginal_mapping import (
    calibrate_split_alpha, map_marginals, predict_group_marginals)
from src.approaches.population_transformer.nonlinear_pca import ENCODER_KINDS, GroupTransitionTransformer, build_encoder
from src.m0_contract import validate_task1_output
from src.scripts.run_e028_official_only import ARCHITECTURES, read_partition, seed_all
from src.scripts.run_e029_generate import group_expression_delta, normalize_log1p_cp10k
from src.scripts.run_e029_grouped_official import generate, generate_zero_weighted, group_state
from src.scripts.run_m3_known_population import expression_metrics


def prevalence_policy(
    source: np.ndarray,
    source_labels: np.ndarray,
    target: np.ndarray,
    target_labels: np.ndarray,
    groups: int,
    min_target_prevalence: float,
    min_prevalence_gain: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a group/gene activation mask using training prevalence only."""
    mask = np.zeros((groups, source.shape[1]), dtype=bool)
    confidence = np.zeros((groups, source.shape[1]), dtype=np.float32)
    for group in range(groups):
        left = source[source_labels == group]
        right = target[target_labels == group]
        if not len(left) or not len(right):
            continue
        source_prevalence = (left > 0).mean(0)
        target_prevalence = (right > 0).mean(0)
        gain = target_prevalence - source_prevalence
        positive_mean_delta = right.mean(0) > left.mean(0)
        mask[group] = (
            (target_prevalence >= min_target_prevalence)
            & (gain >= min_prevalence_gain)
            & positive_mean_delta
        )
        confidence[group] = gain.astype(np.float32)
    return mask, confidence


def selective_group_expression(
    base: np.ndarray,
    labels: np.ndarray,
    delta: np.ndarray,
    activation_mask: np.ndarray,
    confidence: np.ndarray,
    donor_expression: np.ndarray,
    donor_labels: np.ndarray,
    *,
    expressed_scale: float,
    activation_scale: float,
    max_activations_per_cell: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, int | float]]:
    """Adjust expressed genes and copy a capped same-group donor support into zeros."""
    base = np.asarray(base, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    result = base + np.where(base > 0, delta[labels] * np.float32(expressed_scale), 0)
    result = np.maximum(result, 0).astype(np.float32)
    rng = np.random.default_rng(seed)
    pools = {int(group): np.flatnonzero(donor_labels == group) for group in np.unique(donor_labels)}
    activations = np.zeros(len(base), dtype=np.int32)
    fallback_cells = 0
    for row, group in enumerate(labels):
        pool = pools.get(int(group))
        if pool is None or not len(pool):
            fallback_cells += 1
            continue
        donor = donor_expression[int(rng.choice(pool))]
        candidates = np.flatnonzero((base[row] == 0) & activation_mask[group] & (donor > 0))
        if len(candidates) > max_activations_per_cell:
            order = np.argsort(confidence[group, candidates], kind="stable")[-max_activations_per_cell:]
            candidates = candidates[order]
        result[row, candidates] = donor[candidates] * np.float32(activation_scale)
        activations[row] = len(candidates)
    normalized = normalize_log1p_cp10k(result)
    return normalized, {
        "total_activations": int(activations.sum()),
        "mean_activations_per_cell": float(activations.mean()),
        "max_activations_observed": int(activations.max(initial=0)),
        "cells_without_activation": int((activations == 0).sum()),
        "donor_group_fallback_cells": int(fallback_cells),
    }


def scale_prediction(prediction: dict, source_state: dict, magnitude) -> dict:
    """E040: scale predicted center displacement and log-proportion change by `magnitude`.

    `magnitude` is a scalar or (E054) one value per group.
    magnitude == 1 returns the prediction untouched (bitwise default behaviour).
    Dispersion is not scaled. Proportions are renormalised after scaling.
    """
    if np.isscalar(magnitude) and magnitude == 1.0:
        return prediction
    magnitude = np.asarray(magnitude, dtype=np.float64)
    floor = np.float64(1e-8)
    log_source = np.log(np.maximum(source_state["proportion"].astype(np.float64), floor))
    log_pred = np.log(np.maximum(prediction["proportion"].astype(np.float64), floor))
    proportion = np.exp(log_source + magnitude * (log_pred - log_source))
    proportion /= proportion.sum()
    scaled = dict(prediction)
    scaled["proportion"] = proportion.astype(np.float32)
    scaled["latent_mean"] = (source_state["latent_mean"] + magnitude * (
        prediction["latent_mean"] - source_state["latent_mean"]) if magnitude.ndim == 0 else
        source_state["latent_mean"] + magnitude[:, None] * (
        prediction["latent_mean"] - source_state["latent_mean"])).astype(np.float32)
    return scaled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e85", type=Path, default=Path("data/E85.h5ad"))
    parser.add_argument("--e95", type=Path, default=Path("data/E95.h5ad"))
    parser.add_argument("--small-checkpoint", type=Path, default=Path("outputs/population_transformer/E029/seed42_k32_n512/small_checkpoint.pt"))
    parser.add_argument("--medium-checkpoint", type=Path, default=Path("outputs/population_transformer/E029/seed42_k32_n512/medium_checkpoint.pt"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-cells", type=int, default=1024)
    parser.add_argument("--validation-cells", type=int, default=256)
    parser.add_argument("--source-pool-cells", type=int, default=2048)
    parser.add_argument("--test-cells", type=int, default=512)
    parser.add_argument("--n-cells", type=int, default=None)
    parser.add_argument("--final-e10", action="store_true")
    parser.add_argument("--final-source-pool-cells", type=int, default=5000)
    parser.add_argument("--input-genes", type=int, default=512)
    parser.add_argument("--landmarks", type=int, default=256)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument("--gamma", type=float, default=0.002)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--min-target-prevalence", type=float, default=0.10)
    parser.add_argument("--min-prevalence-gain", type=float, default=0.05)
    parser.add_argument("--expressed-scale", type=float, default=0.25)
    parser.add_argument("--activation-scale", type=float, default=0.125)
    parser.add_argument("--max-activations-per-cell", type=int, default=256)
    parser.add_argument("--zero-change-scales", nargs="+", type=float, default=None)
    parser.add_argument("--models", nargs="+", choices=["group_delta", "small", "medium"],
                        default=["group_delta", "small", "medium"])
    parser.add_argument("--magnitude-gamma", type=float, default=1.0,
                        help="E040: scale of predicted displacement/log-proportion change (1 = unchanged)")
    parser.add_argument("--group-gamma-json", type=Path, default=None,
                        help="E054: json with key 'group_gamma' (one value per group); overrides --magnitude-gamma")
    parser.add_argument("--prediction-npz", type=Path, default=None,
                        help="E043: use this predicted state (proportion/latent_mean/latent_dispersion) for 'small' instead of a checkpoint")
    parser.add_argument("--dump-prediction", type=Path, default=None,
                        help="E043: save the (post-gamma) small predicted state and the input state to this npz")
    parser.add_argument("--predict-only", action="store_true", help="E043: stop after --dump-prediction")
    parser.add_argument("--nonhvg-zero-mode", choices=["beta", "copy"], default="beta",
                        help="E049: non-input genes with zero anchor (beta = current rule)")
    parser.add_argument("--nonhvg-expressed-mode", choices=["decoder", "copy", "correlation"], default="decoder",
                        help="E049: non-input genes with expressed anchor (decoder = current rule)")
    parser.add_argument("--corr-k", type=int, default=10)
    parser.add_argument("--corr-ridge", type=float, default=1.0)
    parser.add_argument("--corr-min-cells", type=int, default=20)
    parser.add_argument("--small-architecture", nargs=3, type=int, metavar=("MODEL_DIM", "HEADS", "LAYERS"), default=None,
                        help="E052: architecture of the 'small' checkpoint (default: ARCHITECTURES['small'])")
    parser.add_argument("--marginal-mode", choices=["none", "composition", "shift", "shift_floor"], default="none",
                        help="E053: quantile-map per-gene marginals of the generator output (none = current path)")
    parser.add_argument("--marginal-bins", type=int, default=5)
    parser.add_argument("--marginal-min-cells", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generation-seed", type=int, default=None,
                        help="E046: seed of cell sampling/decoding only (data split, encoder, K-means keep --seed); default = --seed")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--encoder", choices=ENCODER_KINDS, default="nystrom", help="input encoder (nystrom = Nystrom-RBF+PCA, unchanged default; linear = plain PCA; others: see ENCODER_KINDS)")
    parser.add_argument("--ae-hidden", type=int, default=256, help="autoencoder encoder: hidden width")
    parser.add_argument("--ae-epochs", type=int, default=200, help="autoencoder encoder: epochs")
    parser.add_argument("--ae-layers", type=int, default=1, help="autoencoder encoder: hidden layers (encoder and decoder)")
    parser.add_argument("--ae-noise", type=float, default=0.0, help="autoencoder encoder: input Gaussian noise std (denoising)")
    parser.add_argument("--ae-lr", type=float, default=1e-3, help="autoencoder encoder: Adam learning rate")
    parser.add_argument("--ae-dropout", type=float, default=0.0, help="autoencoder encoder: dropout after each GELU in encoder")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads)
    gen_seed = args.seed if args.generation_seed is None else args.generation_seed
    output_cells = args.n_cells if args.n_cells is not None else args.test_cells
    if not args.final_e10 and output_cells != args.test_cells:
        raise ValueError("n_cells is only distinct from test_cells for --final-e10")
    if "_ex" in args.e85.name or "_ex" in args.e95.name:
        raise ValueError("E031 forbids _ex sources")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")

    sizes = (args.train_cells, args.validation_cells, args.source_pool_cells)
    e85, genes = read_partition(args.e85, sizes, args.seed)
    e95, target_genes = read_partition(args.e95, (args.train_cells, args.validation_cells, args.test_cells), args.seed + 1)
    if not np.array_equal(genes, target_genes):
        raise ValueError("Gene order mismatch")
    stacked = np.concatenate([e85[0][0], e95[0][0]])
    variance = stacked.var(0)
    selected = np.sort(np.argpartition(variance, -args.input_genes)[-args.input_genes:])
    mean = stacked[:, selected].mean(0)
    scale = stacked[:, selected].std(0) + 1e-4
    normalize = lambda values: ((values[:, selected] - mean) / scale).astype(np.float32)
    encoder = build_encoder(args.encoder, args.landmarks, args.latent_dim, args.gamma, args.ridge, args.seed, **(dict(hidden=args.ae_hidden, epochs=args.ae_epochs, layers=args.ae_layers, noise=args.ae_noise, lr=args.ae_lr, dropout=args.ae_dropout) if args.encoder == "autoencoder" else {}))
    encoder.fit_embedding(np.concatenate([normalize(e85[0][0]), normalize(e95[0][0])]))
    latent85 = [encoder.transform(normalize(part[0])) for part in e85]
    latent95 = [encoder.transform(normalize(part[0])) for part in e95]
    encoder.fit_decoder([latent85[0], latent95[0]], [e85[0][0], e95[0][0]])
    clusterer = MiniBatchKMeans(args.groups, random_state=args.seed, n_init=5, batch_size=512).fit(
        np.concatenate([latent85[0], latent95[0]])
    )
    states85 = [group_state(values, clusterer) for values in latent85]
    states95 = [group_state(values, clusterer) for values in latent95]
    train_labels85, train_labels95 = states85[0][2], states95[0][2]
    expression_delta = group_expression_delta(e85[0][0], train_labels85, e95[0][0], train_labels95, args.groups)
    activation_mask, confidence = prevalence_policy(
        e85[0][0], train_labels85, e95[0][0], train_labels95, args.groups,
        args.min_target_prevalence, args.min_prevalence_gain,
    )
    group_support = np.zeros((args.groups, e95[0][0].shape[1]), dtype=bool)
    for group in range(args.groups):
        members = e95[0][0][train_labels95 == group]
        if len(members):
            group_support[group] = (members > 0).any(0)

    if args.final_e10:
        if output_cells > args.final_source_pool_cells:
            raise ValueError("n_cells cannot exceed final_source_pool_cells")
        final_parts, final_genes = read_partition(args.e95, (args.final_source_pool_cells, 1, 1), args.seed + 1000)
        if not np.array_equal(genes, final_genes):
            raise ValueError("Gene order mismatch in final source pool")
        source = final_parts[0][0]
        source_latent = encoder.transform(normalize(source))
        input_state, input_features, source_labels = group_state(source_latent, clusterer)
        delta_proportion = states95[0][0]["proportion"] - states85[0][0]["proportion"]
        extrapolated_proportion = np.maximum(input_state["proportion"] + delta_proportion, 0)
        extrapolated_proportion /= extrapolated_proportion.sum()
        group_delta_prediction = {
            "proportion": extrapolated_proportion.astype(np.float32),
            "latent_mean": (input_state["latent_mean"] + states95[0][0]["latent_mean"] - states85[0][0]["latent_mean"]).astype(np.float32),
            "latent_dispersion": np.maximum(input_state["latent_dispersion"] + states95[0][0]["latent_dispersion"] - states85[0][0]["latent_dispersion"], 0).astype(np.float32),
        }
        target = None
    else:
        source = e85[2][0]
        source_latent = latent85[2]
        input_state, input_features, source_labels = states85[2]
        group_delta_prediction = {
            "proportion": states95[0][0]["proportion"].copy(),
            "latent_mean": input_state["latent_mean"] + states95[0][0]["latent_mean"] - states85[0][0]["latent_mean"],
            "latent_dispersion": np.maximum(input_state["latent_dispersion"] + states95[0][0]["latent_dispersion"] - states85[0][0]["latent_dispersion"], 0),
        }
        target = e95[2][0]
    predictions = {"group_delta": group_delta_prediction} if "group_delta" in args.models else {}
    checkpoints = {}
    ids = torch.arange(args.groups, device=device)[None]
    magnitude = args.magnitude_gamma
    if args.group_gamma_json is not None:
        magnitude = np.asarray(json.loads(args.group_gamma_json.read_text())["group_gamma"], dtype=np.float64)
        if magnitude.shape != (args.groups,):
            raise ValueError("group_gamma must have one value per group")
    for name, checkpoint_path in (("small", args.small_checkpoint), ("medium", args.medium_checkpoint)):
        if name not in args.models:
            continue
        if name == "small" and args.prediction_npz is not None:
            with np.load(args.prediction_npz) as stored:
                predictions[name] = {key: stored[key].astype(np.float32) for key in
                                     ("proportion", "latent_mean", "latent_dispersion")}
            checkpoints[name] = {"prediction_npz": str(args.prediction_npz)}
            continue
        architecture = (dict(zip(("model_dim", "heads", "layers"), args.small_architecture))
                        if name == "small" and args.small_architecture is not None else ARCHITECTURES[name])
        model = GroupTransitionTransformer(args.latent_dim, args.groups, architecture["model_dim"], architecture["heads"], architecture["layers"], 0.05).to(device)
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        with torch.no_grad():
            raw = model(torch.tensor(input_features[None], device=device), ids)
        predictions[name] = scale_prediction(
            {key: value[0].cpu().numpy().astype(np.float32) for key, value in raw.items()},
            input_state, magnitude)
        checkpoints[name] = {"epoch": int(saved["epoch"]), "validation_loss": float(saved["validation_loss"])}

    if args.dump_prediction is not None and "small" in predictions:
        args.dump_prediction.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.dump_prediction, **predictions["small"],
                 **{f"input_{key}": value for key, value in input_state.items()})
    if args.predict_only:
        return

    three_class = None
    suffix = ""
    correlation_report = None
    details = None
    if args.nonhvg_zero_mode != "beta" or args.nonhvg_expressed_mode != "decoder":
        W = None
        if args.nonhvg_expressed_mode == "correlation":
            W, correlation_report, details = fit_correlation_slopes_full(
                np.concatenate([e85[0][0], e95[0][0]]), np.concatenate([e85[1][0], e95[1][0]]), selected,
                k=args.corr_k, ridge=args.corr_ridge, min_cells=args.corr_min_cells, train_split=len(e85[0][0]))
        three_class = {"selected": selected, "W": W, "nonhvg_zero_mode": args.nonhvg_zero_mode,
                       "nonhvg_expressed_mode": args.nonhvg_expressed_mode}
        suffix = ("_zcopy" if args.nonhvg_zero_mode == "copy" else "") + (
            {"copy": "_ecopy", "correlation": "_ecorr"}.get(args.nonhvg_expressed_mode, ""))
    preservation = {}
    metrics: dict[str, dict] = {}
    contracts = {}
    activation_stats = {}
    marginal_report = None
    marginal_alpha = None
    if args.marginal_mode != "none":
        if not args.zero_change_scales or three_class is not None:
            raise ValueError("--marginal-mode requires --zero-change-scales and the default decoder")
        marginal_alpha = calibrate_split_alpha(e85[0][0], train_labels85, e95[0][0], train_labels95, args.groups,
                                               args.marginal_bins, args.marginal_min_cells)
        marginal_report = {"mode": args.marginal_mode, "alpha": marginal_alpha, "models": {}}
    for name, prediction in predictions.items():
        if args.zero_change_scales:
            anchor_zero = None
            if args.marginal_mode == "none":
                zero_matrices, labels = generate_zero_weighted(
                    prediction, input_state, source_latent, source, source_labels, encoder,
                    output_cells, gen_seed, group_support, args.zero_change_scales, three_class=three_class,
                )
            else:
                zero_matrices, labels, anchor_zero = generate_zero_weighted(
                    prediction, input_state, source_latent, source, source_labels, encoder,
                    output_cells, gen_seed, group_support, args.zero_change_scales, return_anchor_zero=True,
                )
                started = time.time()
                eff = prediction["proportion"].copy()
                eff[np.bincount(source_labels, minlength=args.groups) == 0] = 0
                eff /= eff.sum()
                present = [int(g) for g in np.flatnonzero(eff > 0)]
                shifted = args.marginal_mode in ("shift", "shift_floor")
                delta_mu = None
                if shifted:
                    loading = encoder.decoder_[:-1]
                    delta_mu = {g: (prediction["latent_mean"][g] - input_state["latent_mean"][g]) @ loading for g in present}
                marginals = predict_group_marginals(source, source_labels, present, delta_mu,
                                                    marginal_alpha if shifted else None)
                diagnostics = {}
                for beta in list(zero_matrices):
                    zero_matrices[beta], diagnostics[str(beta)] = map_marginals(
                        zero_matrices[beta], labels, source, source_labels, marginals, gen_seed,
                        keep_floor_mask=anchor_zero[beta] if args.marginal_mode == "shift_floor" else None)
                marginal_report["models"][name] = {"seconds": time.time() - started, "diagnostics": diagnostics}
                del anchor_zero
            if details is not None:  # E049 diagnostic: correlation with top-k partners vs real E9.5 train cells
                beta0 = args.zero_change_scales[0]
                baseline, _ = generate_zero_weighted(
                    prediction, input_state, source_latent, source, source_labels, encoder,
                    output_cells, gen_seed, group_support, [beta0])
                preservation[name] = correlation_preservation(
                    {"decoder": baseline[float(beta0)], suffix.strip("_") or "current": zero_matrices[float(beta0)]},
                    e95[0][0], selected, details, seed=args.seed)
                del baseline
            msuffix = {"none": "", "composition": "_mcomp", "shift": "_mshift", "shift_floor": "_mshiftf"}[args.marginal_mode]
            variants = [(f"zero_{beta:g}{suffix}{msuffix}", normalize_log1p_cp10k(matrix))
                        for beta, matrix in zero_matrices.items()]
            if not args.final_e10 and args.marginal_mode == "none":
                decoder, _ = generate(prediction, input_state, source_latent, source, source_labels, encoder, output_cells, gen_seed)
                variants.insert(0, ("decoder", normalize_log1p_cp10k(decoder)))
        else:
            variants = None
        supported = prediction["proportion"].copy()
        supported[np.bincount(source_labels, minlength=args.groups) == 0] = 0
        supported /= supported.sum()
        rows = weighted_population_without_replacement(supported, source_labels, output_cells, gen_seed)
        labels = source_labels[rows]
        rigid = normalize_log1p_cp10k(np.maximum(
            source[rows] + np.where(source[rows] > 0, expression_delta[labels] * np.float32(args.expressed_scale), 0), 0,
        ).astype(np.float32))
        if variants is None:
            selective, stats = selective_group_expression(
                source[rows], labels, expression_delta, activation_mask, confidence,
                e95[0][0], train_labels95, expressed_scale=args.expressed_scale,
                activation_scale=args.activation_scale, max_activations_per_cell=args.max_activations_per_cell,
                seed=gen_seed,
            )
            activation_stats[name] = stats
            if args.final_e10:
                variants = (("selective", selective),)
            else:
                decoder, _ = generate(prediction, input_state, source_latent, source, source_labels, encoder, output_cells, gen_seed)
                decoder = normalize_log1p_cp10k(decoder)
                variants = (("decoder", decoder), ("rigid", rigid), ("selective", selective))
        for variant, matrix in variants:
            key = f"{name}_{variant}"
            summary = {"zero_fraction": float((matrix == 0).mean()),
                       "unique_cells": int(np.unique(matrix, axis=0).shape[0]),
                       "min": float(matrix.min()), "max": float(matrix.max()),
                       "cp10k_max_abs_error": float(np.max(np.abs(np.expm1(matrix).sum(1) - 10_000)))}
            metrics[key] = summary if target is None else expression_metrics(matrix, target, args.seed) | summary
            output = ad.AnnData(matrix, obs={"group_id": labels.astype(str)}, var={"gene": genes})
            output.var_names = genes
            experiment = "E032" if args.zero_change_scales else "E031"
            output.uns.update(experiment=experiment, model=name, variant=variant, seed=args.seed,
                              sources=["E85.h5ad", "E95.h5ad"], external_ex_used=False,
                              target_stage="E10.5" if args.final_e10 else "E9.5 holdout",
                              target_data_used_for_policy=False, cell_pairing=False)
            contracts[key] = validate_task1_output(output, genes, min_cells=output_cells, max_cells=output_cells)
            filename = f"e10_5_{name}_{variant}_{output_cells}.h5ad" if args.final_e10 else f"{key}.h5ad"
            output.write_h5ad(args.output_dir / filename, compression="gzip")
    eligible = activation_mask.sum(1)
    result = {
        "metrics": metrics,
        "contracts": contracts,
        "activation_stats": activation_stats,
        "policy": {
            "eligible_group_gene_pairs": int(activation_mask.sum()),
            "eligible_genes_union": int(activation_mask.any(0).sum()),
            "eligible_per_group_min_median_max": [int(eligible.min()), float(np.median(eligible)), int(eligible.max())],
        },
        "checkpoints": checkpoints,
        "correlation_decoder": correlation_report,
        "correlation_preservation": preservation or None,
        "marginal_mapping": marginal_report,
        "nonhvg_modes": {"zero": args.nonhvg_zero_mode, "expressed": args.nonhvg_expressed_mode},
        "interpretation": "E10.5 extrapolation without target access" if args.final_e10 else "known E8.5-to-E9.5 transition only; not E10.5 predictiveness",
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
