"""E037: learned cell sets within shared groups versus fixed population summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import anndata as ad
import joblib
import numpy as np
import sklearn
import torch
from sklearn.cluster import MiniBatchKMeans
from veckit import score

from src.approaches.population_transformer.group_cell_sets import (
    GroupCellSetTransitionTransformer, sample_group_cells)
from src.approaches.population_transformer.nonlinear_pca import ApproximateKernelPCA, GroupTransitionTransformer
from src.m0_contract import validate_task1_output
from src.scripts.run_e028_official_only import ARCHITECTURES, read_partition, seed_all
from src.scripts.run_e029_generate import normalize_log1p_cp10k
from src.scripts.run_e029_grouped_official import fit_model, generate_zero_weighted, group_state, state_loss
from src.scripts.run_m3_known_population import expression_metrics


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def tensors(cells, valid, state, groups, device):
    return (torch.tensor(cells[None], device=device), torch.tensor(valid[None], device=device),
            torch.tensor(state["proportion"][None], device=device),
            torch.tensor(state["latent_mean"][None], device=device),
            torch.arange(groups, device=device)[None])


def fit_sets(name, arch, train_input, val_input, train_state, val_state, args, device):
    torch.manual_seed(args.seed)
    model = GroupCellSetTransitionTransformer(args.latent_dim, args.groups, arch["model_dim"],
        arch["heads"], arch["layers"], args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    target = {k: torch.tensor(v, device=device) for k, v in train_state.items()}
    val_target = {k: torch.tensor(v, device=device) for k, v in val_state.items()}
    best, bad, history = float("inf"), 0, []
    path = args.output_dir / f"cells_{name}_checkpoint.pt"
    if args.resume and path.exists():
        saved = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"]); model.eval()
        return model, {"epoch": saved["epoch"], "validation_loss": saved["validation_loss"],
                       "parameters": sum(p.numel() for p in model.parameters())}
    for epoch in range(args.epochs):
        model.train(); opt.zero_grad(set_to_none=True)
        loss = state_loss(model(*train_input), target, target["proportion"] > 0)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite training loss for {name}")
        loss.backward(); opt.step(); model.eval()
        with torch.no_grad():
            validation = float(state_loss(model(*val_input), val_target, val_target["proportion"] > 0))
        if not np.isfinite(validation):
            raise ValueError(f"Nonfinite validation loss for {name}")
        history.append({"epoch": epoch, "train_loss": float(loss.detach()), "validation_loss": validation})
        if validation < best - 1e-8:
            best, bad = validation, 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "validation_loss": best,
                        "architecture": arch, "latent_dim": args.latent_dim, "groups": args.groups,
                        "cells_per_group": args.cells_per_group, "seed": args.seed}, path)
        else:
            bad += 1
            if bad >= args.patience:
                break
    saved = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(saved["state_dict"]); model.eval()
    write_json(args.output_dir / f"cells_{name}_history.json", history)
    return model, {"epoch": saved["epoch"], "validation_loss": saved["validation_loss"],
                   "parameters": sum(p.numel() for p in model.parameters())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/population_transformer/E037/seed42_pca32_k32_s128_n512"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cells-per-group", type=int, default=128)
    parser.add_argument("--resume", action="store_true", help="Reuse completed checkpoints after evaluation recovery")
    args = parser.parse_args()
    args.train_cells, args.validation_cells, args.source_pool_cells, args.test_cells = 1024, 256, 2048, 512
    args.input_genes, args.landmarks, args.latent_dim, args.groups = 512, 256, 32, 32
    args.gamma, args.ridge, args.beta = .002, .01, .1
    args.epochs, args.patience, args.dropout, args.learning_rate = 250, 25, .05, .001
    root = args.output_dir; root.mkdir(parents=True, exist_ok=True)
    if (root / "config.json").exists() and not args.resume:
        raise ValueError("Existing experiment output; use a new directory")
    seed_all(args.seed, args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    effective_config = vars(args) | {"architectures": ARCHITECTURES, "scorer_seed": 0,
        "cell_set_sampling_seeds": [args.seed, args.seed + 1, args.seed + 2], "fixed_cell_sets_across_epochs": True,
        "within_group_attention_layers": 1, "learned_pool_queries": 1,
        "input": "PCA cell sets plus full-population proportions and empty mask; full centers only as output residual skip",
        "output": "proportion, latent_mean, latent_dispersion", "cell_pairing": False, "external_ex_used": False}
    if args.resume:
        previous = json.loads((root / "config.json").read_text())
        assert {k: str(v) if isinstance(v, Path) else v for k, v in effective_config.items() if k != "resume"} == {k: v for k, v in previous.items() if k != "resume"}
        write_json(root / "resume_config.json", effective_config)
    else:
        write_json(root / "config.json", effective_config)
    hashes = {}
    for path in ["data/E85.h5ad", "data/E95.h5ad", __file__,
                 "src/approaches/population_transformer/group_cell_sets.py"]:
        with Path(path).open("rb") as stream:
            hashes[path] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(root / "provenance.json", {"hashes": hashes, "python": platform.python_version(),
        "numpy": np.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__,
        "device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None})
    started = time.monotonic()
    e85, genes = read_partition(Path("data/E85.h5ad"), (1024, 256, 2048), args.seed)
    e95, g95 = read_partition(Path("data/E95.h5ad"), (1024, 256, 512), args.seed + 1)
    if not np.array_equal(genes, g95):
        raise ValueError("Gene order mismatch")
    stacked = np.concatenate([e85[0][0], e95[0][0]])
    selected = np.sort(np.argpartition(stacked.var(0), -512)[-512:])
    mean = stacked[:, selected].mean(0); scale = stacked[:, selected].std(0) + 1e-4
    normalize = lambda x: ((x[:, selected] - mean) / scale).astype(np.float32)
    enc = ApproximateKernelPCA(256, 32, .002, .01, args.seed)
    enc.fit_embedding(np.concatenate([normalize(e85[0][0]), normalize(e95[0][0])]))
    latent = [[enc.transform(normalize(p[0])) for p in stage] for stage in [e85, e95]]
    enc.fit_decoder([latent[0][0], latent[1][0]], [e85[0][0], e95[0][0]])
    km = MiniBatchKMeans(32, random_state=args.seed, n_init=5, batch_size=512).fit(np.concatenate([latent[0][0], latent[1][0]]))
    states = [[group_state(z, km) for z in stage] for stage in latent]
    joblib.dump({"encoder": enc, "clusterer": km, "selected_genes": selected, "mean": mean, "scale": scale}, root / "representation.joblib")
    set_inputs, sampling = [], {}
    for part, name in enumerate(["train", "validation", "test"]):
        cells, valid, rows = sample_group_cells(latent[0][part], states[0][part][2], 32, args.cells_per_group, args.seed + part)
        set_inputs.append(tensors(cells, valid, states[0][part][0], 32, device))
        np.savez_compressed(root / f"{name}_cell_set_rows.npz", rows=rows, valid=valid)
        counts = np.bincount(states[0][part][2], minlength=32)
        sampling[name] = {"source_cells": len(latent[0][part]), "sampled_cells": int(valid.sum()),
            "empty_groups": int((counts == 0).sum()), "truncated_groups": int((counts > args.cells_per_group).sum()),
            "full_counts": counts.tolist(), "sampled_counts": valid.sum(1).tolist()}
    write_json(root / "sampling.json", sampling)
    for name, matrix, celltypes in [("reference", e85[2][0][:512], e85[2][1][:512]), ("target", e95[2][0], e95[2][1])]:
        data = ad.AnnData(matrix, obs={"celltype": celltypes}); data.var_names = genes; data.write_h5ad(root / f"{name}.h5ad", compression="gzip")
    predictions, checkpoints = {}, {}
    ids = torch.arange(32, device=device)[None]
    observed = torch.tensor(states[1][1][0]["proportion"] > 0, device=device)
    for name, arch in ARCHITECTURES.items():
        print(f"Training summary baseline {name}", flush=True)
        baseline_dir = root / "summary_training"; baseline_dir.mkdir(exist_ok=True)
        old_output = args.output_dir; args.output_dir = baseline_dir
        baseline_path = baseline_dir / f"{name}_checkpoint.pt"
        if args.resume and baseline_path.exists():
            model = GroupTransitionTransformer(32, 32, arch["model_dim"], arch["heads"], arch["layers"], args.dropout).to(device)
            saved = torch.load(baseline_path, map_location=device, weights_only=False)
            model.load_state_dict(saved["state_dict"]); model.eval()
            checkpoint = {"epoch": saved["epoch"], "validation_loss": saved["validation_loss"],
                          "parameters": sum(p.numel() for p in model.parameters())}
        else:
            model, checkpoint = fit_model(name, arch, states[0][0][1], states[1][0][0], states[0][1][1], states[1][1][0], observed, args, device)
        args.output_dir = old_output
        with torch.no_grad():
            pred = model(torch.tensor(states[0][2][1][None], device=device), ids)
        predictions[f"summary_{name}"] = {k: v[0].cpu().numpy().astype(np.float32) for k, v in pred.items()}
        checkpoints[f"summary_{name}"] = checkpoint
        if name == "small":
            old = torch.load("outputs/population_transformer/E035/pca32_k32_seed42/train/small_checkpoint.pt", map_location=device, weights_only=False)
            exact = all(torch.equal(v, model.state_dict()[k]) for k, v in old["state_dict"].items())
            write_json(root / "baseline_reproduction.json", {"summary_small_weights_exactly_match_E035": exact})
            if not exact:
                raise ValueError("Controlled summary baseline failed reproduction")
        del model
        print(f"Training cell-set model {name}", flush=True)
        model, checkpoint = fit_sets(name, arch, set_inputs[0], set_inputs[1], states[1][0][0], states[1][1][0], args, device)
        with torch.no_grad():
            pred = model(*set_inputs[2])
        predictions[f"cells_{name}"] = {k: v[0].cpu().numpy().astype(np.float32) for k, v in pred.items()}
        checkpoints[f"cells_{name}"] = checkpoint
        print(f"Selected cells_{name}: {checkpoint}", flush=True)
        del model
    predictions["group_delta"] = {"proportion": states[1][0][0]["proportion"].copy(),
        "latent_mean": states[0][2][0]["latent_mean"] + states[1][0][0]["latent_mean"] - states[0][0][0]["latent_mean"],
        "latent_dispersion": np.maximum(states[0][2][0]["latent_dispersion"] + states[1][0][0]["latent_dispersion"] - states[0][0][0]["latent_dispersion"], 0)}
    support = np.zeros((32, len(genes)), dtype=bool)
    for group in range(32):
        members = e95[0][0][states[1][0][2] == group]
        if len(members):
            support[group] = (members > 0).any(0)
    metrics, rows, checks = {}, [], {}
    for name in [*predictions, "copy_last"]:
        print(f"Generating and scoring {name}", flush=True)
        if name == "copy_last":
            matrix, labels = e85[2][0][:512].copy(), states[0][2][2][:512]
        else:
            pred = predictions[name]
            assert all(np.isfinite(v).all() for v in pred.values())
            assert (pred["proportion"] >= 0).all() and np.isclose(pred["proportion"].sum(), 1)
            assert (pred["latent_dispersion"] >= 0).all()
            mats, labels = generate_zero_weighted(pred, states[0][2][0], latent[0][2], e85[2][0], states[0][2][2], enc, 512, args.seed, support, [.1])
            matrix = normalize_log1p_cp10k(mats[.1])
        data = ad.AnnData(matrix, obs={"group_id": labels.astype(str)}); data.var_names = genes
        data.uns.update(experiment="E037", model=name, seed=args.seed, beta=args.beta, cell_pairing=False, external_ex_used=False)
        path = root / f"{name}.h5ad"
        contract = validate_task1_output(data, genes, min_cells=512, max_cells=512)
        unique = len(np.unique(matrix, axis=0))
        cp_error = float(np.max(np.abs(np.expm1(matrix).sum(1) - 10000)))
        assert matrix.dtype == np.float32 and np.isfinite(matrix).all() and (matrix >= 0).all()
        assert unique == 512 and cp_error <= .01
        checks[name] = {"contract": contract, "unique_cells": unique, "cp10k_max_abs_error": cp_error,
                        "zero_fraction": float((matrix == 0).mean())}
        data.write_h5ad(path, compression="gzip")
        result = score(task="T1", input=str(path), target=str(root / "target.h5ad"), reference=str(root / "reference.h5ad"), seed=0)
        write_json(root / f"veckit_{name}.json", result)
        metrics[name] = result["metrics"] | expression_metrics(matrix, e95[2][0], args.seed)
        rows.append({"model": name, **{k: result["metrics"][k] for k in ["de_score", "de_direction", "mmd_u", "variogram"]},
                     **checkpoints.get(name, {}), **{k: checks[name][k] for k in ["zero_fraction", "unique_cells"]}})
        write_json(root / "metrics.json", {"metrics": metrics, "checkpoints": checkpoints, "checks": checks})
        print(f"Local {name}: {result['metrics']}", flush=True)
    fields = ["model", "de_score", "de_direction", "mmd_u", "variogram", "epoch", "validation_loss", "parameters", "zero_fraction", "unique_cells"]
    with (root / "comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    write_json(root / "validation.json", {"populations": len(checks), "checks": checks, "elapsed_seconds": time.monotonic() - started,
        "interpretation": "Known E8.5-to-E9.5 transition with held-out cells; not future-stage holdout or E10.5 score"})


if __name__ == "__main__":
    main()
