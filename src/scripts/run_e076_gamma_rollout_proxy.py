"""E076: γ por passo num rollout de 2 passos com verdade conhecida (só inferência, sem retreino).

Proxy: checkpoint original do 64,94 (ae_p48_h256_e200 s53, treinado só em E8.5→E9.5; encoder ajustado em
E8.5+E9.5 exatamente como em run_e031_selective_activation). Rollout E8.5 real (pool ~16,7k) → E9.5 previsto
(5.000) → E10.5 previsto (1.500), com o mesmo passo do E075 (rollout_step), β=0 e as mesmas seeds.
Referência: passo único E9.5 real (pool 5.000) → E10.5 com γ=3 deve reproduzir o 64,94.

    uv run --no-sync python -m src.scripts.run_e076_gamma_rollout_proxy --output-dir outputs/population_transformer/E076/run
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans

from src.approaches.population_transformer.nonlinear_pca import GroupTransitionTransformer, build_encoder
from src.m0_contract import validate_task1_output
from src.scripts.run_e028_official_only import ARCHITECTURES, read_partition, seed_all
from src.scripts.run_e029_grouped_official import group_state
from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step

GRID = [(3, 3), (3, 2), (3, 1), (2, 2), (2, 1), (1.5, 1.5), (1, 1)]


def diagnostics(matrix, real_max):
    counts = np.expm1(matrix.astype(np.float64))
    share = counts.max(1) / counts.sum(1)
    return {"cells": int(matrix.shape[0]), "pct_cells_max_above_real": float(100 * (matrix.max(1) > real_max).mean()),
            "top_gene_share_median": float(np.median(share)), "top_gene_share_p90": float(np.quantile(share, .9)),
            "nonzero_median": float(np.median(matrix[matrix > 0])), "zero_fraction": float((matrix == 0).mean()),
            "mean_expression": float(matrix.mean(dtype=np.float64))}


def stored_max(path):
    with h5py.File(path, "r") as f:
        data = f["X"]["data"]
        return float(max(np.max(data[s:s + 50_000_000]) for s in range(0, data.shape[0], 50_000_000)))


def build_original_pipeline(e85_path, e95_path, checkpoint, seed, device):
    """Encoder/K-means/modelo idênticos ao run_e031 (--encoder autoencoder --input-genes 512 --latent-dim 48 --ae-hidden 256)."""
    e85, genes = read_partition(e85_path, (1024, 256, 2048), seed)
    e95, g95 = read_partition(e95_path, (1024, 256, 512), seed + 1)
    if not np.array_equal(genes, g95): raise ValueError("Gene order mismatch")
    stacked = np.concatenate([e85[0][0], e95[0][0]]); variance = stacked.var(0)
    sel = np.sort(np.argpartition(variance, -512)[-512:])
    mean = stacked[:, sel].mean(0); scale = stacked[:, sel].std(0) + 1e-4; del stacked
    normalize = lambda x: ((x[:, sel] - mean) / scale).astype(np.float32)
    encoder = build_encoder("autoencoder", 256, 48, 0.002, 0.01, seed, hidden=256, epochs=200, layers=1,
                            noise=0.0, lr=1e-3, dropout=0.0)
    encoder.fit_embedding(np.concatenate([normalize(e85[0][0]), normalize(e95[0][0])]))
    lat85, lat95 = encoder.transform(normalize(e85[0][0])), encoder.transform(normalize(e95[0][0]))
    encoder.fit_decoder([lat85, lat95], [e85[0][0], e95[0][0]])
    clusterer = MiniBatchKMeans(32, random_state=seed, n_init=5, batch_size=512).fit(np.concatenate([lat85, lat95]))
    lab85, lab95 = group_state(lat85, clusterer)[2], group_state(lat95, clusterer)[2]
    arch = ARCHITECTURES["small"]
    model = GroupTransitionTransformer(48, 32, arch["model_dim"], arch["heads"], arch["layers"], 0.05).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["state_dict"]); model.eval()
    return genes, e85, e95, lab85, lab95, normalize, encoder, clusterer, model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e85", type=Path, default=Path("data/E85.h5ad"))
    p.add_argument("--e95", type=Path, default=Path("data/E95.h5ad"))
    p.add_argument("--e105", type=Path, default=Path("data/E105.h5ad"))
    p.add_argument("--checkpoint", type=Path,
                   default=Path("outputs/population_transformer/E069/train/ae_p48_h256_e200_s53/small_checkpoint.pt"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--n-cells", type=int, default=1500); p.add_argument("--ref-pool-cells", type=int, default=5000)
    p.add_argument("--mid-cells", type=int, default=5000); p.add_argument("--step1-pool-cells", type=int, default=16667)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="auto = cuda se disponível, como no run_e031 original (CPU não reproduz o 64,94 bit a bit)")
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True); seed_all(args.seed, args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu"); t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)
    (args.output_dir / "config.json").write_text(json.dumps(vars(args) | {"grid": GRID}, indent=2, default=str) + "\n")

    genes, e85, e95, lab85, lab95, normalize, encoder, clusterer, model = build_original_pipeline(
        args.e85, args.e95, args.checkpoint, args.seed, device)
    log("encoder/K-means/checkpoint prontos")

    step = lambda src, sup, n, gamma: rollout_step(model, encoder, normalize, clusterer, src, sup, n, args.seed,
                                                   gamma, args.beta, 32, device)
    real_max = {"E10.5": stored_max(args.e105), "E9.5": stored_max(args.e95)}
    report = {"real_max": real_max, "runs": {}}

    def save(matrix, groups, name):
        a = ad.AnnData(matrix, obs={"group_id": groups.astype(str)}, var={"gene": genes}); a.var_names = genes
        validate_task1_output(a, genes, min_cells=args.n_cells, max_cells=args.n_cells)
        path = args.output_dir / f"{name}.h5ad"; a.write_h5ad(path, compression="gzip"); return str(path)

    # Referência: passo único E9.5 real → E10.5, γ=3 (deve reproduzir o 64,94).
    pool95 = read_partition(args.e95, (args.ref_pool_cells, 1, 1), args.seed + 1000)[0][0][0]
    m, g, info = step(pool95, group_support_of(e95[0][0], lab95, 32), args.n_cells, 3.0); del pool95
    report["runs"]["ref_single_g3"] = {"path": save(m, g, "ref_single_g3"), "e105": diagnostics(m, real_max["E10.5"]),
                                       "predicted_proportion": info["predicted_proportion"]}
    log("referência gerada")
    pool85 = read_partition(args.e85, (args.step1_pool_cells, 1, 1), args.seed + 1000)[0][0][0]
    sup85 = group_support_of(e85[0][0], lab85, 32); mids = {}
    for g1, g2 in GRID:
        if g1 not in mids:
            mid, _, _ = step(pool85, sup85, args.mid_cells, float(g1))
            mid_labels = clusterer.predict(encoder.transform(normalize(mid)))
            mids[g1] = (mid, group_support_of(mid, mid_labels, 32), diagnostics(mid, real_max["E9.5"]))
            log(f"passo 1 γ={g1}")
        mid, sup_mid, mid_diag = mids[g1]
        m, g, _ = step(mid, sup_mid, args.n_cells, float(g2))
        name = f"roll_g{g1:g}_g{g2:g}"
        report["runs"][name] = {"path": save(m, g, name), "e95_pred": mid_diag, "e105": diagnostics(m, real_max["E10.5"])}
        log(f"{name} {report['runs'][name]['e105']}")
    # Mesmos diagnósticos para os arquivos do E075 e para o E10.5 real.
    e105_rows = read_partition(args.e105, (5000, 1, 1), args.seed)[0][0][0]
    report["reference_populations"] = {"E10.5_real_5000": diagnostics(e105_rows, real_max["E10.5"])}
    for name, path in (("E075_insample_e105", "outputs/population_transformer/E075/run/e10_5_insample_small_zero_0_1500.h5ad"),
                       ("E075_e115_pred", "outputs/population_transformer/E075/run/e11_5_pred_5000.h5ad"),
                       ("E075_e125_pred", "outputs/population_transformer/E075/run/e12_5_rollout_small_zero_0_1500.h5ad")):
        if Path(path).exists():
            report["reference_populations"][name] = diagnostics(np.asarray(ad.read_h5ad(path).X), real_max["E10.5"])
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
