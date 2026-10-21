"""Validate and tabulate the completed controlled E032 PCA/K grid."""

import csv
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np

from src.m0_contract import validate_task1_output
from src.scripts.run_e035_e032_grid import digest


def main():
    root = Path("outputs/population_transformer/E035")
    results = json.loads((root / "summary.json").read_text())
    assert {(r["latent_dim"], r["groups"]) for r in results} == {(d, k) for d in [16, 32, 64] for k in [16, 32, 64]}
    baseline = root / "pca32_k32_seed42"
    train_config = json.loads((baseline / "train/config.json").read_text())
    generation_config = json.loads((baseline / "final/config.json").read_text())
    genes = ad.read_h5ad(baseline / "train/target.h5ad", backed="r")
    gene_names = genes.var_names.to_numpy(); genes.file.close()
    fingerprints = {}
    for name in ["reference", "target"]:
        original = ad.read_h5ad(baseline / f"train/{name}.h5ad")
        fingerprints[name] = hashlib.sha256(original.X.tobytes()).hexdigest()
        del original
    rows, checks = [], []
    for r in sorted(results, key=lambda r: (r["latent_dim"], r["groups"])):
        d, k = r["latent_dim"], r["groups"]
        point = root / f"pca{d}_k{k}_seed42"
        for section, fixed, exclusions in [("train", train_config, {"output_dir", "latent_dim", "groups"}),
            ("final", generation_config, {"output_dir", "small_checkpoint", "latent_dim", "groups"})]:
            config = json.loads((point / section / "config.json").read_text())
            assert {a: b for a, b in fixed.items() if a not in exclusions} == {a: b for a, b in config.items() if a not in exclusions}
        candidate = point / "final/e10_5_small_zero_0.2_1500.h5ad"
        for name in ["reference", "target"]:
            original = ad.read_h5ad(point / f"train/{name}.h5ad")
            assert np.array_equal(original.var_names, gene_names)
            assert hashlib.sha256(original.X.tobytes()).hexdigest() == fingerprints[name]
            del original
        for name in ["small", "group_delta"]:
            local = ad.read_h5ad(point / f"local/{name}_zero_0.2.h5ad")
            validate_task1_output(local, gene_names, min_cells=512, max_cells=512)
            assert np.isfinite(local.X).all() and (local.X >= 0).all() and local.X.dtype == np.float32
            assert len(np.unique(local.X, axis=0)) == 512
            assert np.max(np.abs(np.expm1(local.X).sum(1) - 10000)) <= .01
            del local
        data = ad.read_h5ad(candidate)
        contract = validate_task1_output(data, gene_names, min_cells=1500, max_cells=1500)
        assert data.X.dtype == np.float32 and np.isfinite(data.X).all() and (data.X >= 0).all()
        unique = len(np.unique(data.X, axis=0))
        error = float(np.max(np.abs(np.expm1(data.X).sum(1) - 10000)))
        assert unique == 1500 and error <= .01
        metrics = r["scores"]["small"]["metrics"]
        rows.append({"pca": d, "k": k, **{m: metrics[m] for m in ["de_score", "de_direction", "mmd_u", "variogram"]},
                     "final_zero_fraction": float((data.X == 0).mean()), "final_max": float(data.X.max()),
                     "checkpoint_epoch": r["checkpoint"]["epoch"]})
        checks.append({"pca": d, "k": k, "contract": contract, "unique_cells": unique,
                       "cp10k_max_abs_error": error, "candidate": str(candidate), "sha256": digest(candidate),
                       "fixed_config_equal": True})
        del data
    with (root / "comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    baseline_metrics = next(r for r in rows if r["pca"] == r["k"] == 32)
    dominates = [r for r in rows if (r["pca"], r["k"]) != (32, 32) and
                 r["de_score"] >= baseline_metrics["de_score"] and r["de_direction"] >= baseline_metrics["de_direction"] and
                 r["mmd_u"] <= baseline_metrics["mmd_u"] and r["variogram"] <= baseline_metrics["variogram"] and
                 any(r[m] != baseline_metrics[m] for m in ["de_score", "de_direction", "mmd_u", "variogram"])]
    validation = {"points": len(checks), "checks": checks, "dominates_baseline": dominates,
                  "identical_local_reference_and_target": True, "local_populations_validated": 18,
                  "historical_bitwise_reproduction": False,
                  "current_repeatability": json.loads((root / "repeatability.json").read_text())}
    protocol = json.loads((root / "protocol.json").read_text())
    assert all(digest(p) == sha for p, sha in protocol["data_sha256"].items())
    validation["original_data_hashes_unchanged"] = True
    (root / "validation.json").write_text(json.dumps(validation, indent=2))
    lines = ["# E035 — repetição controlada E034 sobre E032", "",
             "Somente PCA/K variam. Small, beta0,20, seed42, treino E029, geração E032, 1.500 células por candidata.", "",
             "Métricas locais E8.5→E9.5: DE/direção maiores são melhores; MMD/variograma menores são melhores. Não são scores E10.5.", "",
             "| PCA | K | DE ↑ | Direção ↑ | MMD ↓ | Variograma ↓ |", "|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['pca']} | {r['k']} | {r['de_score']:.4f} | {r['de_direction']:.4f} | {r['mmd_u']:.5f} | {r['variogram']:.6f} |" for r in rows]
    lines += ["", "Nove candidatas validadas: 1.500×32.285, float32, finitas/não negativas, ordem oficial, únicas e CP10k.", "",
              "Ressalva: pesos do controle reproduzidos exatamente; matriz histórica E032 não reproduzida bit a bit. A repetição independente da geração atual foi exata. Consulte reproduction.json e repeatability.json. Não atribuir o score histórico 50,55 à nova candidata.", "",
              f"Pontos que melhoram/empatam todas as quatro métricas frente ao controle: {[(r['pca'], r['k']) for r in dominates]}.", "",
              "Comandos: uv run --no-sync python -m src.scripts.run_e035_e032_grid; continuação auditada com --resume; uv run --no-sync python -m src.scripts.report_e035_grid."]
    (root / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"rows": rows, "validated_points": len(checks), "dominates_baseline": dominates}, indent=2))


if __name__ == "__main__":
    main()
