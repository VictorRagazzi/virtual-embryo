"""E079 (proxy): γ separado em centros (γ_center) e proporções (γ_prop) + teto de proporção por grupo (water-filling)
no proxy com verdade do E076/E078 (checkpoint do 64,94; só inferência).

Cenários: passo único E9.5 real → E10.5 (γ_center=3); rollout E8.5 real → E9.5 previsto → E10.5 com γ_center 3/2 e 2/2.
Grade: γ_prop ∈ {same, 1, 2} × cap ∈ {none, 0,20, 0,15}; no rollout γ_prop e cap valem nos dois passos
("same" = γ_center do passo). same/none deve dar matriz idêntica ao E076.
Também registra a composição real (K-means do pipeline) de E8.5, E9.5 e E10.5.

    uv run --no-sync python -m src.scripts.run_e079_prop_proxy --output-dir outputs/population_transformer/E079/proxy
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import torch

from src.m0_contract import validate_task1_output
from src.scripts.e078_fixes import globin_diagnostics, globin_index, globin_share
from src.scripts.e079_composition import top_groups
from src.scripts.run_e028_official_only import read_partition, seed_all
from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline, stored_max

SETTINGS = {"single_g3": (3.0,), "roll_g3_g2": (3.0, 2.0), "roll_g2_g2": (2.0, 2.0)}
PROPS = {"same": None, "p1": 1.0, "p2": 2.0}
CAPS = {"none": None, "c20": 0.20, "c15": 0.15}
E076_REF = {"single_g3": "ref_single_g3.h5ad", "roll_g3_g2": "roll_g3_g2.h5ad", "roll_g2_g2": "roll_g2_g2.h5ad"}


def blood(matrix, gidx) -> dict:
    s = globin_share(matrix, gidx)
    return {"pct_blood_ge5": 100 * float((s >= 0.05).mean()), "pct_blood_ge20": 100 * float((s >= 0.20).mean())}


def real_composition(labels, groups=32) -> dict:
    p = np.bincount(labels, minlength=groups) / len(labels)
    return {"cells": int(len(labels)), "max": float(p.max()), "top3": top_groups(p),
            "groups_above_0.15": int((p > .15).sum()), "groups_above_0.20": int((p > .20).sum())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e85", type=Path, default=Path("data/E85.h5ad"))
    p.add_argument("--e95", type=Path, default=Path("data/E95.h5ad"))
    p.add_argument("--e105", type=Path, default=Path("data/E105.h5ad"))
    p.add_argument("--checkpoint", type=Path,
                   default=Path("outputs/population_transformer/E069/train/ae_p48_h256_e200_s53/small_checkpoint.pt"))
    p.add_argument("--e076-dir", type=Path, default=Path("outputs/population_transformer/E076/run"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=4); p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True); seed_all(args.seed, args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    (args.output_dir / "config.json").write_text(json.dumps(
        vars(args) | {"settings": SETTINGS, "props": PROPS, "caps": CAPS, "device_used": str(device)}, indent=2, default=str) + "\n")

    genes, e85, e95, lab85, lab95, normalize, encoder, clusterer, model = build_original_pipeline(
        args.e85, args.e95, args.checkpoint, args.seed, device)
    gidx = globin_index(genes); real_max = stored_max(args.e105)
    label = lambda x: clusterer.predict(encoder.transform(normalize(x)))
    pool95 = read_partition(args.e95, (5000, 1, 1), args.seed + 1000)[0][0][0]
    pool85 = read_partition(args.e85, (16667, 1, 1), args.seed + 1000)[0][0][0]
    real105 = read_partition(args.e105, (5000, 1, 1), 2077)[0][0][0]
    lab_pool95, lab_pool85, lab105 = label(pool95), label(pool85), label(real105)
    report = {"globins": [str(genes[i]) for i in gidx], "real_max_E10.5": real_max,
              "real_composition": {"E8.5_train_1024": real_composition(lab85), "E8.5_pool_16667": real_composition(lab_pool85),
                                   "E9.5_train_1024": real_composition(lab95), "E9.5_pool_5000": real_composition(lab_pool95),
                                   "E10.5_random_5000_seed2077": real_composition(lab105)},
              "real_E10.5_5000": globin_diagnostics(real105, gidx, real_max) | blood(real105, gidx), "runs": {}}
    del real105
    log(f"composição real: {json.dumps(report['real_composition'])}")
    log(f"E10.5 real: {report['real_E10.5_5000']}")
    sup95, sup85 = group_support_of(e95[0][0], lab95, 32), group_support_of(e85[0][0], lab85, 32)
    step = lambda src, sup, n, gc, pg, cap: rollout_step(model, encoder, normalize, clusterer, src, sup, n, args.seed,
                                                         gc, args.beta, 32, device, prop_gamma=pg, prop_cap=cap,
                                                         composition_diag=True)

    def finish(name, setting, matrix, groups, infos, ref):
        a = ad.AnnData(matrix, obs={"group_id": groups.astype(str)}, var={"gene": genes}); a.var_names = genes
        validate_task1_output(a, genes, min_cells=len(matrix), max_cells=len(matrix))
        path = args.output_dir / f"{name}.h5ad"; a.write_h5ad(path, compression="gzip")
        rec = {"setting": setting, "path": str(path), "diag": globin_diagnostics(matrix, gidx, real_max) | blood(matrix, gidx),
               "steps": infos,
               "relabel_composition": real_composition(label(matrix))}
        if ref is not None:
            rec["identical_to_e076"] = bool(np.array_equal(np.asarray(ad.read_h5ad(ref).X), matrix))
        report["runs"][name] = rec
        c = infos[-1]["composition"]
        log(f"{name} {rec['diag']} lost={c['mass_in_unsupported_groups']:.4f} realized_max={c['realized_max']:.4f} "
            f"{rec.get('identical_to_e076', '')}")

    for setting, gammas in SETTINGS.items():
        mids = {}
        for pk, pg in PROPS.items():
            for ck, cap in CAPS.items():
                name = f"{setting}_{pk}_{ck}"
                ref = args.e076_dir / E076_REF[setting] if (pk, ck) == ("same", "none") else None
                if len(gammas) == 1:
                    m, g, info = step(pool95, sup95, 1500, gammas[0], pg, cap)
                    finish(name, setting, m, g, [{k: v for k, v in info.items() if k != "input_proportion"}], ref)
                    continue
                key = (gammas[0], pk, ck)
                if key not in mids:
                    m1, _, info1 = step(pool85, sup85, 5000, gammas[0], pg, cap)
                    l1 = label(m1)
                    info1 = {k: v for k, v in info1.items() if k != "input_proportion"} | {
                        "e95_pred_diag": blood(m1, gidx), "e95_pred_relabel_composition": real_composition(l1)}
                    mids[key] = (m1, group_support_of(m1, l1, 32), info1)
                m1, sup1, info1 = mids[key]
                m, g, info2 = step(m1, sup1, 1500, gammas[1], pg, cap)
                finish(name, setting, m, g, [info1, {k: v for k, v in info2.items() if k != "input_proportion"}], ref)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
