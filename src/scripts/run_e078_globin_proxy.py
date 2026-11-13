"""E078 (proxy): correções da inflação de globinas — A (clip por gene ao máximo do último estágio real) e
B (γ=1 em grupos eritroides) — no rollout E8.5 real → E9.5 previsto → E10.5 previsto do E076 (checkpoint do
64,94, só inferência). Grade γ {3/2, 2/2, 3/1} × {none, A, B, A+B, B_ids, A+B_ids} e passo único γ3 × {none, A, B, A+B}.
B = regra aplicada às células de origem de cada passo; B_ids = flags do passo 1 reaproveitadas no passo 2.
"none" deve reproduzir o E076 (matriz idêntica).

    uv run --no-sync python -m src.scripts.run_e078_globin_proxy --output-dir outputs/population_transformer/E078/proxy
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
from src.scripts.e078_fixes import (clip_to_gene_max, erythroid_gamma_fn, gene_max_from_h5ad, globin_diagnostics,
                                    globin_index)
from src.scripts.run_e028_official_only import read_partition, seed_all
from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline, stored_max

COMBOS = [(3, 2), (2, 2), (3, 1)]
FIXES = ["none", "A", "B", "A+B", "B_ids", "A+B_ids"]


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
    p.add_argument("--threshold", type=float, default=0.05); p.add_argument("--erythroid-step-gamma", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=4); p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True); seed_all(args.seed, args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    (args.output_dir / "config.json").write_text(json.dumps(vars(args) | {"combos": COMBOS, "fixes": FIXES}, indent=2, default=str) + "\n")

    genes, e85, e95, lab85, lab95, normalize, encoder, clusterer, model = build_original_pipeline(
        args.e85, args.e95, args.checkpoint, args.seed, device)
    gidx = globin_index(genes); max95 = gene_max_from_h5ad(args.e95); real_max = stored_max(args.e105)
    real105 = read_partition(args.e105, (5000, 1, 1), 2077)[0][0][0]
    report = {"globins": [str(genes[i]) for i in gidx], "real_max_E10.5": real_max,
              "real_E10.5_5000": globin_diagnostics(real105, gidx, real_max, args.threshold), "runs": {}}
    del real105
    step = lambda src, sup, n, gamma, fn=None: rollout_step(model, encoder, normalize, clusterer, src, sup, n, args.seed,
                                                            gamma, args.beta, 32, device, group_gamma_fn=fn)
    ery_fn = lambda g, sink, fixed=None: erythroid_gamma_fn(g, gidx, 32, args.threshold, args.erythroid_step_gamma,
                                                            fixed_flags=fixed, sink=sink)

    def finish(name, matrix, groups, clip, flags, ref_file, extra):
        rec = dict(extra)
        if clip: matrix, rec["clip"] = clip_to_gene_max(matrix, max95)
        a = ad.AnnData(matrix, obs={"group_id": groups.astype(str)}, var={"gene": genes}); a.var_names = genes
        validate_task1_output(a, genes, min_cells=len(matrix), max_cells=len(matrix))
        path = args.output_dir / f"{name}.h5ad"; a.write_h5ad(path, compression="gzip")
        rec |= {"path": str(path), "diag": globin_diagnostics(matrix, gidx, real_max, args.threshold)}
        if flags is not None:
            rec["pct_output_cells_in_flagged_groups"] = 100 * float(np.isin(groups, np.flatnonzero(flags)).mean())
        if ref_file is not None:
            rec["identical_to_e076"] = bool(np.array_equal(np.asarray(ad.read_h5ad(ref_file).X), matrix))
        report["runs"][name] = rec; log(f"{name} {rec['diag']} {rec.get('identical_to_e076', '')}")

    # Passo único E9.5 real (pool 5.000) → E10.5, γ3.
    pool95 = read_partition(args.e95, (5000, 1, 1), args.seed + 1000)[0][0][0]; sup95 = group_support_of(e95[0][0], lab95, 32)
    for fix in ("none", "A", "B", "A+B"):
        sink = {}; fn = ery_fn(3.0, sink) if "B" in fix else None
        m, g, _ = step(pool95, sup95, 1500, 3.0, fn)
        finish(f"single_g3_{fix}", m, g, "A" in fix, np.asarray(sink["flags"]) if sink else None,
               args.e076_dir / "ref_single_g3.h5ad" if fix == "none" else None, {"erythroid": sink or None})
    del pool95
    pool85 = read_partition(args.e85, (16667, 1, 1), args.seed + 1000)[0][0][0]; sup85 = group_support_of(e85[0][0], lab85, 32)
    mids = {}
    for g1, g2 in COMBOS:
        for fix in FIXES:
            b = "B" in fix
            key = (g1, b)
            if key not in mids:
                sink1 = {}; m1, _, _ = step(pool85, sup85, 5000, float(g1), ery_fn(float(g1), sink1) if b else None)
                l1 = clusterer.predict(encoder.transform(normalize(m1)))
                mids[key] = (m1, group_support_of(m1, l1, 32), sink1); log(f"passo 1 γ={g1} B={b}")
            m1, sup1, sink1 = mids[key]
            sink2 = {}
            fn2 = (ery_fn(float(g2), sink2, fixed=sink1["flags"] if fix.endswith("_ids") else None) if b else None)
            m, g, _ = step(m1, sup1, 1500, float(g2), fn2)
            name = f"roll_g{g1}_g{g2}_{fix.replace('+', '')}"
            finish(name, m, g, fix.startswith("A"), np.asarray(sink2["flags"]) if b else None,
                   args.e076_dir / f"roll_g{g1}_g{g2}.h5ad" if fix == "none" else None,
                   {"erythroid_step1": sink1 or None, "erythroid_step2": sink2 or None})
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
