"""E082: ensemble de seeds de modelo na bancada do E081 (só inferência).

O ensemble tira a média aritmética das saídas dos Transformers (proporção, centros, dispersões) para o mesmo estado
de entrada, antes de γ e da geração; o resto do passo é o `rollout_step` inalterado. Braços = os do E081
(prod, g2, single). Conjuntos: `all` (11 seeds), `top5` (5 melhores no passo único do E081; seleção no alvo E10.5),
`rest6` (as outras 6). Sanidade: conjunto de 1 seed (53) deve reproduzir o E081 bit a bit.

    uv run --no-sync python -m src.scripts.run_e082_ensemble_proxy --output-dir outputs/population_transformer/E082/run
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import torch

from src.m0_contract import validate_task1_output
from src.scripts.e078_fixes import globin_diagnostics, globin_index
from src.scripts.run_e028_official_only import read_partition, seed_all
from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline, stored_max
from src.scripts.run_e079_prop_proxy import blood, real_composition
from src.scripts.run_e081_seed_proxy import ROOT, SEEDS, checkpoint_of

SETS = {"s53only": [53], "all": SEEDS, "top5": [53, 47, 44, 48, 42], "rest6": [43, 45, 46, 49, 50, 51]}


class Ensemble:
    """Média aritmética das saídas de vários modelos (mesma interface de chamada do modelo único)."""

    def __init__(self, models): self.models = models

    def __call__(self, features, ids):
        outs = [m(features, ids) for m in self.models]
        if len(outs) == 1: return outs[0]
        return {k: torch.stack([o[k] for o in outs]).mean(0) for k in outs[0]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e85", type=Path, default=Path("data/E85.h5ad"))
    p.add_argument("--e95", type=Path, default=Path("data/E95.h5ad"))
    p.add_argument("--e105", type=Path, default=Path("data/E105.h5ad"))
    p.add_argument("--e081-dir", type=Path, default=ROOT / "E081/run")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=4); p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True); seed_all(args.seed, args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    (args.output_dir / "config.json").write_text(json.dumps(
        vars(args) | {"sets": SETS, "device_used": str(device), "average": "arithmetic mean of model outputs"},
        indent=2, default=str) + "\n")

    genes, e85, e95, lab85, lab95, normalize, encoder, clusterer, base = build_original_pipeline(
        args.e85, args.e95, checkpoint_of(SEEDS[0]), args.seed, device)
    models = {}
    for s in SEEDS:
        m = copy.deepcopy(base)
        m.load_state_dict(torch.load(checkpoint_of(s), map_location=device, weights_only=False)["state_dict"]); m.eval()
        models[s] = m
    gidx = globin_index(genes); real_max = stored_max(args.e105)
    label = lambda x: clusterer.predict(encoder.transform(normalize(x)))
    pool95 = read_partition(args.e95, (5000, 1, 1), args.seed + 1000)[0][0][0]
    pool85 = read_partition(args.e85, (16667, 1, 1), args.seed + 1000)[0][0][0]
    sup95, sup85 = group_support_of(e95[0][0], lab95, 32), group_support_of(e85[0][0], lab85, 32)
    report = {"runs": {}}
    log("pipeline pronto")

    for set_name, seeds in SETS.items():
        model = Ensemble([models[s] for s in seeds])
        step = lambda src, sup, n, gc, pg: rollout_step(model, encoder, normalize, clusterer, src, sup, n, args.seed, gc,
                                                        args.beta, 32, device, prop_gamma=pg, composition_diag=True)

        def roll(gc, pg):
            m1, _, _ = step(pool85, sup85, 5000, gc, pg)
            return step(m1, group_support_of(m1, label(m1), 32), 1500, gc, pg)

        for arm, make in (("prod", lambda: roll(1.0, 1.5)), ("g2", lambda: roll(2.0, None)),
                          ("single", lambda: step(pool95, sup95, 1500, 3.0, None))):
            m, g, info = make(); name = f"{set_name}_{arm}"
            a = ad.AnnData(m, obs={"group_id": g.astype(str)}, var={"gene": genes}); a.var_names = genes
            validate_task1_output(a, genes, min_cells=1500, max_cells=1500)
            path = args.output_dir / f"{name}.h5ad"; a.write_h5ad(path, compression="gzip")
            rec = {"set": set_name, "seeds": seeds, "arm": arm, "path": str(path),
                   "last_step_center_shift": info["mean_center_shift_norm"],
                   "diag": globin_diagnostics(m, gidx, real_max) | blood(m, gidx), "relabel_max": real_composition(label(m))["max"]}
            if set_name == "s53only":
                rec["identical_to_e081"] = bool(np.array_equal(np.asarray(ad.read_h5ad(args.e081_dir / f"s53_{arm}.h5ad").X), m))
            report["runs"][name] = rec
            log(f"{name} shift={rec['last_step_center_shift']:.3f} blood5={rec['diag']['pct_blood_ge5']:.1f} {rec.get('identical_to_e081', '')}")
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
