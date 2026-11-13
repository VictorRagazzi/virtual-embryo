"""E081: proxy de rollout em 2 passos no regime de produção, em todas as seeds de modelo (só inferência).

Mesmo pipeline do E076/E079 (encoder/K-means com --seed 42, iguais para todas as seeds de modelo); só o
checkpoint do Transformer muda. Braços por seed:
  prod    E8.5 real → E9.5 previsto → E10.5, γ_center 1/1, γ_prop 1,5/1,5 (regime do E12.5 submetido, E080)
  g2      idem com γ 2/2 (γ_prop = γ_center), melhor combinação do E076
  single  passo único E9.5 real → E10.5, γ=3 (regime do 64,94)
Sanidade: na seed 53, `single` e `g2` devem ser bit a bit iguais a E076/run/ref_single_g3 e roll_g2_g2.

    uv run --no-sync python -m src.scripts.run_e081_seed_proxy --output-dir outputs/population_transformer/E081/run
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
from src.scripts.e078_fixes import globin_diagnostics, globin_index
from src.scripts.run_e028_official_only import read_partition, seed_all
from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline, stored_max
from src.scripts.run_e079_prop_proxy import blood, real_composition

ROOT = Path("outputs/population_transformer")
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 53]
E076_REF = {"single": "ref_single_g3.h5ad", "g2": "roll_g2_g2.h5ad"}


def checkpoint_of(seed: int) -> Path:
    name = f"ae_p48_h256_e200_s{seed}/small_checkpoint.pt"
    for base in ("E069", "E073"):
        if (ROOT / base / "train" / name).exists():
            return ROOT / base / "train" / name
    raise FileNotFoundError(name)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e85", type=Path, default=Path("data/E85.h5ad"))
    p.add_argument("--e95", type=Path, default=Path("data/E95.h5ad"))
    p.add_argument("--e105", type=Path, default=Path("data/E105.h5ad"))
    p.add_argument("--e076-dir", type=Path, default=ROOT / "E076/run")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=4); p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True); seed_all(args.seed, args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    checkpoints = {s: checkpoint_of(s) for s in args.model_seeds}
    (args.output_dir / "config.json").write_text(json.dumps(
        vars(args) | {"checkpoints": checkpoints, "device_used": str(device),
                      "arms": {"prod": "roll gamma_center 1/1 gamma_prop 1.5/1.5", "g2": "roll gamma 2/2", "single": "E9.5 real, gamma 3"}},
        indent=2, default=str) + "\n")

    first = args.model_seeds[0]
    genes, e85, e95, lab85, lab95, normalize, encoder, clusterer, model = build_original_pipeline(
        args.e85, args.e95, checkpoints[first], args.seed, device)
    gidx = globin_index(genes); real_max = stored_max(args.e105)
    label = lambda x: clusterer.predict(encoder.transform(normalize(x)))
    pool95 = read_partition(args.e95, (5000, 1, 1), args.seed + 1000)[0][0][0]
    pool85 = read_partition(args.e85, (16667, 1, 1), args.seed + 1000)[0][0][0]
    sup95, sup85 = group_support_of(e95[0][0], lab95, 32), group_support_of(e85[0][0], lab85, 32)
    report = {"real_max_E10.5": real_max, "runs": {}}
    log("pipeline pronto")

    def step(src, sup, n, gc, pg):
        return rollout_step(model, encoder, normalize, clusterer, src, sup, n, args.seed, gc, args.beta, 32, device,
                            prop_gamma=pg, composition_diag=True)

    def roll(gc, pg):
        m1, _, _ = step(pool85, sup85, 5000, gc, pg)
        return step(m1, group_support_of(m1, label(m1), 32), 1500, gc, pg)

    for s in args.model_seeds:
        model.load_state_dict(torch.load(checkpoints[s], map_location=device, weights_only=False)["state_dict"]); model.eval()
        for arm, make in (("prod", lambda: roll(1.0, 1.5)), ("g2", lambda: roll(2.0, None)),
                          ("single", lambda: step(pool95, sup95, 1500, 3.0, None))):
            m, g, _ = make(); name = f"s{s}_{arm}"
            a = ad.AnnData(m, obs={"group_id": g.astype(str)}, var={"gene": genes}); a.var_names = genes
            validate_task1_output(a, genes, min_cells=1500, max_cells=1500)
            path = args.output_dir / f"{name}.h5ad"; a.write_h5ad(path, compression="gzip")
            rec = {"seed": s, "arm": arm, "path": str(path), "diag": globin_diagnostics(m, gidx, real_max) | blood(m, gidx),
                   "relabel_max": real_composition(label(m))["max"]}
            if s == 53 and arm in E076_REF and (args.e076_dir / E076_REF[arm]).exists():
                rec["identical_to_e076"] = bool(np.array_equal(np.asarray(ad.read_h5ad(args.e076_dir / E076_REF[arm]).X), m))
            report["runs"][name] = rec
            log(f"{name} blood5={rec['diag']['pct_blood_ge5']:.1f} max={rec['relabel_max']:.3f} {rec.get('identical_to_e076', '')}")
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
