"""E084: proxy do gate de linhagem (E8.5 real → E9.5 previsto → E10.5 previsto, mais o passo único E9.5 real → E10.5).

Mesmo pipeline do E081; só inferência. Braços de γ (γ_center, γ_prop; None = γ_center):
  prod 1/1,5 · g15 1,5 · g2 2 · g3g2 (γ 3 no passo 1, 2 no passo 2) · single (E9.5 real, γ 3)
Gates: none (deve ser bit a bit igual ao E081 em prod/g2/single), blood, all. Limiares do gate no pool real de partida.

    uv run --no-sync python -m src.scripts.run_e084_gate_proxy --output-dir outputs/population_transformer/E084/run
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
from src.scripts.analyze_e079_production import LINEAGES, lineage_shares
from src.scripts.e078_fixes import globin_diagnostics, globin_index
from src.scripts.e084_lineage_gate import GATE_SETS, make_gate
from src.scripts.run_e028_official_only import read_partition, seed_all
from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline, stored_max
from src.scripts.run_e079_prop_proxy import blood, real_composition
from src.scripts.run_e081_seed_proxy import ROOT, SEEDS, checkpoint_of

# braço -> (γ passo 1, γ passo 2, γ_prop); passo 2 None = passo único
ARMS = {"prod": (1.0, 1.0, 1.5), "g15": (1.5, 1.5, None), "g2": (2.0, 2.0, None), "g3g2": (3.0, 2.0, None),
        "single": (3.0, None, None)}
GATES = ("none", "blood", "all")


def extra_stats(m) -> dict:
    return {"zero_fraction": float((m == 0).mean()), "mean_detected_genes": float((m > 0).sum(1).mean())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e85", type=Path, default=Path("data/E85.h5ad"))
    p.add_argument("--e95", type=Path, default=Path("data/E95.h5ad"))
    p.add_argument("--e105", type=Path, default=Path("data/E105.h5ad"))
    p.add_argument("--e081-dir", type=Path, default=ROOT / "E081/run")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-seeds", type=int, nargs="+", default=[53])
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    p.add_argument("--gates", nargs="+", choices=list(GATES), default=list(GATES))
    p.add_argument("--gate-factor", type=float, default=0.0, help="E085: fator fora da linhagem (0 = zera)")
    p.add_argument("--seed", type=int, default=42); p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=4); p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True); seed_all(args.seed, args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    checkpoints = {s: checkpoint_of(s) for s in args.model_seeds}
    (args.output_dir / "config.json").write_text(json.dumps(
        vars(args) | {"checkpoints": checkpoints, "device_used": str(device), "arms": ARMS, "gates": GATES},
        indent=2, default=str) + "\n")

    first = args.model_seeds[0]
    genes, e85, e95, lab85, lab95, normalize, encoder, clusterer, model = build_original_pipeline(
        args.e85, args.e95, checkpoints[first], args.seed, device)
    gidx = globin_index(genes); real_max = stored_max(args.e105)
    label = lambda x: clusterer.predict(encoder.transform(normalize(x)))
    pool95 = read_partition(args.e95, (5000, 1, 1), args.seed + 1000)[0][0][0]
    pool85 = read_partition(args.e85, (16667, 1, 1), args.seed + 1000)[0][0][0]
    sup95, sup85 = group_support_of(e95[0][0], lab95, 32), group_support_of(e85[0][0], lab85, 32)

    pos = {g: i for i, g in enumerate(genes)}
    lidx = {k: np.array([pos[g] for g in v if g in pos]) for k, v in LINEAGES.items()}
    real = read_partition(args.e105, (5000, 1, 1), 2077)[0][0][0]
    lthr = {k: float(np.quantile(v, 0.9)) for k, v in lineage_shares(real, lidx).items()}
    lpct = lambda m: {k: 100 * float((s > lthr[k]).mean()) for k, s in lineage_shares(m, lidx).items()}
    report = {"real_max_E10.5": real_max, "lineage_threshold_p90_E10.5_real": lthr,
              "real_E10.5_5000": globin_diagnostics(real, gidx, real_max) | blood(real, gidx) | extra_stats(real)
              | {"lineage_pct": lpct(real)}, "runs": {}}
    del real
    log("pipeline pronto")

    def step(src, sup, n, gc, pg, gate):
        return rollout_step(model, encoder, normalize, clusterer, src, sup, n, args.seed, gc, args.beta, 32, device,
                            prop_gamma=pg, composition_diag=True, change_gate=gate)

    def run(arm, gate):
        g1, g2, pg = ARMS[arm]
        if g2 is None:
            return step(pool95, sup95, 1500, g1, pg, gate)
        m1, _, _ = step(pool85, sup85, 5000, g1, pg, gate)
        return step(m1, group_support_of(m1, label(m1), 32), 1500, g2, pg, gate)

    for s in args.model_seeds:
        model.load_state_dict(torch.load(checkpoints[s], map_location=device, weights_only=False)["state_dict"]); model.eval()
        for arm in args.arms:
            for gname in args.gates:
                ref = pool95 if arm == "single" else pool85
                gate = None if gname == "none" else make_gate(genes, ref, GATE_SETS[gname], args.gate_factor)
                m, g, _ = run(arm, gate); name = f"s{s}_{arm}_{gname}"
                fac = args.gate_factor if gate is not None else 0.0
                if fac != 0.0: name += f"_f{fac:g}"
                a = ad.AnnData(m, obs={"group_id": g.astype(str)}, var={"gene": genes}); a.var_names = genes
                validate_task1_output(a, genes, min_cells=1500, max_cells=1500)
                path = args.output_dir / f"{name}.h5ad"; a.write_h5ad(path, compression="gzip")
                rec = {"seed": s, "arm": arm, "gate": gname, "path": str(path),
                       "diag": globin_diagnostics(m, gidx, real_max) | blood(m, gidx),
                       "relabel_max": real_composition(label(m))["max"], **extra_stats(m), "lineage_pct": lpct(m)}
                if fac != 0.0: rec["gate_factor"] = fac
                if gate is not None: rec["gate_info"] = gate.info
                ref81 = args.e081_dir / f"s{s}_{arm}.h5ad"
                if gname == "none" and ref81.exists():
                    rec["identical_to_e081"] = bool(np.array_equal(np.asarray(ad.read_h5ad(ref81).X), m))
                report["runs"][name] = rec
                log(f"{name} blood5={rec['diag']['pct_blood_ge5']:.1f} max={rec['relabel_max']:.3f} "
                    f"zero={rec['zero_fraction']:.3f} {rec.get('identical_to_e081', '')}")
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
