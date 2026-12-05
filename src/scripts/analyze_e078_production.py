"""E078 (produção): validação estrutural, SHA-256 e diagnósticos de globinas dos E12.5 com correções A/B,
ao lado dos E12.5 sem correção (E075 3/3, E077 3/2, 2/2, 3/1) e do E10.5 real. Só análise.

    uv run --no-sync python -m src.scripts.analyze_e078_production
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np

from src.m0_contract import validate_task1_output
from src.scripts.e078_fixes import globin_diagnostics, globin_index
from src.scripts.run_e028_official_only import read_partition
from src.scripts.run_e076_gamma_rollout_proxy import stored_max

P = Path("outputs/population_transformer")
F = "e12_5_rollout_small_zero_0_1500.h5ad"


def main() -> None:
    genes = ad.read_h5ad("data/E105.h5ad", backed="r").var_names.to_numpy(str)
    gidx = globin_index(genes); real_max = stored_max("data/E105.h5ad")
    runs = {"g3_g3_none (E075)": P / "E075/run", "g3_g2_none (E077)": P / "E077/g3_g2",
            "g2_g2_none (E077)": P / "E077/g2_g2", "g3_g1_none (E077)": P / "E077/g3_g1"}
    runs |= {d.name: d for d in sorted((P / "E078").glob("g*_g*_*")) if (d / F).exists()}
    out = {"real_E10.5_5000": globin_diagnostics(read_partition(Path("data/E105.h5ad"), (5000, 1, 1), 2077)[0][0][0], gidx, real_max)}
    for name, d in runs.items():
        a = ad.read_h5ad(d / F); X = np.asarray(a.X)
        rec = validate_task1_output(a, genes, min_cells=638, max_cells=5118) | {
            "finite": bool(np.isfinite(X).all()), "nonneg": bool((X >= 0).all()),
            "gene_order_official": bool(np.array_equal(a.var_names.to_numpy(str), genes)),
            "path": str(d / F), "sha256": hashlib.sha256((d / F).read_bytes()).hexdigest()}
        rec |= globin_diagnostics(X, gidx, real_max)
        rp = d / "report.json"
        if rp.exists():
            r = json.loads(rp.read_text())
            if "clip" in r: rec["clip"] = r["clip"]
            if "erythroid" in r:
                rec["erythroid"] = {s: v.get("flagged") for s, v in r["erythroid"].items()}
                flags2 = np.asarray(r["erythroid"]["step2"]["flags"], dtype=bool)
                rec["pct_output_cells_in_step2_flagged_groups"] = 100 * float(
                    np.isin(a.obs["group_id"].astype(int).to_numpy(), np.flatnonzero(flags2)).mean())
        out[name] = rec
        print(name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec.items()
                     if k in ("pct_cells_above_real_max", "top_share_median_pct", "top_share_p90_pct",
                              "pct_top_gene_globin", "pct_cells_erythroid")}, rec["sha256"][:12], flush=True)
    (P / "E078/production_report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
