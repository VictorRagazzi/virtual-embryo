"""E090b: corte x < t -> 0 na candidata mid15 (E086b), t = 0,2 e 0,3. A mid15 original não é alterada.
Rodar: uv run --no-sync python -m src.scripts.run_e090b_mid15_cut
"""
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np

from src.m0_contract import validate_task1_output

SRC = Path("outputs/population_transformer/E086/arms/mid15/e12_5_dissection_mid15_1500.h5ad")
OUT = Path("outputs/population_transformer/E090/mid15_cut")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a0 = ad.read_h5ad(SRC); genes = [str(g) for g in a0.var_names]
    X0 = np.asarray(a0.X.toarray() if hasattr(a0.X, "toarray") else a0.X, dtype=np.float32)
    rep = {"origem": str(SRC), "genes_por_celula_origem": float(np.median((X0 > 0).sum(1)))}
    for t in (0.2, 0.3):
        X = np.where(X0 < t, 0, X0).astype(np.float32)
        a = ad.AnnData(X=X, obs=a0.obs.copy(), var=a0.var.copy())
        contract = validate_task1_output(a, genes, min_cells=638, max_cells=5118)
        p = OUT / f"e12_5_mid15_cut{str(t).replace('.', '')}_1500.h5ad"; a.write_h5ad(p)
        rep[f"t{t}"] = {"arquivo": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "genes_por_celula": float(np.median((X > 0).sum(1))), "zeros": round(float((X == 0).mean()), 4),
                        "massa_removida_expm1_mediana": float(np.median(np.expm1(X0.astype(np.float64)).sum(1) - np.expm1(X.astype(np.float64)).sum(1))),
                        "contrato": str(contract)[:300]}
        print(t, rep[f"t{t}"], flush=True)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
