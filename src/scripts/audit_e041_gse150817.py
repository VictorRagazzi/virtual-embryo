"""E041: auditoria do dataset externo D012 (GSE150817). Etapa 1: cache esparso derivado.

Uso: uv run python src/scripts/audit_e041_gse150817.py cache
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data" / "external" / "GSE150817"
UMI = EXT / "GSE150817_perinatheart.raw_umi_counts.final_cells.tsv.gz"
META = EXT / "GSE150817_perinatheart.metadata.final_cells.tsv.gz"
DERIVED = EXT / "derived"
SEED = 0


def read_counts_tsv_chunked(path, chunk_genes: int = 250, dtype=np.float32):
    """Lê TSV genes x células (1ª linha: cabeçalho com 1ª coluna vazia) em blocos de genes.

    Retorna (csr células x genes, genes, células). Nunca densifica mais que chunk_genes x células.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        cells = handle.readline().rstrip("\n").split("\t")
    if cells and cells[0] == "":
        cells = cells[1:]
    n_cells = len(cells)
    blocks, genes = [], []
    reader = pd.read_csv(path, sep="\t", header=0, index_col=0, chunksize=chunk_genes, engine="c")
    for chunk in reader:
        if chunk.shape[1] != n_cells:
            raise ValueError(f"colunas {chunk.shape[1]} != células {n_cells}")
        genes.extend(chunk.index.astype(str).tolist())
        blocks.append(sp.csr_matrix(chunk.to_numpy(dtype=dtype, copy=False)))
    genes_x_cells = sp.vstack(blocks, format="csr")
    return genes_x_cells.T.tocsr(), genes, cells


def sha_from_sums(name: str) -> str:
    for line in (EXT / "SHA256SUMS").read_text().splitlines():
        digest, fname = line.split()
        if fname == name:
            return digest
    raise KeyError(name)


def build_cache() -> Path:
    import anndata as ad

    meta = pd.read_csv(META, sep="\t", index_col=0)
    x, genes, cells = read_counts_tsv_chunked(UMI)
    if list(meta.index) != cells:
        if set(meta.index) != set(cells):
            raise ValueError("metadado e contagens não coincidem")
        meta = meta.loc[cells]
    for col in meta.columns:
        if meta[col].dtype == object:
            meta[col] = meta[col].astype("category")
    adata = ad.AnnData(X=x, obs=meta, var=pd.DataFrame(index=pd.Index(genes, name="gene_id")))
    DERIVED.mkdir(exist_ok=True)
    out = DERIVED / "gse150817_raw.h5ad"
    adata.write_h5ad(out)
    prov = {
        "experiment": "E041",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code": "src/scripts/audit_e041_gse150817.py::build_cache",
        "sources": {UMI.name: sha_from_sums(UMI.name), META.name: sha_from_sums(META.name)},
        "shape_cells_genes": list(x.shape), "dtype": str(x.dtype), "nnz": int(x.nnz),
        "max_value": float(x.data.max()), "min_value": float(x.data.min()),
        "all_integer": bool(np.all(x.data == np.round(x.data))),
        "X_content": "raw UMI counts (float32), cells x genes, CSR",
    }
    (DERIVED / "gse150817_raw.provenance.json").write_text(json.dumps(prov, indent=2))
    return out


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["cache", "analyze"])
    args = p.parse_args()
    np.random.seed(SEED)
    if args.stage == "cache":
        print(build_cache())
    else:
        from audit_e041_analysis import run_analysis

        run_analysis()
