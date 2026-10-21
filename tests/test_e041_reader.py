import gzip
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "scripts"))
from audit_e041_gse150817 import read_counts_tsv_chunked  # noqa: E402


def test_chunked_reader(tmp_path):
    dense = np.array([[0, 2, 0, 1], [3, 0, 0, 0], [0, 0, 0, 0], [1, 1, 5, 0], [0, 0, 7, 0]])
    genes = ["a", "B", "c", "d", "e"]
    cells = ["c1", "c2", "c3", "c4"]
    path = tmp_path / "toy.tsv.gz"
    with gzip.open(path, "wt") as f:
        f.write("\t" + "\t".join(cells) + "\n")
        for g, row in zip(genes, dense):
            f.write(g + "\t" + "\t".join(map(str, row)) + "\n")
    for chunk in (1, 2, 100):
        x, g, c = read_counts_tsv_chunked(path, chunk_genes=chunk)
        assert g == genes and c == cells
        assert x.shape == (4, 5) and x.format == "csr"
        assert np.array_equal(x.toarray(), dense.T)
