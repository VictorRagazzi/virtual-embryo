import numpy as np

from src.scripts.run_e097_ribo_diag import gene_sets, pct_by_set, shift_share


def test_pct_by_set_sintetico():
    u = np.array([[3.0, 1.0, 0.0, 6.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    X = np.log1p(u)
    p = pct_by_set(X, np.array([0, 1]))
    assert np.isclose(p[0], 40.0) and np.isnan(p[1]) and np.isclose(p[2], 50.0)


def test_gene_sets():
    s = gene_sets(["Rpl3", "Rps6ka1", "Rpl10-ps3", "mt-Co1", "Malat1", "Actb", "Rplp0"])
    assert list(s["ribo"]) == [0, 1, 2, 6] and list(s["ribo_estrito"]) == [0, 6]
    assert list(s["mt"]) == [3] and list(s["nuclear"]) == [4]


def test_shift_share_soma():
    w0 = dict(cardiac=.5, blood=.5, surrounding=0, ambiguous=0); w1 = dict(cardiac=.8, blood=.2, surrounding=0, ambiguous=0)
    r0 = dict(cardiac=10, blood=2, surrounding=0, ambiguous=0); r1 = dict(cardiac=9, blood=3, surrounding=0, ambiguous=0)
    c, w = shift_share(w0, r0, w1, r1)
    m0 = sum(w0[k] * r0[k] for k in w0); m1 = sum(w1[k] * r1[k] for k in w1)
    assert np.isclose(c + w, m1 - m0)
