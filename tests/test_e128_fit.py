import numpy as np

from src.approaches.pseudo_truth import fit


def test_sphere():
    f = lambda x: (float(np.sum((x - 1.5) ** 2)), None)
    x, fx, hist = fit.minimize(f, np.zeros(16), budget=3000, sigma0=1.0, seed=0)
    assert fx < 1e-3 and hist[-1][0] >= 3000 - 20


def test_counts_cap_and_total():
    sizes = np.array([5, 100, 100, 3])
    c = fit.counts_from_w(np.array([0.7, 0.1, 0.1, 0.1]), sizes, 50)
    assert c.sum() == 50 and (c <= sizes).all() and c[0] == 5 and c[3] <= 3


def test_mapper_deterministic_and_stable():
    cl = np.repeat(np.arange(4), 100)
    m = fit.TruthMapper(cl, n_total=60)
    z = np.zeros(4)
    i1, c1 = m.indices(z)
    i2, _ = m.indices(z)
    assert (i1 == i2).all() and len(set(i1)) == 60 and c1.sum() == 60
    i3, _ = m.indices(z + np.array([0.05, 0, 0, 0]))
    assert len(set(i1) & set(i3)) >= 55
