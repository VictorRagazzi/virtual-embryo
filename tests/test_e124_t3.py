import numpy as np

from src.scripts.run_e124_t3_baselines import (
    assemble, b2_composition, fit_gain, largest_remainder_counts, predict_gain)


def test_largest_remainder():
    p = np.array([0.2, 0.3, 0.1, 0.4, 0.0])
    for n in (7, 100, 7000, 1):
        c = largest_remainder_counts(p, n)
        assert c.sum() == n
        assert np.all(np.abs(c - p * n) < 1)
        assert c[4] == 0


def test_fit_gain_recovers_and_shrinks():
    rng = np.random.default_rng(0)
    K, G = 12, 6
    mu = rng.uniform(0.1, 3, (K, G))
    a0, b0 = rng.normal(size=G), rng.normal(size=G)
    d = a0 + b0 * mu
    w = rng.integers(20, 200, K).astype(float)
    mask = np.ones(K, bool)
    a, b, _ = fit_gain(d, mu, w, mask, lam=1e-8)
    assert np.allclose(a, a0, atol=1e-4) and np.allclose(b, b0, atol=1e-4)
    assert np.allclose(predict_gain(a, b, mu), d, atol=1e-3)
    a2, b2, bbar = fit_gain(d, mu, w, mask, lam=1e12)
    assert np.allclose(b2, bbar, atol=1e-4) and np.allclose(a2, 0, atol=1e-4)
    _, b3, _ = fit_gain(d, mu, w, mask, lam=1e4)
    assert np.abs(b3 - bbar).sum() < np.abs(b0 - bbar).sum()


def test_b2_composition():
    lin = np.array(["meso_card", "meso_outro", "nao_meso", "excl", "meso_card", "nao_meso"])
    shared = np.array([1, 1, 1, 1, 0, 0], bool)
    ko_only = np.array([0, 0, 0, 0, 1, 1], bool)
    p1 = np.array([0.10, 0.05, 0.30, 0.15, 0.25, 0.15])
    pW = np.array([0.30, 0.10, 0.20, 0.30, 0.0, 0.10])
    p = b2_composition(p1, pW, shared, ko_only, lin)
    assert np.isclose(p.sum(), 1.0)
    m = np.array([0, 1])
    assert np.isclose(p[m].sum(), p1[m].sum())
    assert np.isclose(p[0] / p[1], pW[0] / pW[1])
    assert np.isclose(p[2], p1[2]) and np.isclose(p[4], p1[4])


def test_assemble_output():
    rng = np.random.default_rng(1)
    K = 3
    XW = rng.normal(size=(60, 500)).astype(np.float32)
    X1 = rng.normal(size=(60, 500)).astype(np.float32)
    lW = np.repeat(np.arange(K), 20)
    l1 = np.repeat(np.arange(K), 20)
    p = np.array([0.5, 0.3, 0.2])
    shift = [np.full(500, -1.0), None, np.full(500, 0.5)]
    X = assemble(XW, lW, X1, l1, p, np.array([True, True, False]), shift, 50, 42)
    assert X.shape == (50, 500) and X.dtype == np.float32 and (X >= 0).all()
