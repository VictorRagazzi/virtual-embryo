import numpy as np

from src.scripts.run_e120_t3_floor_decomp import (
    ANCHORS_GATA4,
    cluster_stats,
    decompose_delta,
    oracle_weights,
    total_score,
)


def test_decomposition_identity_with_exclusive_cluster():
    rng = np.random.default_rng(0)
    K, G = 5, 8
    lW = rng.integers(0, 4, 600)           # cluster 4 ausente no WT
    lK = rng.integers(0, 5, 500)           # cluster 4 exclusivo do KO
    lK[:50] = 4
    XW = rng.random((600, G)).astype(np.float32)
    XK = rng.random((500, G)).astype(np.float32) + 0.3
    nW, muW = cluster_stats(XW, lW, K)
    nK, muK = cluster_stats(XK, lK, K)
    p = decompose_delta(nW, muW, nK, muK)
    assert not p["shared"][4]
    np.testing.assert_allclose(p["comp"] + p["within"] + p["excl"], p["dt"], atol=1e-6)
    np.testing.assert_allclose(p["dt"], XK.mean(0) - XW.mean(0), atol=1e-5)


def _metrics(idx):
    return {"de_score": ANCHORS_GATA4["de_score"][idx], "de_direction": ANCHORS_GATA4["de_direction"][idx],
            "severity_slope": ANCHORS_GATA4["severity_slope"][idx], "mmd_u": ANCHORS_GATA4["mmd_u"][idx],
            "variogram": ANCHORS_GATA4["variogram"][idx]}


def test_total_score_floor_and_ceiling():
    assert abs(total_score(_metrics(0), ANCHORS_GATA4)[0] - 50.0) < 1e-6
    assert abs(total_score(_metrics(1), ANCHORS_GATA4)[0] - 100.0) < 1e-6
    m = _metrics(0)
    m["mmd_u"] = float("nan")
    assert np.isnan(total_score(m, ANCHORS_GATA4)[0])


def test_oracle_weights_all_ones_when_equal_props():
    labels = np.array([0, 1, 2, 2, 1, 0])
    p = np.array([0.3, 0.3, 0.4])
    n = np.array([10, 10, 10])
    w = oracle_weights(labels, p, p.copy(), np.array([True, True, True]), n)
    np.testing.assert_allclose(w, np.ones(6))
