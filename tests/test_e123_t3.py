import numpy as np

from src.scripts.run_e123_t3_common_delta import cos, common_delta, lineage_of, perm_null_cos, r2_fe


def test_lineage_of():
    assert lineage_of("V-CM") == "meso_card"
    assert lineage_of("Dorsal-PAM") == "meso_card"
    assert lineage_of("Lateral-PAM") == "meso_card"
    assert lineage_of("Intra-Endoth-3") == "meso_card"
    assert lineage_of("PAM-2") == "meso_outro"
    assert lineage_of("ExEM-1") == "meso_outro"
    assert lineage_of("SOM") == "meso_outro"
    assert lineage_of("Neural Tube") == "nao_meso"
    assert lineage_of("Unknown") == "excl"
    assert lineage_of("algo novo") == "excl"


def test_common_delta_only_shared_nao_meso():
    d = np.array([[1.0, 0.0], [3.0, 0.0], [100.0, 100.0], [-50.0, 9.0]])
    nK = np.array([10, 30, 5, 5])
    lin = np.array(["nao_meso", "nao_meso", "meso_card", "nao_meso"])
    shared = np.array([True, True, True, False])
    c = common_delta(d, nK, lin, shared)
    np.testing.assert_allclose(c, [(10 * 1 + 30 * 3) / 40, 0.0])
    assert np.isnan(common_delta(d, nK, np.array(["excl"] * 4), shared)).all()


def test_cos_and_r2_fe():
    assert abs(cos([1, 0], [2, 0]) - 1) < 1e-12
    assert abs(cos([1, 0], [0, 3])) < 1e-12
    assert np.isnan(cos([0, 0], [1, 1]))
    c = np.array([1.0, 2.0])
    d = np.tile(c, (3, 1))
    w = np.array([1.0, 2.0, 3.0])
    r2, fe = r2_fe(d, w, c)
    assert abs(fe - 1) < 1e-12
    _, fe0 = r2_fe(d, w, np.zeros(2))
    assert abs(fe0) < 1e-12
    # R2 com referencia = media ponderada: c = dbar da R2 = 0
    d2 = np.array([[1.0, 0.0], [3.0, 0.0]])
    w2 = np.array([1.0, 1.0])
    r2b, _ = r2_fe(d2, w2, np.array([2.0, 0.0]))
    assert abs(r2b) < 1e-12


def test_perm_null_near_zero():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=500), rng.normal(size=500)
    assert abs(perm_null_cos(a, b, 0, 50)) < 0.1
