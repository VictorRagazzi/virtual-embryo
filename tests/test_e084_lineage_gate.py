import numpy as np

from src.approaches.population_transformer.nonlinear_pca import decode_zero_weighted_change
from src.scripts.e084_lineage_gate import make_gate, shares

GENES = np.array(["Hbb-y", "Hba-x", "Prrx1", "Krt8", "A", "B"])


def _log(counts):
    return np.log1p(counts).astype(np.float32)


def test_shares_matches_direct():
    rng = np.random.default_rng(0)
    m = _log(rng.integers(0, 20, (5, 6)).astype(float)) + 0.01
    idx = {"x": np.array([0, 1]), "y": np.array([3])}
    c = np.expm1(m.astype(np.float64)); out = shares(m, idx)
    np.testing.assert_allclose(out["x"], c[:, [0, 1]].sum(1) / c.sum(1))
    np.testing.assert_allclose(out["y"], c[:, 3] / c.sum(1))


def test_gate_zeroes_only_outside_lineage_markers():
    counts = np.ones((4, 6)); counts[:2, :2] = 500; counts[2:, :2] = 0  # células 0,1 = sangue
    anchor = _log(counts); ref = anchor.copy()
    gate = make_gate(GENES, ref, ("blood",))
    change = np.ones((4, 6), dtype=np.float32); out = gate(anchor, change.copy())
    expected = np.ones((4, 6), dtype=np.float32); expected[2:, :2] = 0
    np.testing.assert_array_equal(out, expected)
    assert gate.info["calls_pct_cells_in_lineage"] == [{"blood": 50.0}]
    assert gate.info["genes"]["blood"] == ["Hbb-y", "Hba-x"]


class _Fake:
    def inverse_transform(self, z):
        return np.asarray(z, dtype=np.float32) @ np.arange(12, dtype=np.float32).reshape(2, 6) / 7


def test_decode_default_unchanged():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(8, 2)).astype(np.float32); pred = rng.normal(size=(5, 2)).astype(np.float32)
    expr = np.abs(rng.normal(size=(8, 6))).astype(np.float32) * (rng.random((8, 6)) > .3)
    groups = np.arange(8) % 2; support = rng.random((2, 6)) > .5
    base = decode_zero_weighted_change(_Fake(), pred, src, expr, groups, support, 0.3)
    none = decode_zero_weighted_change(_Fake(), pred, src, expr, groups, support, 0.3, change_gate=None)
    ident = decode_zero_weighted_change(_Fake(), pred, src, expr, groups, support, 0.3, change_gate=lambda a, c: c)
    np.testing.assert_array_equal(base, none); np.testing.assert_array_equal(base, ident)


def test_gate_factor_scales_outside_lineage_markers():
    counts = np.ones((4, 6)); counts[:2, :2] = 500; counts[2:, :2] = 0
    anchor = _log(counts)
    gate = make_gate(GENES, anchor.copy(), ("blood",), factor=0.25)
    out = gate(anchor, np.ones((4, 6), dtype=np.float32))
    expected = np.ones((4, 6), dtype=np.float32); expected[2:, :2] = 0.25
    np.testing.assert_array_equal(out, expected)
    assert gate.info["factor"] == 0.25
    default = make_gate(GENES, anchor.copy(), ("blood",))(anchor, np.ones((4, 6), dtype=np.float32))
    exp0 = np.ones((4, 6), dtype=np.float32); exp0[2:, :2] = 0
    np.testing.assert_array_equal(default, exp0)


def test_blood_inside_factor_scales_only_globins_of_blood_cells():
    counts = np.ones((4, 6)); counts[:2, :2] = 500; counts[2:, :2] = 0  # células 0,1 = sangue
    anchor = _log(counts)
    gate = make_gate(GENES, anchor.copy(), ("blood",), factor=0.2, blood_inside_factor=0.5)
    out = gate(anchor, np.ones((4, 6), dtype=np.float32))
    expected = np.ones((4, 6), dtype=np.float32); expected[:2, :2] = 0.5; expected[2:, :2] = 0.2
    np.testing.assert_allclose(out, expected)
    assert gate.info["blood_inside_factor"] == 0.5


def test_blood_inside_all_scales_whole_row_of_blood_cells():
    counts = np.ones((4, 6)); counts[:2, :2] = 500; counts[2:, :2] = 0
    anchor = _log(counts)
    gate = make_gate(GENES, anchor.copy(), ("blood",), factor=0.2, blood_inside_factor=0.5, blood_inside_all=True)
    out = gate(anchor, np.ones((4, 6), dtype=np.float32))
    expected = np.ones((4, 6), dtype=np.float32); expected[:2, :] = 0.5; expected[2:, :2] = 0.2
    np.testing.assert_allclose(out, expected)
    assert gate.info["blood_inside_all"] is True


def test_blood_inside_all_false_equals_default():
    counts = np.ones((4, 6)); counts[:2, :2] = 500; counts[2:, :2] = 0
    anchor = _log(counts)
    g1 = make_gate(GENES, anchor.copy(), ("blood",), factor=0.2, blood_inside_factor=0.5)
    g2 = make_gate(GENES, anchor.copy(), ("blood",), factor=0.2, blood_inside_factor=0.5, blood_inside_all=False)
    np.testing.assert_array_equal(g1(anchor, np.ones((4, 6), dtype=np.float32)), g2(anchor, np.ones((4, 6), dtype=np.float32)))


def test_blood_globin_extra_scales_globins_on_top_of_general_factor():
    counts = np.ones((4, 6)); counts[:2, :2] = 500; counts[2:, :2] = 0
    anchor = _log(counts)
    kw = dict(factor=0.2, blood_inside_factor=0.5, blood_inside_all=True)
    base = make_gate(GENES, anchor.copy(), ("blood",), **kw)(anchor, np.ones((4, 6), dtype=np.float32))
    gate = make_gate(GENES, anchor.copy(), ("blood",), blood_globin_extra=0.4, **kw)
    out = gate(anchor, np.ones((4, 6), dtype=np.float32))
    expected = np.ones((4, 6), dtype=np.float32); expected[:2, :] = 0.5; expected[:2, :2] = 0.2; expected[2:, :2] = 0.2
    np.testing.assert_allclose(out, expected, rtol=1e-6)
    np.testing.assert_array_equal(out[2:], base[2:])
    assert gate.info["blood_globin_extra"] == 0.4


def test_blood_globin_extra_requires_blood_inside_all():
    anchor = _log(np.ones((4, 6)))
    try:
        make_gate(GENES, anchor.copy(), ("blood",), factor=0.2, blood_inside_factor=0.5, blood_globin_extra=0.4)
    except ValueError as e:
        assert "blood_inside_all" in str(e)
    else:
        raise AssertionError("ValueError esperado")
