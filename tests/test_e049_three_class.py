import numpy as np
import pytest

from src.approaches.population_transformer.gene_correlation_decoder import (
    correlation_preservation, fit_correlation_slopes, fit_correlation_slopes_full)
from src.approaches.population_transformer.nonlinear_pca import (
    ApproximateKernelPCA, decode_three_class, decode_zero_weighted_change)

SELECTED = np.array([1, 3, 4, 7])


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(42)
    x = (np.maximum(rng.normal(size=(60, 12)), 0) * (rng.random((60, 12)) > .3)).astype(np.float32)
    model = ApproximateKernelPCA(16, 4, .2, 1e-3, 42).fit_embedding(x[:, SELECTED])
    z = model.transform(x[:, SELECTED]); model.fit_decoder([z], [x])
    predicted = (z[:10] + rng.normal(scale=.5, size=(10, 4))).astype(np.float32)
    groups = rng.integers(0, 3, size=60)
    support = rng.random((3, 12)) > .4
    W = rng.normal(size=(4, 12)).astype(np.float32); W[:, SELECTED] = 0
    return model, predicted, z, x, groups, support, W


def run(setup, **kw):
    model, predicted, z, x, groups, support, W = setup
    return decode_three_class(model, predicted, z, x, groups, support, .1, SELECTED, W=W, **kw)


def test_defaults_equal_current_rule(setup):
    model, predicted, z, x, groups, support, _ = setup
    ref = decode_zero_weighted_change(model, predicted, z, x, groups, support, .1)
    assert np.array_equal(run(setup), ref)


def test_copy_copy_and_invariants(setup):
    model, predicted, z, x, groups, support, _ = setup
    nearest = ((predicted[:, None] - z[None]) ** 2).sum(-1).argmin(1)
    anchor = x[nearest]
    other = np.setdiff1d(np.arange(12), SELECTED)
    out = run(setup, nonhvg_zero_mode="copy", nonhvg_expressed_mode="copy")
    assert np.array_equal(out[:, other], anchor[:, other])
    base = run(setup)
    for mode in (dict(nonhvg_zero_mode="copy"), dict(nonhvg_expressed_mode="copy"),
                 dict(nonhvg_expressed_mode="correlation"),
                 dict(nonhvg_zero_mode="copy", nonhvg_expressed_mode="correlation")):
        o = run(setup, **mode)
        assert o.dtype == np.float32 and np.isfinite(o).all() and (o >= 0).all()
        assert np.array_equal(o[:, SELECTED], base[:, SELECTED])
        zero = anchor == 0
        if mode.get("nonhvg_zero_mode") == "copy":
            assert (o[:, other][zero[:, other]] == 0).all()
        if mode.get("nonhvg_expressed_mode") == "correlation":  # zero anchors follow the zero rule only
            assert np.array_equal(o[zero], base[zero]) or mode.get("nonhvg_zero_mode") == "copy"


def test_correlation_matches_formula(setup):
    model, predicted, z, x, groups, support, W = setup
    nearest = ((predicted[:, None] - z[None]) ** 2).sum(-1).argmin(1)
    anchor = x[nearest]
    base = run(setup)
    out = run(setup, nonhvg_expressed_mode="correlation")
    delta = base[:, SELECTED] - anchor[:, SELECTED]
    expect = np.maximum(anchor + delta @ W, 0)
    other = np.setdiff1d(np.arange(12), SELECTED)
    m = (anchor > 0)[:, other]
    np.testing.assert_allclose(out[:, other][m], expect[:, other][m], rtol=1e-5, atol=1e-6)


def test_slopes_recover_signal_and_ignore_noise():
    rng = np.random.default_rng(0)
    n = 600
    a = np.maximum(rng.normal(1, 1, size=(n, 3)), 0.05)
    g = 2 * a[:, 0] + rng.normal(scale=.01, size=n)
    indep = np.abs(rng.normal(size=n)) + .1
    expr = np.column_stack([a, g, indep]).astype(np.float32)
    sel = np.array([0, 1, 2])
    W, report, details = fit_correlation_slopes_full(expr[:400], expr[400:], sel, k=2, ridge=1e-3,
                                                     min_cells=20, train_split=200)
    assert W[0, 3] == pytest.approx(2, abs=.05) and details["r2"][3] > .99
    assert np.abs(W[:, 4]).max() < .3 and details["r2"][4] < .1
    assert W[:, :3].sum() == 0
    assert report["n_fitted"] == 2 and "stability_e85_vs_e95" in report
    W2, _ = fit_correlation_slopes(expr[:400], expr[400:], sel, k=2, ridge=1e-3)
    assert np.array_equal(W, W2)
    pres = correlation_preservation({"same": expr[:400]}, expr[:400], sel, details, seed=0)
    assert pres["same"]["median_abs_delta_corr"] == pytest.approx(0, abs=1e-9)
