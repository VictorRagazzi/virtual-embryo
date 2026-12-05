import numpy as np
import pytest

from src.approaches.population_transformer.marginal_mapping import (
    calibrate_split_alpha, map_marginals, predict_group_marginals)
from src.approaches.population_transformer.nonlinear_pca import ApproximateKernelPCA, decode_zero_weighted_change


def make_source(n=60, genes=8, seed=0, groups=2):
    rng = np.random.default_rng(seed)
    x = (rng.gamma(2, 1, size=(n, genes)) * (rng.random((n, genes)) > .4)).astype(np.float32)
    return x, rng.integers(0, groups, size=n)


def test_composition_single_group_returns_source_marginal():
    x, _ = make_source(groups=1)
    labels = np.zeros(len(x), int)
    m = predict_group_marginals(x, labels, [0])
    out = np.random.default_rng(1).random(x.shape).astype(np.float32)
    mapped, _ = map_marginals(out, labels, x, labels, m, 0)
    assert np.allclose(np.sort(mapped, 0), np.sort(x, 0), atol=1e-5)


def test_rank_preserved_and_marginal_equals_target():
    x, lab = make_source(n=80)
    m = predict_group_marginals(x, lab, [0, 1])
    rng = np.random.default_rng(3)
    out = (rng.random((50, 8)) * (rng.random((50, 8)) > .3)).astype(np.float32)
    gc = rng.integers(0, 2, size=50)
    mapped, _ = map_marginals(out, gc, x, lab, m, 0)
    for j in range(8):
        a, b = out[:, j], mapped[:, j]
        for i in range(0, 50, 5):
            lt = a < a[i]
            assert (b[lt] <= b[i] + 1e-6).all()
    # target marginal: mixture of source-group quantiles with round(pi*n_g) expressed
    for j in range(8):
        expected = []
        for g in (0, 1):
            ng = int((gc == g).sum()); v = np.sort(x[lab == g, j]); v = v[v > 0]
            ne = int(round(len(v) / (lab == g).sum() * ng))
            if ne and len(v):
                pos = np.clip((np.arange(ne) + .5) / ne * len(v) - .5, 0, len(v) - 1)
                expected += list(np.interp(pos, np.arange(len(v)), v))
            expected += [0.0] * (ng - ne)
        assert np.allclose(np.sort(mapped[:, j]), np.sort(expected), atol=1e-5)


def test_float32_finite_nonneg_and_deterministic():
    x, lab = make_source()
    m = predict_group_marginals(x, lab, [0, 1], {0: np.full(8, .3), 1: np.full(8, -.3)},
                                {"bin_edges": [0, 1, 2, 3, 4, 5], "alpha": [.5] * 5})
    out = np.abs(np.random.default_rng(4).normal(size=(40, 8))).astype(np.float32)
    gc = np.arange(40) % 2
    a, _ = map_marginals(out, gc, x, lab, m, 7)
    b, _ = map_marginals(out, gc, x, lab, m, 7)
    assert a.dtype == np.float32 and np.isfinite(a).all() and (a >= 0).all() and np.array_equal(a, b)


def test_calibrate_alpha_fraction_only_and_level_only():
    rng = np.random.default_rng(0)
    G, genes, n = 3, 200, 400
    lab = np.repeat(np.arange(G), n // G + 1)[:n]
    base = rng.gamma(2, 1, size=(n, genes)) * (rng.random((n, genes)) < rng.uniform(.2, .6, genes))
    # fraction only: stage 95 keeps the expressed values, changes which cells express (drop expression randomly)
    pi_change = rng.uniform(.3, 1.0, genes)
    frac = (base * (rng.random((n, genes)) < pi_change)).astype(np.float32)
    r = calibrate_split_alpha(base.astype(np.float32), lab, frac, lab, G)
    assert np.mean(r["alpha"]) > .85
    # level only: same support, values scaled per gene
    level = (base * rng.uniform(.3, 3, genes)).astype(np.float32)
    r = calibrate_split_alpha(base.astype(np.float32), lab, level, lab, G)
    assert np.mean(r["alpha"]) < .15
    assert len(r["alpha"]) == 5 and r["alpha_zero_mu"] == 1.0


def test_keep_floor():
    x, lab = make_source()
    m = predict_group_marginals(x, lab, [0, 1])
    rng = np.random.default_rng(5)
    out = (rng.random((40, 8)) * (rng.random((40, 8)) > .5)).astype(np.float32)
    gc = np.arange(40) % 2
    plain, _ = map_marginals(out, gc, x, lab, m, 0)
    mask = np.ones_like(out, bool)
    kept, d = map_marginals(out, gc, x, lab, m, 0, keep_floor_mask=mask)
    cond = (plain == 0) & (out > 0)
    assert cond.any() and np.array_equal(kept[cond], out[cond]) and np.array_equal(kept[~cond], plain[~cond])
    assert d["floor_entries_kept"] == int(cond.sum())


def test_default_decoder_bit_identical_and_anchor_zero():
    rng = np.random.default_rng(42)
    x = (np.maximum(rng.normal(size=(60, 12)), 0) * (rng.random((60, 12)) > .3)).astype(np.float32)
    model = ApproximateKernelPCA(16, 4, .2, 1e-3, 42).fit_embedding(x[:, :6])
    z = model.transform(x[:, :6]); model.fit_decoder([z], [x])
    pred = (z[:10] + rng.normal(scale=.5, size=(10, 4))).astype(np.float32)
    g = rng.integers(0, 3, 60); sup = rng.random((3, 12)) > .4
    a = decode_zero_weighted_change(model, pred, z, x, g, sup, .1)
    b, zero = decode_zero_weighted_change(model, pred, z, x, g, sup, .1, return_anchor_zero=True)
    assert np.array_equal(a, b) and zero.shape == a.shape and zero.dtype == bool
