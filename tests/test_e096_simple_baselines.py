import inspect

import numpy as np

from src.scripts import run_e096_simple_baselines as m


def _lat(seed, shift=0.0, n=400, d=6):
    return (np.random.default_rng(seed).normal(size=(n, d)) + shift).astype(np.float32)


def test_mean_and_group_shift():
    a, b = _lat(0), _lat(1, 2.0)
    assert np.allclose(m.fit_mean_shift(a, b), 2.0, atol=0.3)
    km, sh = m.fit_group_shift(a, b, k=4, seed=1)
    assert sh.shape == (4, 6) and np.isfinite(sh).all()
    assert m.anchor_shifts("C", b[:10], {"group": (km, sh)}).shape == (10, 6)


def test_ot_shift_shapes_and_direction():
    a, b = _lat(0), _lat(1, 3.0)
    x, disp = m.fit_ot_shift(a, b, n_sub=200, seed=1, iters=100)
    assert x.shape == disp.shape == (200, 6)
    assert disp.mean() > 2.0
    s = m.anchor_shifts("D", b[:15], {"ot": (x, disp)})
    assert s.shape == (15, 6)


def test_sinkhorn_marginals():
    P = m.sinkhorn_plan(_lat(0, n=50), _lat(1, 1.0, n=60), iters=500)
    assert np.allclose(P.sum(1), 1 / 50, atol=1e-4) and np.allclose(P.sum(0), 1 / 60, atol=1e-4)


def test_no_e105_in_fitting_code():
    for f in (m.fit_mean_shift, m.fit_group_shift, m.sinkhorn_plan, m.fit_ot_shift, m.ot_anchor_shift,
              m.anchor_shifts, m.decode_arm):
        src = inspect.getsource(f)
        assert "E105" not in src.upper() and "_ex.h5ad" not in src
    main_src = inspect.getsource(m.main)
    assert "E105" not in main_src.split("score_arms(")[0].replace('"data/E105.h5ad (só score)"', "")
    assert "_ex.h5ad" not in inspect.getsource(m)
