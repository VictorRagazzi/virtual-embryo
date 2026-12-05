import numpy as np
from scipy import sparse

from src.scripts.run_e128_real_fit import aplicar_delta


def _X(seed=0):
    rng = np.random.default_rng(seed)
    c = rng.poisson(0.3, (20, 50)).astype(float) * rng.random((20, 50)) * 50
    c[3] = 0
    c = c / np.maximum(c.sum(1, keepdims=True), 1e-9) * 1e4
    return sparse.csr_matrix(np.log1p(c).astype(np.float32))


def test_zero_delta_identidade():
    X = _X()
    Y = aplicar_delta(X, np.zeros(50))
    assert np.abs((X - Y).toarray()).max() < 1e-4


def test_soma_e_zeros():
    X = _X()
    d = np.random.default_rng(1).normal(0, 0.5, 50)
    Y = aplicar_delta(X, d)
    s = np.expm1(Y.toarray().astype(np.float64)).sum(1)
    ok = np.asarray(X.sum(1)).ravel() > 0
    assert np.allclose(s[ok], 1e4, rtol=1e-4)
    assert s[3] == 0
    assert ((X.toarray() == 0) == (Y.toarray() == 0)).all()


def test_grupos_c0_identico():
    from src.scripts.run_e128_real_fit import aplicar_delta_grupos
    X = _X()
    d = np.random.default_rng(2).normal(0, 0.5, 50)
    g = np.random.default_rng(3).integers(0, 3, 20)
    for tau in (0.0, 0.3):
        A = aplicar_delta(X, d, tau)
        B = aplicar_delta_grupos(X, d, g, np.zeros((3, 50)), tau)
        assert abs(A - B).max() == 0
        assert A.shape == B.shape


def test_grupos_equivale_linha_a_linha():
    from src.scripts.run_e128_real_fit import aplicar_delta_grupos
    X = _X()
    d = np.random.default_rng(2).normal(0, 0.5, 50)
    dg = np.random.default_rng(4).normal(0, 0.5, (3, 50))
    g = np.random.default_rng(3).integers(0, 3, 20)
    B = aplicar_delta_grupos(X, d, g, dg, 0.2).toarray()
    for i in range(20):
        assert np.allclose(aplicar_delta(X[i], d + dg[g[i]], 0.2).toarray()[0], B[i], atol=1e-6)
