import numpy as np
from scipy import sparse

from src.scripts.run_e128_real_fit import aplicar_delta


def _x():
    rng = np.random.default_rng(0)
    c = rng.random((6, 40)) * (rng.random((6, 40)) < 0.5) * 300
    c = c / c.sum(1, keepdims=True) * 1e4
    return sparse.csr_matrix(np.log1p(c).astype(np.float32))


def test_tau_zero_identidade():
    X, d = _x(), np.zeros(40)
    base = aplicar_delta(X, d, 0.0)
    assert np.allclose(base.toarray(), aplicar_delta(X, d).toarray())
    assert np.allclose(base.toarray(), X.toarray(), atol=1e-4)


def test_tau_corte_e_soma():
    X = _x()
    tau = 1.5
    Y = aplicar_delta(X, np.zeros(40), tau)
    v = Y.data
    # apos renormalizar, valores sobreviventes sobem; os cortados somem (nenhum na faixa (0,tau) vindo de cortes)
    assert Y.nnz < X.nnz
    assert np.allclose(np.expm1(Y.toarray().astype(np.float64)).sum(1), 1e4, rtol=1e-4)
    assert (v > 0).all()
