import numpy as np
import pytest

from src.approaches.population_transformer.nonlinear_pca import decode_zero_weighted_change


class LinearEncoder:
    def __init__(self, W): self.W = W
    def inverse_transform(self, z): return np.asarray(z, dtype=np.float32) @ self.W


def _case():
    W = np.array([[1., 0., 2.], [0., 1., 1.]], dtype=np.float32)
    source_latent = np.array([[0., 0.], [1., 1.], [5., 5.]], dtype=np.float32)
    source_expression = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]], dtype=np.float32)
    predicted = np.array([[0.9, 1.1], [5., 4.], [0., 1.]], dtype=np.float32)  # linha 0: vizinho = linha 1
    groups = np.zeros(3, dtype=np.int64)
    support = np.ones((1, 3), dtype=bool)
    return LinearEncoder(W), predicted, source_latent, source_expression, groups, support, W


def test_default_identical_without_kwarg():
    m, p, sl, se, g, sup, _ = _case()
    a = decode_zero_weighted_change(m, p, sl, se, g, sup, 0.0)
    b = decode_zero_weighted_change(m, p, sl, se, g, sup, 0.0, self_anchor=False)
    assert np.array_equal(a, b)


def test_self_anchor_uses_own_row():
    m, p, sl, se, g, sup, W = _case()
    nn = decode_zero_weighted_change(m, p, sl, se, g, sup, 0.0)
    own = decode_zero_weighted_change(m, p, sl, se, g, sup, 0.0, self_anchor=True)
    expected_nn0 = np.maximum(se[1] + (p[0] - sl[1]) @ W, 0)
    expected_own0 = np.maximum(se[0] + (p[0] - sl[0]) @ W, 0)
    assert np.allclose(nn[0], expected_nn0)
    assert np.allclose(own[0], expected_own0)
    assert not np.allclose(nn[0], own[0])
    for i in range(3):
        assert np.allclose(own[i], np.maximum(se[i] + (p[i] - sl[i]) @ W, 0))


def test_self_anchor_size_mismatch():
    m, p, sl, se, g, sup, _ = _case()
    with pytest.raises(ValueError):
        decode_zero_weighted_change(m, p[:2], sl, se, g, sup, 0.0, self_anchor=True)
