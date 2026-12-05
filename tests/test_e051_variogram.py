import numpy as np
from common.core_metrics import variogram_score

from src.scripts.analyze_e051_variogram import (gene_bins, match_zero_fraction, oracle_marginals,
                                                sample_pairs, type_contribs, variogram_replica)


def synth(seed, n=60, g=40):
    r = np.random.default_rng(seed)
    X = r.poisson(0.7, (n, g)).astype(np.float64) * r.random((n, g))
    return X


def test_replica_matches_official():
    A, B = synth(0), synth(1, n=70)
    for s in (0, 3):
        assert abs(variogram_replica(A, B, seed=s)[0] - variogram_score(A, B, seed=s)) < 1e-12


def test_types_sum_to_va():
    A, B = synth(2), synth(3)
    _, (a, b, i, j, va, vb) = variogram_replica(A, B)
    c, f = type_contribs(a, i, j)
    assert np.allclose(c.sum(0), va, atol=1e-12)
    assert np.allclose(f.sum(0), 1)
    assert np.all(c[0] == 0)


def test_counterfactual_identity_is_zero():
    A = synth(4)
    assert variogram_replica(oracle_marginals(A, A), A)[0] < 1e-12
    assert variogram_replica(match_zero_fraction(A, A), A)[0] < 1e-12


def test_oracle_marginals_and_zero_match():
    A, B = synth(5), synth(6)
    O = oracle_marginals(A, B)
    assert np.allclose(np.sort(O, 0), np.sort(B, 0))
    Z = match_zero_fraction(A, B)
    assert np.array_equal((Z == 0).sum(0), (B == 0).sum(0))


def test_bins():
    B = synth(7); B[:, :3] = 0
    b = gene_bins(B)
    assert (b[:3] == 0).all() and b.max() == 5
