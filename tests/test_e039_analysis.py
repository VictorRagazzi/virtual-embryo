import numpy as np

from src.scripts.analyze_e039_local_vs_leaderboard import (
    _perm_idx, kendall_perm, pairwise_agreement, spearman_perm)


def test_pairwise_agreement_perfect_inverse_and_ties():
    assert pairwise_agreement(np.array([1., 2, 3]), np.array([10., 20, 30])) == (1.0, 3)
    assert pairwise_agreement(np.array([3., 2, 1]), np.array([10., 20, 30])) == (0.0, 3)
    frac, n = pairwise_agreement(np.array([1., 1, 3]), np.array([10., 20, 30]))
    assert n == 2 and frac == 1.0


def test_rank_correlations_monotone():
    x = np.arange(8.); perms = _perm_idx(8, 2000, 0)
    rho, p = spearman_perm(x, x ** 2, perms)
    tau, pk = kendall_perm(x, x ** 2, perms)
    assert abs(rho - 1) < 1e-9 and abs(tau - 1) < 1e-9 and p < 0.01 and pk < 0.01
