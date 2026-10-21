import numpy as np

from src.scripts.analyze_e050_gene_correlation import corr_matrix, jaccard_top, sign_agree


def test_corr_matrix_matches_corrcoef():
    rng = np.random.default_rng(0)
    other, sel = rng.normal(size=(50, 7)), rng.normal(size=(50, 4))
    other[:, 2] = 3.0
    got = corr_matrix(other, sel, block=3)
    assert np.isnan(got[2]).all()
    for i in (0, 1, 3, 6):
        for j in range(4):
            assert np.isclose(got[i, j], np.corrcoef(other[:, i], sel[:, j])[0, 1], atol=1e-5)
    sel[:, 1] = 0.0
    assert np.isnan(corr_matrix(other, sel)[:, 1]).all()


def test_jaccard_and_sign():
    a = np.arange(20, dtype=float)
    assert jaccard_top(a, a) == 1.0
    assert jaccard_top(a, -a) == 1.0
    assert jaccard_top(np.arange(20.0), np.arange(20.0)[::-1]) == 0.0
    assert sign_agree(np.array([0.5, -0.5]), np.array([0.4, -0.6])) == 1.0
    assert sign_agree(np.array([0.5, -0.5]), np.array([-0.4, 0.6])) == 0.0
    assert np.isnan(sign_agree(np.array([0.1]), np.array([0.1])))
