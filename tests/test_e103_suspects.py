import numpy as np
import pytest

from src.scripts.analyze_e103_suspects import (centroid_dispersion, cv2_curve, decompose, detection_curve, group_stats,
                                               logfold, trend_stats)


def test_logfold():
    assert logfold(3.0, 0.0) == pytest.approx(2.0)
    np.testing.assert_allclose(logfold([1.0, 7.0], [1.0, 1.0]), [0.0, 2.0])
    assert logfold(0.0, 0.0) == 0.0


def test_trend_stats_perfeito_e_oposto():
    d = np.array([-2., -1., 0.5, 1., 2., 3.])
    ts = trend_stats(d, 2 * d)
    assert ts["pearson"] == pytest.approx(1.0) and ts["slope"] == pytest.approx(2.0) and ts["frac_oposto"] == 0.0
    ts = trend_stats(d, -d)
    assert ts["slope"] == pytest.approx(-1.0) and ts["frac_oposto"] == 1.0 and ts["n_genes_absp_gt"] == 3
    ts = trend_stats(d, 2 * d, keep=np.array([1, 1, 1, 1, 0, 0], bool))
    assert ts["n_genes"] == 4


def test_trend_stats_degenerado():
    ts = trend_stats(np.zeros(5), np.arange(5.0))
    assert np.isnan(ts["pearson"]) and ts["n_genes"] == 5


def test_detection_curve():
    mean = np.array([0.02, 0.03, 5.0, 50.0]); frac = np.array([0.1, 0.3, 0.9, 1.0])
    dc = detection_curve(mean, frac, edges=np.array([0.01, 0.1, 10.0, 100.0]))
    assert dc["n_genes"].tolist() == [2, 1, 1]
    assert dc["mean_frac"].tolist() == pytest.approx([0.2, 0.9, 1.0])


def test_cv2_curve():
    mean = np.array([1.0, 2.0, 0.0]); var = np.array([4.0, 4.0, 0.0])
    c = cv2_curve(mean, var, edges=np.array([0.5, 10.0]))
    assert c["n_genes"].tolist() == [2] and c["cv2_mediana"][0] == pytest.approx(np.median([4.0, 1.0]))


def test_decompose_soma_exata():
    s, e = np.array([.5, .5]), np.array([1.0, 0.0])
    s2, e2 = np.array([.25, .75]), np.array([0.8, 0.1])
    d = decompose(s, e, s2, e2)
    assert d["total_pred"] - d["total_ref"] == pytest.approx(d["efeito_composicao"] + d["efeito_identidade"])
    assert d["efeito_composicao"] == pytest.approx(-0.25)


def test_group_stats_e_dispersao():
    X = np.log1p(np.array([[1., 0.], [3., 0.], [0., 5.]], dtype=np.float32))
    st = group_stats(X, np.array(["a", "a", "b"]))
    assert st["a"]["mean"].tolist() == pytest.approx([2.0, 0.0]) and st["a"]["frac"].tolist() == [1.0, 0.0]
    assert st["a"]["var"][0] == pytest.approx(2.0) and st["b"]["n"] == 1
    assert centroid_dispersion(np.array([[0., 0.], [2., 0.]])) == pytest.approx(1.0)
