import numpy as np

from src.scripts.e078_fixes import GLOBINS, blood_prop_freeze_fn, globin_index
from src.scripts.e079_composition import split_scale_prediction


def test_blood_prop_freeze_fn():
    genes = np.array([GLOBINS[0], GLOBINS[1], "A", "B"])
    idx = globin_index(genes)
    # grupo 0: só globinas (sangue); grupo 1: sem globinas
    counts = np.array([[50, 50, 0, 0], [40, 40, 10, 10], [0, 0, 50, 50], [0, 0, 30, 70]], dtype=np.float64)
    source = np.log1p(counts)
    labels = np.array([0, 0, 1, 1])
    sink = []
    out = blood_prop_freeze_fn(idx, 3, 0.05, sink=sink)(source, labels, 3.0)
    assert out.dtype == np.float64 and out.tolist() == [0.0, 3.0, 3.0]
    assert list(sink[0]["flagged"]) == [0] and sink[0]["base_gamma"] == 3.0


def _case():
    src = {"proportion": np.array([.6, .4], dtype=np.float32), "latent_mean": np.zeros((2, 2), np.float32)}
    pred = {"proportion": np.array([.3, .7], dtype=np.float32), "latent_mean": np.ones((2, 2), np.float32)}
    return src, pred


def test_split_scale_prediction_array_gamma():
    src, pred = _case()
    out = split_scale_prediction(pred, src, 1.0, np.array([0.0, 2.0]))["proportion"].astype(np.float64)
    p_s, p_p = src["proportion"].astype(np.float64), pred["proportion"].astype(np.float64)
    expected = p_s[1] * (p_p[1] / p_s[1]) ** 2 / p_s[0]
    assert np.isclose(out[1] / out[0], expected, rtol=1e-5)


def test_split_scale_prediction_array_equals_scalar():
    src, pred = _case()
    a = split_scale_prediction(pred, src, 1.0, np.array([2.5, 2.5]))["proportion"]
    b = split_scale_prediction(pred, src, 1.0, 2.5)["proportion"]
    assert np.allclose(a, b, rtol=1e-6)
