import numpy as np
import pytest

from src.scripts.run_e121_conservative import cut, quota_draw


def test_quota_exact_and_no_repeat():
    cls = np.array(["cardiac"] * 600 + ["blood"] * 50 + ["surrounding"] * 200 + ["ambiguous"] * 150)
    rows = quota_draw(cls, {"surrounding": 0.065, "ambiguous": 0.045}, 400, 0)
    assert len(rows) == 400 and len(np.unique(rows)) == 400 and np.all(np.diff(rows) > 0)
    c = cls[rows]
    assert (c == "surrounding").sum() == 26 and (c == "ambiguous").sum() == 18
    assert np.isin(c, ["cardiac", "blood"]).sum() == 356


def test_quota_insufficient():
    cls = np.array(["cardiac"] * 100 + ["surrounding"] * 2)
    with pytest.raises(ValueError):
        quota_draw(cls, {"surrounding": 0.1}, 50, 0)


def test_cut_blood_threshold():
    M = np.array([[0.05, 0.2, 0.5], [0.05, 0.2, 0.5]], dtype=np.float32)
    out = cut(M, np.array(["blood", "cardiac"]))
    assert out.dtype == np.float32
    assert out[0].tolist() == [0.0, pytest.approx(0.2), 0.5] and out[1].tolist() == [0.0, 0.0, 0.5]
