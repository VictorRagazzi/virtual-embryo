import numpy as np
import pytest

from src.scripts.run_e046_local_calibration import (
    draw_target_rows, icc_reliability, lb_scale, skill, variance_components)

FLOOR = {"de_score": 0.0, "de_direction": 0.0, "mmd_u": 0.04, "variogram": 0.0013}


def test_copy_last_is_50():
    assert lb_scale(FLOOR, FLOOR)["total"] == pytest.approx(50.0)
    assert all(v == pytest.approx(50.0) for k, v in lb_scale(FLOOR, FLOOR).items() if k != "total")


def test_skill_monotone_and_capped():
    assert skill(0.0, 0.0, 0.8464, True) == pytest.approx(0.5)
    assert skill(0.9, 0.0, 0.8464, True) == 1.0
    assert skill(0.2, 0.0, 0.8464, True) > skill(0.1, 0.0, 0.8464, True)
    assert skill(0.01, 0.04, 0.002, False) > skill(0.03, 0.04, 0.002, False)
    assert skill(0.0001, 0.04, 0.002, False) == 1.0


def test_official_anchor_values():
    # official DES formula: 0.8464 / (1.6928 - m)
    assert skill(0.3, 0.0, 0.8464, True) == pytest.approx(0.8464 / (1.6928 - 0.3))


def test_disjoint_targets_outside_partition():
    used, rows = draw_target_rows(5000, 4)
    flat = np.concatenate(rows)
    assert len(np.unique(flat)) == len(flat) == 4 * 512
    assert not np.intersect1d(flat, used).size


def test_variance_components_recovers_checkpoint_effect():
    rng = np.random.default_rng(0)
    c = rng.normal(0, 2.0, 40)[:, None, None]
    y = c + rng.normal(0, 1.0, (40, 8, 3)) + rng.normal(0, 0.5, (1, 8, 1))
    v = variance_components(y)
    assert v["c"] == pytest.approx(4.0, rel=0.4)
    assert icc_reliability(v) > 0.6 and icc_reliability(v, 8, 3) > icc_reliability(v)
