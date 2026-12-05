from pathlib import Path

import numpy as np
import pytest

from src.scripts.run_e113_t2_heart_v0 import score_replicate_skills
from src.scripts.run_e114_t2_heart_temporal import (
    OFFICIAL_VAL_EXTRAP_CEILING,
    OFFICIAL_VAL_EXTRAP_FLOOR,
    build_train_stages,
    evaluate_e114_criteria,
    fit_log_rms_scale,
    split_train_val,
)


def test_fit_log_rms_scale_synthetic():
    stages = [8.25, 8.5, 8.75, 9.5]
    true_slope = 0.25
    true_intercept = 5.4
    rms = np.exp(true_intercept + true_slope * np.asarray(stages, dtype=np.float64))

    res = fit_log_rms_scale(stages, rms, dt=1.0)
    assert res["slope"] == pytest.approx(true_slope, abs=1e-12)
    assert res["intercept"] == pytest.approx(true_intercept, abs=1e-12)
    assert res["s_fit"] == pytest.approx(np.exp(true_slope * 1.0), rel=1e-12)


def test_official_anchors_floor_50_and_ceiling_100():
    at_floor = score_replicate_skills(
        OFFICIAL_VAL_EXTRAP_FLOOR, OFFICIAL_VAL_EXTRAP_FLOOR, OFFICIAL_VAL_EXTRAP_CEILING,
    )
    assert at_floor["total"] == pytest.approx(50.0, abs=1e-9)
    for b_val in at_floor["blocks"].values():
        assert b_val == pytest.approx(50.0, abs=1e-9)

    # scale_log_ratio entra em valor absoluto: sinal negativo deve dar o mesmo resultado
    at_floor_neg_scale = dict(
        OFFICIAL_VAL_EXTRAP_FLOOR,
        scale_log_ratio=-OFFICIAL_VAL_EXTRAP_FLOOR["scale_log_ratio"],
    )
    assert score_replicate_skills(
        at_floor_neg_scale, OFFICIAL_VAL_EXTRAP_FLOOR, OFFICIAL_VAL_EXTRAP_CEILING,
    )["total"] == pytest.approx(50.0, abs=1e-9)

    at_ceil = score_replicate_skills(
        OFFICIAL_VAL_EXTRAP_CEILING, OFFICIAL_VAL_EXTRAP_FLOOR, OFFICIAL_VAL_EXTRAP_CEILING,
    )
    assert at_ceil["total"] == pytest.approx(100.0, abs=1e-9)
    for b_val in at_ceil["blocks"].values():
        assert b_val == pytest.approx(100.0, abs=1e-9)


def test_build_train_stages_excludes_e105():
    stages = build_train_stages()
    assert [s["name"] for s in stages] == ["E8.25", "E8.5", "E8.75", "E9.5"]
    assert [s["stage"] for s in stages] == [8.25, 8.5, 8.75, 9.5]
    for s in stages:
        assert "10.5" not in str(s["name"])
        assert "10.5" not in str(s["path"])
        assert "105" not in str(s["path"]).lower()
        assert float(s["stage"]) < 10.0

    with pytest.raises(ValueError, match="E10.5"):
        build_train_stages(e95_path=Path("data/T2/E10.5.h5ad"))


def test_split_train_val_90_10_disjoint():
    tr, val = split_train_val(1000, seed=0, train_frac=0.9)
    assert len(tr) == 900
    assert len(val) == 100
    assert len(np.intersect1d(tr, val)) == 0
    assert np.array_equal(np.sort(np.concatenate([tr, val])), np.arange(1000))


def test_evaluate_e114_criteria():
    make_arm = lambda total: {"total_mean": total}
    arms = {
        "B0_copy": make_arm(50.2),
        "B1_copy_sfit": make_arm(51.0),
        "M_g1_s1": make_arm(52.5),
        "M_g1_sfit": make_arm(53.5),
        "M_g2_sfit": make_arm(54.0),
    }
    crit = evaluate_e114_criteria(arms)
    assert crit["sanidade_ancoras"]["passed"] is True
    assert crit["modelo_agrega_sobre_copiar_no_tempo"]["passed"] is True
    assert crit["all_passed"] is True

    # Falha se B0 fora de [47, 53] ou M_g1_sfit < B1 + 2.0
    bad_arms = dict(arms, B0_copy=make_arm(46.5), M_g1_sfit=make_arm(52.9))
    bad_crit = evaluate_e114_criteria(bad_arms)
    assert bad_crit["sanidade_ancoras"]["passed"] is False
    assert bad_crit["modelo_agrega_sobre_copiar_no_tempo"]["passed"] is False
    assert bad_crit["all_passed"] is False
