import numpy as np
import pytest

from src.scripts.run_e126_t3_production import (
    apply_prior_multipliers, assemble_noreplace, ensemble_state, renormalize_cp10k)


def _data():
    rng = np.random.default_rng(0)
    XW = rng.random((300, 5)).astype(np.float32)
    lW = np.repeat(np.arange(3), 100)
    X1 = rng.random((60, 5)).astype(np.float32) + 10
    l1 = np.repeat(np.arange(3), 20)
    return XW, lW, X1, l1


def test_assemble_noreplace_counts_and_unique():
    XW, lW, X1, l1 = _data()
    p = np.array([0.5, 0.3, 0.2])
    source_w = np.array([True, True, False])
    X, idx, src = assemble_noreplace(XW, lW, X1, l1, p, source_w, None, 50, 1)
    assert X.shape == (50, 5) and X.dtype == np.float32
    assert (src == "wt").sum() == 40 and (src == "ko").sum() == 10
    assert len(set(idx[src == "wt"])) == 40 and len(set(idx[src == "ko"])) == 10
    assert np.allclose(X[src == "wt"], XW[idx[src == "wt"]])
    assert np.allclose(X[src == "ko"], X1[idx[src == "ko"]])
    assert (lW[idx[src == "wt"]] == 0).sum() == 25


def test_assemble_noreplace_falls_back_to_replacement():
    XW, lW, X1, l1 = _data()
    p = np.array([0.0, 0.0, 1.0])
    X, idx, src = assemble_noreplace(XW, lW, X1, l1, p, np.array([False] * 3), None, 50, 1)
    assert len(X) == 50 and (src == "ko").all() and len(set(idx)) < 50


def test_assemble_noreplace_shift_clips_nonneg():
    XW, lW, X1, l1 = _data()
    X, _, _ = assemble_noreplace(XW, lW, X1, l1, np.array([1.0, 0, 0]), np.array([True] * 3),
                                 [np.full(5, -5.0), None, None], 10, 0)
    assert (X >= 0).all()


def test_apply_prior_multipliers():
    rng = np.random.default_rng(0)
    X = np.log1p(rng.random((6, 4)) * 100).astype(np.float32)
    X[5] = 0
    genes = ["a", "b", "c", "d"]
    prior = {"genes": {"a": {"dir": "down", "evidence": "direct"}, "d": {"dir": "up", "evidence": "inferred"},
                       "zzz": {"dir": "up", "evidence": "direct"}}, "citations": []}
    mask = np.array([True, True, False, False, True, True])
    Y = apply_prior_multipliers(X, mask, genes, prior)
    assert Y.dtype == np.float32 and (Y >= 0).all()
    assert np.array_equal(Y[~mask], X[~mask]) and np.array_equal(Y[5], X[5])
    s0, s1 = np.expm1(X[mask][:3].astype(np.float64)).sum(1), np.expm1(Y[mask][:3].astype(np.float64)).sum(1)
    assert np.allclose(s0, s1, rtol=1e-4)
    # direcao relativa: a cai, d sobe (em proporcao ao total)
    ra = np.expm1(Y[0, 0]) / np.expm1(X[0, 0])
    rd = np.expm1(Y[0, 3]) / np.expm1(X[0, 3])
    assert ra < 1 < rd and rd / ra == pytest.approx(1.33 / 0.5, rel=1e-3)
    assert np.allclose(Y[0, 1] - X[0, 1], Y[0, 1] - X[0, 1])  # b e c escalam igual
    assert np.expm1(Y[0, 1]) / np.expm1(X[0, 1]) == pytest.approx(np.expm1(Y[0, 2]) / np.expm1(X[0, 2]), rel=1e-4)


def test_ensemble_renormalizes():
    p, z = ensemble_state([[0.2, 0.2, 0.2], [0.4, 0.2, 0.2]], [np.zeros((3, 2)), np.ones((3, 2))])
    assert p.sum() == pytest.approx(1.0) and np.allclose(p, np.array([0.3, 0.2, 0.2]) / 0.7)
    assert np.allclose(z, 0.5)


def test_parser_recipe_default_and_choice():
    from src.scripts.run_e126_t3_production import build_parser
    ap = build_parser()
    assert ap.parse_args(["val"]).recipe == "e126"
    assert ap.parse_args(["prod", "--gamma", "1.0"]).recipe == "e126"
    assert ap.parse_args(["val", "--recipe", "e125"]).recipe == "e125"
    assert ap.parse_args(["prod", "--gamma", "1.0", "--recipe", "e125"]).recipe == "e125"
    with pytest.raises(SystemExit):
        ap.parse_args(["val", "--recipe", "x"])


def test_renormalize_cp10k():
    rng = np.random.default_rng(0)
    X = np.log1p(rng.random((5, 6)) * 100).astype(np.float32)
    X[2] = 0
    Y = renormalize_cp10k(X)
    assert Y.dtype == np.float32 and np.isfinite(Y).all() and (Y >= 0).all()
    s = np.expm1(Y.astype(np.float64)).sum(1)
    assert np.allclose(s[[0, 1, 3, 4]], 10000.0, rtol=1e-4)
    assert np.array_equal(Y[2], X[2])


def test_prior_explicit_fold_overrides():
    X = np.log1p(np.full((2, 3), 10.0)).astype(np.float32)
    genes = ["a", "b", "c"]
    prior = {"genes": {"a": {"dir": "down", "evidence": "direct", "fold": 0.25}}}
    Y = apply_prior_multipliers(X, np.array([True, False]), genes, prior)
    # soma preservada: a = 10*0.25/(22.5) *30
    e = np.expm1(Y[0].astype(np.float64))
    assert e.sum() == pytest.approx(30.0, rel=1e-4)
    assert e[1] / e[0] == pytest.approx(1 / 0.25, rel=1e-4)
    for bad in (0, -1):
        with pytest.raises(ValueError):
            apply_prior_multipliers(X, np.array([True, True]), genes,
                                    {"genes": {"a": {"dir": "down", "evidence": "direct", "fold": bad}}})


def test_parser_new_flags_defaults():
    from src.scripts.run_e126_t3_production import build_parser
    a = build_parser().parse_args(["prod", "--gamma", "1.0"])
    assert not a.renorm_a and not a.renorm_b and a.tag == "" and a.prior_lineages == "meso_card,meso_outro"
