from pathlib import Path

import numpy as np
import pytest
from sklearn.cluster import MiniBatchKMeans

from src.approaches.population_transformer.nonlinear_pca import ApproximateKernelPCA
from src.scripts.run_e029_grouped_official import group_state
from src.scripts.run_e075_rollout_e125 import group_support_of
from src.scripts.run_e113_t2_heart_v0 import compute_rms, score_replicate_skills
from src.scripts.run_e115_t2_embryo_interp import (
    ALPHA_INTERP,
    EMBRYO_PANEL_GENES,
    OFFICIAL_VAL_INTERP_CEILING,
    OFFICIAL_VAL_INTERP_FLOOR,
    build_embryo_train_stages,
    canonicalize_coords,
    compute_interpolated_scale,
    evaluate_e115_criteria,
    generate_from_state,
    interpolate_group_state,
    mix_cells_prediction,
    select_panel_genes,
)


def test_interpolate_group_state_endpoints_and_empty_group():
    p725 = np.array([0.50, 0.30, 0.20], dtype=np.float32)
    c725 = np.array([[1.0, 2.0], [-1.0, 0.5], [0.2, -0.4]], dtype=np.float32)
    d725 = np.array([[0.4, 0.2], [0.3, 0.1], [0.5, 0.6]], dtype=np.float32)
    state_725 = {"proportion": p725, "latent_mean": c725, "latent_dispersion": d725}

    p80 = np.array([0.20, 0.80, 0.0], dtype=np.float32)
    c80 = np.array([[4.0, -1.0], [2.0, 3.5], [0.0, 0.0]], dtype=np.float32)
    d80 = np.array([[0.7, 0.8], [0.9, 0.4], [0.0, 0.0]], dtype=np.float32)
    state_80 = {"proportion": p80, "latent_mean": c80, "latent_dispersion": d80}

    # a = 0 devolve E7.25 e proporções somam 1
    s0 = interpolate_group_state(state_725, state_80, 0.0)
    assert s0["proportion"].sum() == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(s0["proportion"], p725, atol=1e-6)
    np.testing.assert_allclose(s0["latent_mean"], c725, atol=1e-6)
    np.testing.assert_allclose(s0["latent_dispersion"], d725, atol=1e-6)

    # a = 1 devolve E8.0 nos grupos não vazios e preserva E7.25 no grupo vazio em E8.0
    s1 = interpolate_group_state(state_725, state_80, 1.0)
    assert s1["proportion"].sum() == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(s1["proportion"], p80, atol=1e-5)
    np.testing.assert_allclose(s1["latent_mean"][:2], c80[:2], atol=1e-6)
    np.testing.assert_allclose(s1["latent_dispersion"][:2], d80[:2], atol=1e-6)
    np.testing.assert_allclose(s1["latent_mean"][2], c725[2], atol=1e-6)
    np.testing.assert_allclose(s1["latent_dispersion"][2], d725[2], atol=1e-6)

    # a = 1/3 intermediário
    sa = interpolate_group_state(state_725, state_80, ALPHA_INTERP)
    assert sa["proportion"].sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(sa["proportion"] > 0)
    np.testing.assert_allclose(sa["latent_mean"][0], c725[0] + ALPHA_INTERP * (c80[0] - c725[0]), atol=1e-6)
    np.testing.assert_allclose(sa["latent_dispersion"][1], (1.0 - ALPHA_INTERP) * d725[1] + ALPHA_INTERP * d80[1], atol=1e-6)
    np.testing.assert_allclose(sa["latent_mean"][2], c725[2], atol=1e-6)
    np.testing.assert_allclose(sa["latent_dispersion"][2], d725[2], atol=1e-6)


def test_generate_from_state_produces_valid_cp10k_and_selected():
    rng = np.random.default_rng(7)
    n_cells, n_genes, latent_dim, groups = 40, 12, 4, 3
    expr = np.maximum(rng.normal(1.0, 0.5, size=(n_cells, n_genes)), 0.0).astype(np.float32)

    encoder = ApproximateKernelPCA(n_landmarks=10, n_components=latent_dim, gamma=0.05, ridge=0.01, seed=42)
    encoder.fit_embedding(expr)
    latent = encoder.transform(expr)
    encoder.fit_decoder([latent], [expr])

    clusterer = MiniBatchKMeans(n_clusters=groups, random_state=42, n_init=3, batch_size=16).fit(latent)
    input_state, _, labels = group_state(latent, clusterer)
    support = group_support_of(expr, labels, groups)
    target_state = {
        "proportion": input_state["proportion"].copy(),
        "latent_mean": (input_state["latent_mean"] + 0.05).astype(np.float32),
        "latent_dispersion": input_state["latent_dispersion"].copy(),
    }

    out, out_groups, info, selected = generate_from_state(
        target_state, encoder, lambda x: x.astype(np.float32), clusterer, expr, support,
        n_out=15, gen_seed=42, beta=0.0, groups=groups,
    )
    assert out.shape == (15, n_genes)
    assert out.dtype == np.float32
    assert np.isfinite(out).all() and (out >= 0).all()
    lib = np.expm1(out.astype(np.float64)).sum(axis=1)
    np.testing.assert_allclose(lib, 10_000.0, rtol=1e-4)
    assert selected.shape == (15,)
    assert len(np.unique(selected)) == 15
    assert np.array_equal(labels[selected], out_groups)
    assert "predicted_proportion" in info


def test_canonicalize_coords_properties_and_rigid_invariance():
    rng = np.random.default_rng(2026)
    base = rng.normal(loc=0.0, scale=[4.0, 2.0, 0.8], size=(180, 3))
    # Quebra simetria para garantir momento cúbico não nulo em todos os eixos
    pts = base + 0.15 * (base ** 2) + np.array([15.0, -8.0, 4.0])

    canon = canonicalize_coords(pts)
    assert canon.dtype == np.float32
    assert canon.shape == pts.shape
    np.testing.assert_allclose(canon.mean(axis=0), np.zeros(3), atol=1e-6)
    assert compute_rms(canon) == pytest.approx(1.0, rel=1e-5)

    vars_axis = np.var(canon, axis=0)
    assert vars_axis[0] >= vars_axis[1] >= vars_axis[2]
    assert np.all(np.mean(canon.astype(np.float64) ** 3, axis=0) >= -1e-7)

    # Invariância a rotação arbitrária + translação
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    transformed = pts @ q + np.array([-30.0, 12.0, 7.5])
    canon_t = canonicalize_coords(transformed)
    np.testing.assert_allclose(canon_t, canon, atol=1e-5)


def test_mix_cells_prediction_counts_and_rms():
    rng = np.random.default_rng(9)
    x_src = np.abs(rng.normal(1.0, 0.3, size=(100, 6))).astype(np.float32)
    x_tgt = np.abs(rng.normal(2.0, 0.3, size=(120, 6))).astype(np.float32)
    xyz_src = rng.normal(scale=[3.0, 1.5, 0.7], size=(100, 3)).astype(np.float32)
    xyz_tgt = rng.normal(scale=[5.0, 2.5, 1.0], size=(120, 3)).astype(np.float32)

    target_rms = 192.1
    x_mix, xyz_mix, info = mix_cells_prediction(
        x_src, xyz_src, x_tgt, xyz_tgt, n_out=60, alpha=ALPHA_INTERP, target_rms=target_rms, seed=42,
    )
    assert info == {"n_src": 40, "n_tgt": 20}
    assert x_mix.shape == (60, 6)
    assert xyz_mix.shape == (60, 3)
    assert xyz_mix.dtype == np.float32
    np.testing.assert_allclose(xyz_mix.mean(axis=0), np.zeros(3), atol=1e-4)
    assert compute_rms(xyz_mix) == pytest.approx(target_rms, rel=1e-4)


def test_compute_interpolated_scale():
    s_interp = compute_interpolated_scale(147.3, 326.6, ALPHA_INTERP)
    assert s_interp == pytest.approx(1.30398, rel=1e-4)
    assert compute_interpolated_scale(147.3, 326.6, 0.0) == pytest.approx(1.0, rel=1e-12)
    assert compute_interpolated_scale(147.3, 326.6, 1.0) == pytest.approx(326.6 / 147.3, rel=1e-12)
    with pytest.raises(ValueError):
        compute_interpolated_scale(0.0, 100.0, 0.5)
    with pytest.raises(ValueError):
        compute_interpolated_scale(100.0, 200.0, 1.5)


def test_select_panel_genes_498():
    panel = np.array([f"Gene_{i}" for i in range(EMBRYO_PANEL_GENES)], dtype=str)
    # Inserir Casp4 e Pnliprp1 como em E7.5/E8.0
    genes_500 = np.insert(panel, [50, 300], ["Casp4", "Pnliprp1"])
    assert len(genes_500) == 500
    x_500 = np.arange(10 * 500, dtype=np.float32).reshape(10, 500)

    x_498, discarded = select_panel_genes(x_500, genes_500, panel)
    assert x_498.shape == (10, EMBRYO_PANEL_GENES)
    assert x_498.dtype == np.float32
    assert discarded == ["Casp4", "Pnliprp1"]
    col_map = {str(g): i for i, g in enumerate(genes_500)}
    expected = x_500[:, [col_map[g] for g in panel]]
    assert np.array_equal(x_498, expected)

    # Erro se faltar algum gene do painel
    with pytest.raises(ValueError, match="ausentes"):
        select_panel_genes(x_498[:, :-1], panel[:-1], panel)


def test_build_embryo_train_stages_excludes_e75():
    stages = build_embryo_train_stages()
    assert [s["name"] for s in stages] == ["E6.75", "E7.25", "E8.0"]
    assert [s["stage"] for s in stages] == [6.75, 7.25, 8.0]
    with pytest.raises(ValueError, match="E7.5"):
        build_embryo_train_stages(e725_path=Path("data/T2/E7.5.h5ad"))


def test_official_embryo_anchors_and_criteria():
    at_floor = score_replicate_skills(
        OFFICIAL_VAL_INTERP_FLOOR, OFFICIAL_VAL_INTERP_FLOOR, OFFICIAL_VAL_INTERP_CEILING,
    )
    assert at_floor["total"] == pytest.approx(50.0, abs=1e-9)

    at_ceil = score_replicate_skills(
        OFFICIAL_VAL_INTERP_CEILING, OFFICIAL_VAL_INTERP_FLOOR, OFFICIAL_VAL_INTERP_CEILING,
    )
    assert at_ceil["total"] == pytest.approx(100.0, abs=1e-9)

    make_arm = lambda total: {"total_mean": total}
    arms = {
        "B0_copy": make_arm(50.1),
        "B1_copy_scale": make_arm(51.2),
        "I_state": make_arm(55.0),
        "M_model": make_arm(53.5),
        "M_model_g1": make_arm(49.0),
        "MIX_cells": make_arm(54.2),
        "C_ceiling": make_arm(99.0),
    }
    crit = evaluate_e115_criteria(arms)
    assert crit["sanidade_ancoras"]["passed"] is True
    assert crit["interpolacao_vale_a_pena"]["passed"] is True
    assert crit["interpolacao_vale_a_pena"]["best_interp_arm"] == "I_state"
    assert crit["escolha_producao_e775"]["winner"] == "I_state"
    assert crit["all_passed"] is True
