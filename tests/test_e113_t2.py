import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch

from src.approaches.population_transformer.nonlinear_pca import ApproximateKernelPCA, GroupTransitionTransformer
from src.m0_contract import validate_task2_output
from src.scripts.run_e029_grouped_official import generate_zero_weighted, group_state
from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
from src.scripts.run_e113_t2_heart_v0 import (
    compute_floor_ceiling,
    compute_rms,
    inherit_positions,
    score_replicate_skills,
)


def _valid_t2_adata(n_obs: int = 1000, n_genes: int = 6) -> tuple[ad.AnnData, list[str]]:
    rng = np.random.default_rng(7)
    genes = [f"G{i}" for i in range(n_genes)]
    X = np.abs(rng.normal(1.0, 0.5, size=(n_obs, n_genes))).astype(np.float32)
    coords = rng.normal(0.0, 10.0, size=(n_obs, 3)).astype(np.float32)
    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame(index=[f"cell_{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=genes),
    )
    adata.obsm["spatial_3D"] = coords
    return adata, genes


def test_inherited_position_and_scale():
    rng = np.random.default_rng(123)
    xyz_src = rng.normal(loc=[10.0, -5.0, 3.0], scale=4.0, size=(50, 3)).astype(np.float32)
    selected = np.array([0, 3, 7, 12, 25, 31, 44, 49], dtype=np.int64)
    s_hat = 1.73

    xyz_unscaled = inherit_positions(xyz_src, selected, scale=1.0)
    xyz_scaled = inherit_positions(xyz_src, selected, scale=s_hat)

    assert xyz_unscaled.dtype == np.float32
    assert xyz_scaled.dtype == np.float32
    assert xyz_scaled.shape == (len(selected), 3)

    rms_in = compute_rms(xyz_src[selected])
    rms_unscaled = compute_rms(xyz_unscaled)
    rms_scaled = compute_rms(xyz_scaled)
    np.testing.assert_allclose(rms_unscaled, rms_in, rtol=1e-5)
    np.testing.assert_allclose(rms_scaled, s_hat * rms_in, rtol=1e-5)

    # Quando selected cobre toda a fonte, o centróide da saída é zero
    xyz_all = inherit_positions(xyz_src, np.arange(len(xyz_src)), scale=s_hat)
    np.testing.assert_allclose(xyz_all.mean(axis=0), np.zeros(3), atol=1e-4)
    np.testing.assert_allclose(compute_rms(xyz_all), s_hat * compute_rms(xyz_src), rtol=1e-5)


def test_validate_task2_output_accepts_valid_and_rejects_invalid():
    adata, genes = _valid_t2_adata(n_obs=1000, n_genes=5)
    summary = validate_task2_output(adata, genes)
    assert summary["shape"] == "1000x5"
    assert summary["spatial_shape"] == "1000x3"
    assert summary["spatial_dtype"] == "float32"

    # Rejeita NaN em X
    bad_nan_x = adata.copy()
    bad_nan_x.X[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_task2_output(bad_nan_x, genes)

    # Rejeita NaN em spatial_3D
    bad_nan_xyz = adata.copy()
    bad_nan_xyz.obsm["spatial_3D"] = bad_nan_xyz.obsm["spatial_3D"].copy()
    bad_nan_xyz.obsm["spatial_3D"][0, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_task2_output(bad_nan_xyz, genes)

    # Rejeita negativo em X
    bad_neg = adata.copy()
    bad_neg.X[0, 0] = -0.1
    with pytest.raises(ValueError, match="negativos"):
        validate_task2_output(bad_neg, genes)

    # Rejeita genes fora de ordem
    bad_genes = adata[:, [1, 0, 2, 3, 4]].copy()
    with pytest.raises(ValueError, match="ordem/identidade"):
        validate_task2_output(bad_genes, genes)

    # Rejeita ausência de spatial_3D
    no_spatial = adata.copy()
    del no_spatial.obsm["spatial_3D"]
    with pytest.raises(ValueError, match="spatial_3D"):
        validate_task2_output(no_spatial, genes)

    # Rejeita n fora do intervalo [1000, 25179]
    too_small, _ = _valid_t2_adata(n_obs=999, n_genes=5)
    with pytest.raises(ValueError, match="mínimo"):
        validate_task2_output(too_small, genes)


def test_skill_aggregation_official_weights():
    floor_rep = {
        "de_score": 0.0,
        "de_direction": 0.0,
        "mmd_u": 0.10,
        "variogram": 0.02,
        "d2_shape": 0.05,
        "occupancy_dice": 0.60,
        "scale_log_ratio": -0.50,  # entra em valor absoluto -> 0.50
        "neighborhood_mmd": 0.08,
    }
    ceil_rep = {
        "de_score": 0.90,
        "de_direction": 0.85,
        "mmd_u": 0.005,
        "variogram": 0.001,
        "d2_shape": 0.005,
        "occupancy_dice": 0.95,
        "scale_log_ratio": -0.02,  # entra em valor absoluto -> 0.02
        "neighborhood_mmd": 0.005,
    }
    floor_means, ceiling_means = compute_floor_ceiling([floor_rep], [ceil_rep])

    at_floor = score_replicate_skills(floor_rep, floor_means, ceiling_means)
    assert at_floor["total"] == pytest.approx(50.0, abs=1e-9)
    for b_val in at_floor["blocks"].values():
        assert b_val == pytest.approx(50.0, abs=1e-9)

    at_ceil = score_replicate_skills(ceil_rep, floor_means, ceiling_means)
    assert at_ceil["total"] == pytest.approx(100.0, abs=1e-9)
    for b_val in at_ceil["blocks"].values():
        assert b_val == pytest.approx(100.0, abs=1e-9)

    # Verifica que |scale_log_ratio| simétrico (+0.50 vs -0.50) dá exatamente o mesmo skill
    flipped_floor = dict(floor_rep, scale_log_ratio=0.50)
    assert score_replicate_skills(flipped_floor, floor_means, ceiling_means)["total"] == pytest.approx(50.0, abs=1e-9)


def test_return_selected_false_bitwise_identical_and_true_returns_indices():
    rng = np.random.default_rng(11)
    n_cells, n_genes, latent_dim, groups = 40, 12, 4, 3
    expr = np.maximum(rng.normal(1.0, 0.5, size=(n_cells, n_genes)), 0.0).astype(np.float32)

    encoder = ApproximateKernelPCA(n_landmarks=10, n_components=latent_dim, gamma=0.05, ridge=0.01, seed=42)
    encoder.fit_embedding(expr)
    latent = encoder.transform(expr)
    encoder.fit_decoder([latent], [expr])

    from sklearn.cluster import MiniBatchKMeans

    clusterer = MiniBatchKMeans(n_clusters=groups, random_state=42, n_init=3, batch_size=16).fit(latent)
    input_state, _, labels = group_state(latent, clusterer)
    support = group_support_of(expr, labels, groups)

    pred = {
        "proportion": input_state["proportion"].copy(),
        "latent_mean": (input_state["latent_mean"] + 0.05).astype(np.float32),
        "latent_dispersion": input_state["latent_dispersion"].copy(),
    }

    mats_default, groups_default = generate_zero_weighted(
        pred, input_state, latent, expr, labels, encoder, 15, 42, support, [0.0],
    )
    mats_false, groups_false = generate_zero_weighted(
        pred, input_state, latent, expr, labels, encoder, 15, 42, support, [0.0], return_selected=False,
    )
    mats_true, groups_true, selected = generate_zero_weighted(
        pred, input_state, latent, expr, labels, encoder, 15, 42, support, [0.0], return_selected=True,
    )

    assert np.array_equal(mats_default[0.0], mats_false[0.0])
    assert np.array_equal(groups_default, groups_false)
    assert np.array_equal(mats_default[0.0], mats_true[0.0])
    assert np.array_equal(groups_default, groups_true)
    assert selected.shape == (15,)
    assert len(np.unique(selected)) == 15
    assert np.array_equal(labels[selected], groups_true)

    # Também valida rollout_step com return_selected=False vs True
    torch.manual_seed(53)
    model = GroupTransitionTransformer(latent_dim, groups, model_dim=16, heads=4, layers=2, dropout=0.0)
    model.eval()
    normalize = lambda x: x.astype(np.float32)

    out_def, g_def, info_def = rollout_step(
        model, encoder, normalize, clusterer, expr, support, 15, 42, 1.0, 0.0, groups, torch.device("cpu"),
    )
    out_false, g_false, info_false = rollout_step(
        model, encoder, normalize, clusterer, expr, support, 15, 42, 1.0, 0.0, groups, torch.device("cpu"),
        return_selected=False,
    )
    out_true, g_true, info_true, sel_roll = rollout_step(
        model, encoder, normalize, clusterer, expr, support, 15, 42, 1.0, 0.0, groups, torch.device("cpu"),
        return_selected=True,
    )
    assert np.array_equal(out_def, out_false)
    assert np.array_equal(g_def, g_false)
    assert info_def == info_false
    assert np.array_equal(out_def, out_true)
    assert np.array_equal(g_def, g_true)
    assert info_def == info_true
    assert sel_roll.shape == (15,)
    assert len(np.unique(sel_roll)) == 15
