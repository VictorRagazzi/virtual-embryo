from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sklearn.cluster import MiniBatchKMeans

from src.approaches.population_transformer.nonlinear_pca import SpatialGroupTransitionTransformer
from src.scripts.run_e029_grouped_official import state_loss
from src.scripts.run_e113_t2_heart_v0 import compute_rms
from src.scripts.run_e118_t2_heart_spatial import (
    apply_canonical_frame,
    apply_spatial_group_transform,
    build_spatial_temporal_transitions,
    canonical_frame,
    compute_spatial_transition_diagnostics,
    evaluate_e118_criteria,
    fit_multi_spatial,
    spatial_group_state,
    spatial_state_loss,
)


def _skewed_cloud(seed: int = 7, n: int = 300) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Variâncias distintas (3, 1.5, 0.5) e assimetria forte para resolver 3º momento sem ambiguidade.
    x = rng.exponential(scale=1.0, size=n) * 3.0
    y = rng.exponential(scale=1.0, size=n) * 1.5
    z = rng.exponential(scale=1.0, size=n) * 0.5
    return np.column_stack([x, y, z]).astype(np.float64)


def test_canonical_frame_proper_rotation_rms1_and_invariance():
    pts = _skewed_cloud(seed=11, n=400)
    mu, R, rms = canonical_frame(pts)

    assert mu.shape == (3,)
    assert R.shape == (3, 3)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-7)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-7)

    z = apply_canonical_frame(pts, mu, R, rms)
    assert z.shape == pts.shape
    assert np.allclose(z.mean(axis=0), np.zeros(3), atol=1e-5)
    assert compute_rms(z) == pytest.approx(1.0, abs=1e-5)

    # Rotação própria aleatória (QR com det=+1) + translação + escala positiva
    rng = np.random.default_rng(99)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 2] *= -1.0
    scale = 2.75
    shift = np.array([15.0, -40.0, 8.5], dtype=np.float64)
    pts_transformed = scale * (pts @ q) + shift

    mu2, R2, rms2 = canonical_frame(pts_transformed)
    assert np.linalg.det(R2) == pytest.approx(1.0, abs=1e-7)
    assert rms2 == pytest.approx(scale * rms, rel=1e-6)
    z2 = apply_canonical_frame(pts_transformed, mu2, R2, rms2)
    assert np.allclose(z2, z, atol=1e-5)


def test_spatial_group_state_features_and_empty_group():
    rng = np.random.default_rng(12)
    # 3 clusters, mas cluster 2 ficará vazio nos dados avaliados
    centers_k = np.array([[0.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0], [100.0, 100.0, 100.0, 100.0]], dtype=np.float32)
    clusterer = MiniBatchKMeans(n_clusters=3, random_state=0)
    clusterer.fit(centers_k)
    clusterer.cluster_centers_ = centers_k

    latent_g0 = np.zeros((4, 4), dtype=np.float32) + rng.normal(0, 0.01, size=(4, 4)).astype(np.float32)
    latent_g1 = np.array([[10.0, 0.0, 0.0, 0.0]] * 3, dtype=np.float32) + rng.normal(0, 0.01, size=(3, 4)).astype(np.float32)
    latent = np.concatenate([latent_g0, latent_g1], axis=0)

    canon_g0 = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [2.0, 4.0, 0.0]], dtype=np.float32)
    canon_g1 = np.array([[-1.0, 1.0, 2.0], [1.0, 1.0, 2.0], [0.0, 1.0, 5.0]], dtype=np.float32)
    canon = np.concatenate([canon_g0, canon_g1], axis=0)

    state, features, labels = spatial_group_state(latent, canon, clusterer)
    assert features.shape == (3, 2 * 4 + 8)
    assert np.array_equal(labels, np.array([0, 0, 0, 0, 1, 1, 1]))

    assert np.allclose(state["spatial_center"][0], canon_g0.mean(axis=0), atol=1e-6)
    assert np.allclose(state["spatial_dispersion"][0], canon_g0.std(axis=0), atol=1e-6)
    assert np.allclose(state["spatial_center"][1], canon_g1.mean(axis=0), atol=1e-6)
    assert np.allclose(state["spatial_dispersion"][1], canon_g1.std(axis=0), atol=1e-6)

    # Grupo vazio = zeros nos campos espaciais e flag vazio = 1
    assert features[2, 2 * 4 + 1] == 1.0
    assert np.allclose(state["spatial_center"][2], 0.0)
    assert np.allclose(state["spatial_dispersion"][2], 0.0)
    assert np.allclose(features[2, 2 * 4 + 2:], 0.0)
    assert np.allclose(features[0, -6:-3], state["spatial_center"][0])
    assert np.allclose(features[0, -3:], state["spatial_dispersion"][0])


def test_spatial_transformer_forward_shapes_and_positive_dispersion():
    latent_dim, groups = 12, 8
    model = SpatialGroupTransitionTransformer(latent_dim, groups, model_dim=32, heads=4, layers=2, dropout=0.0)
    model.eval()
    x = torch.randn(2, groups, 2 * latent_dim + 8)
    ids = torch.arange(groups)[None].expand(2, -1)
    with torch.no_grad():
        out = model(x, ids)

    assert out["proportion"].shape == (2, groups)
    assert out["latent_mean"].shape == (2, groups, latent_dim)
    assert out["latent_dispersion"].shape == (2, groups, latent_dim)
    assert out["spatial_center"].shape == (2, groups, 3)
    assert out["spatial_dispersion"].shape == (2, groups, 3)
    assert torch.all(out["spatial_dispersion"] > 0.0)
    assert torch.allclose(out["proportion"].sum(dim=-1), torch.ones(2), atol=1e-5)

    # zero_init_center deve iniciar spatial_center == entrada
    model_zero = SpatialGroupTransitionTransformer(
        latent_dim, groups, model_dim=32, heads=4, layers=2, dropout=0.0, zero_init_center=True,
    )
    model_zero.eval()
    with torch.no_grad():
        out_zero = model_zero(x, ids)
    assert torch.allclose(out_zero["spatial_center"], x[..., -6:-3], atol=1e-6)


def test_apply_spatial_group_transform_identity_and_clip():
    canon = np.array([[0.2, -0.4, 0.8], [0.6, 0.2, -0.2]], dtype=np.float32)
    groups = np.array([0, 1], dtype=np.int64)
    src_state = {
        "spatial_center": np.array([[0.1, 0.0, 0.2], [0.5, 0.1, 0.0]], dtype=np.float32),
        "spatial_dispersion": np.array([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0]], dtype=np.float32),
    }

    # Identidade: c_hat = c, s_hat = s => xyz = canon * rms * scale
    rms_src, scale = 200.0, 1.25
    xyz_id = apply_spatial_group_transform(canon, groups, src_state, src_state, rms_src, scale, use_dispersion=True)
    assert np.allclose(xyz_id, canon * rms_src * scale, atol=1e-4)

    # Clip respeitado: razão 10.0 -> 2.0; razão 0.01 -> 0.5
    pred_clip = {
        "spatial_center": np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32),
        "spatial_dispersion": np.array([[5.0, 0.005, 0.5], [10.0, 0.01, 1.0]], dtype=np.float32),
    }
    xyz_clipped = apply_spatial_group_transform(canon, groups, src_state, pred_clip, rms_src=1.0, scale=1.0)
    expected = np.array([
        [1.0 + (0.2 - 0.1) * 2.0, 0.0 + (-0.4 - 0.0) * 0.5, 0.0 + (0.8 - 0.2) * 1.0],
        [-1.0 + (0.6 - 0.5) * 2.0, 0.0 + (0.2 - 0.1) * 0.5, 0.0 + (-0.2 - 0.0) * 1.0],
    ], dtype=np.float32)
    assert np.allclose(xyz_clipped, expected, atol=1e-5)

    # Só deslocamento do centróide (use_dispersion=False)
    xyz_center_only = apply_spatial_group_transform(
        canon, groups, src_state, pred_clip, rms_src=1.0, scale=1.0, use_dispersion=False,
    )
    expected_center = np.array([
        [1.0 + (0.2 - 0.1), 0.0 + (-0.4 - 0.0), 0.0 + (0.8 - 0.2)],
        [-1.0 + (0.6 - 0.5), 0.0 + (0.2 - 0.1), 0.0 + (-0.2 - 0.0)],
    ], dtype=np.float32)
    assert np.allclose(xyz_center_only, expected_center, atol=1e-5)


def test_spatial_state_loss_and_fit_multi_spatial_synthetic(tmp_path: Path):
    pred = {
        "proportion": torch.tensor([[0.5, 0.5, 0.0]]),
        "latent_mean": torch.zeros(1, 3, 4),
        "latent_dispersion": torch.ones(1, 3, 4),
        "spatial_center": torch.tensor([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [99.0, 99.0, 99.0]]]),
        "spatial_dispersion": torch.tensor([[[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [99.0, 99.0, 99.0]]]),
    }
    tgt = {
        "proportion": torch.tensor([0.5, 0.5, 0.0]),
        "latent_mean": torch.zeros(3, 4),
        "latent_dispersion": torch.ones(3, 4),
        "spatial_center": torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        "spatial_dispersion": torch.tensor([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]),
    }
    observed = tgt["proportion"] > 0
    base = state_loss(pred, tgt, observed)
    assert float(spatial_state_loss(pred, tgt, observed, w_sp=0.0)) == pytest.approx(float(base), abs=1e-6)
    # Nos 2 grupos observados (2*3 = 6 entradas): diffs² = [1,0,0, 0,4,0] -> mean = 5/6; disp diff = 0
    loss_w2 = spatial_state_loss(pred, tgt, observed, w_sp=2.0)
    assert float(loss_w2 - base) == pytest.approx(2.0 * (5.0 / 6.0), abs=1e-5)

    # Pipeline sintético de build_spatial_temporal_transitions + fit_multi_spatial
    rng = np.random.default_rng(42)
    z_tr = [rng.normal(size=(60, 6)).astype(np.float32) for _ in range(3)]
    c_tr = [rng.normal(size=(60, 3)).astype(np.float32) for _ in range(3)]
    z_val = [rng.normal(size=(30, 6)).astype(np.float32) for _ in range(3)]
    c_val = [rng.normal(size=(30, 3)).astype(np.float32) for _ in range(3)]
    km = MiniBatchKMeans(n_clusters=4, random_state=42, n_init=2, batch_size=32).fit(np.concatenate(z_tr))

    pairs_tr, pairs_val = build_spatial_temporal_transitions(
        z_tr, c_tr, z_val, c_val, km,
        train_pairs_per_transition=2, val_pairs_per_transition=1,
        train_pair_cells=24, val_pair_cells=16, expected_stages=3,
    )
    assert len(pairs_tr) == 4
    assert len(pairs_val) == 2
    assert pairs_tr[0][0].shape == (4, 2 * 6 + 8)

    args = SimpleNamespace(
        model_seed=53, latent_dim=6, groups=4, dropout=0.0, learning_rate=1e-3,
        epochs=3, patience=2, output_dir=tmp_path,
    )
    model, ckpt = fit_multi_spatial(pairs_tr, pairs_val, args, torch.device("cpu"), w_sp=1.0)
    assert isinstance(model, SpatialGroupTransitionTransformer)
    assert ckpt["epochs_run"] <= 3
    assert (tmp_path / "small_spatial_checkpoint.pt").exists()


def test_evaluate_e118_criteria_and_diagnostics():
    src = {
        "proportion": np.array([0.5, 0.5, 0.0], dtype=np.float32),
        "spatial_center": np.zeros((3, 3), dtype=np.float32),
        "spatial_dispersion": np.ones((3, 3), dtype=np.float32),
    }
    tgt = {
        "proportion": np.array([0.4, 0.6, 0.0], dtype=np.float32),
        "spatial_center": np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [10.0, 10.0, 10.0]], dtype=np.float32),
        "spatial_dispersion": np.ones((3, 3), dtype=np.float32),
    }
    pred_good = {
        "spatial_center": np.array([[0.45, 0.0, 0.0], [0.0, 0.45, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        "spatial_dispersion": np.ones((3, 3), dtype=np.float32),
    }
    diag = compute_spatial_transition_diagnostics(src, pred_good, tgt)
    assert diag["n_groups_observed_target"] == 2
    assert diag["pred_center_mse"] < diag["nomove_center_mse"]

    arms_pass = {
        "M_inherit": {"blocks": {"shape_scale": {"mean": 50.0}, "local_organization": {"mean": 54.0}, "expression_change": {"mean": 52.0}}},
        "M_spatial": {"blocks": {"shape_scale": {"mean": 52.0}, "local_organization": {"mean": 54.5}, "expression_change": {"mean": 52.0}}},
    }
    crit_pass = evaluate_e118_criteria(arms_pass, diag)
    assert crit_pass["posicao_prevista_ajuda"]["passed"] is True
    assert crit_pass["movimento_aprendido"]["passed"] is True
    assert crit_pass["propose_production"] is True

    arms_fail = {
        "M_inherit": arms_pass["M_inherit"],
        "M_spatial": {"blocks": {"shape_scale": {"mean": 50.5}, "local_organization": {"mean": 54.0}, "expression_change": {"mean": 52.0}}},
    }
    crit_fail = evaluate_e118_criteria(arms_fail, diag)
    assert crit_fail["posicao_prevista_ajuda"]["passed"] is False
    assert crit_fail["propose_production"] is False
