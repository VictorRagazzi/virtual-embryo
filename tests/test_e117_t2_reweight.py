import anndata as ad
import numpy as np
import pandas as pd
import pytest

from src.m0_contract import validate_task2_output
from src.scripts.run_e113_t2_heart_v0 import _save_t2_h5ad, inherit_positions
from src.scripts.run_e116_t2_production import HEART_MAX_CELLS, HEART_MIN_CELLS
from src.scripts.run_e117_t2_heart_reweight import (
    _assign_voxel_ids,
    entropy_balance_weights,
    evaluate_e117_val_criteria,
    realized_shift_stats,
    stratified_weighted_sample,
)


def test_entropy_balance_weights_hits_target_and_alpha_zero_uniform():
    rng = np.random.default_rng(17)
    n_pool, n_genes = 600, 12
    x = np.abs(rng.normal(1.2, 0.7, size=(n_pool, n_genes))).astype(np.float64)
    pb_pool = x.mean(axis=0)
    # Direção alcançável dentro do fecho convexo das células reais
    true_shift = rng.normal(0.0, 0.15, size=n_genes)
    mu_target = pb_pool + true_shift

    w, info = entropy_balance_weights(x, mu_target, lam=1e-7, maxiter=500)
    assert info["converged"] is True
    assert w.shape == (n_pool,)
    assert np.isfinite(w).all() and np.all(w >= 0.0)
    assert np.sum(w) == pytest.approx(1.0, abs=1e-12)

    mu_weighted = x.T @ w
    err = np.max(np.abs(mu_weighted - mu_target))
    assert err < 1e-3
    assert info["ess"] == pytest.approx(1.0 / np.sum(w * w), rel=1e-12)
    assert info["max_w_times_n"] == pytest.approx(np.max(w) * n_pool, rel=1e-12)

    # alpha = 0 -> mu_target == mean(X) -> pesos uniformes
    w_zero, info_zero = entropy_balance_weights(x, pb_pool, lam=1e-3, maxiter=500)
    assert info_zero["converged"] is True
    np.testing.assert_allclose(w_zero, np.full(n_pool, 1.0 / n_pool), atol=1e-12)
    assert info_zero["ess"] == pytest.approx(float(n_pool), rel=1e-9)
    assert info_zero["max_w_times_n"] == pytest.approx(1.0, rel=1e-9)


def test_stratified_weighted_sample_properties_and_determinism():
    rng = np.random.default_rng(101)
    n_pool, n_out, grid = 900, 250, 4
    xyz = rng.uniform(-10.0, 10.0, size=(n_pool, 3)).astype(np.float32)
    # Inclui pesos muito heterogêneos e alguns zeros numéricos para testar robustez
    raw_w = rng.exponential(scale=1.0, size=n_pool)
    raw_w[:10] = 0.0
    w = raw_w / raw_w.sum()

    idx_a = stratified_weighted_sample(w, xyz, n_out, seed=42, grid=grid)
    idx_b = stratified_weighted_sample(w, xyz, n_out, seed=42, grid=grid)
    idx_c = stratified_weighted_sample(w, xyz, n_out, seed=43, grid=grid)

    assert idx_a.shape == (n_out,)
    assert len(np.unique(idx_a)) == n_out
    assert np.array_equal(idx_a, idx_b)
    assert not np.array_equal(idx_a, idx_c)

    # Cota por voxel ~ proporcional: |realizado - esperado| <= 1 por voxel
    vox_ids = _assign_voxel_ids(xyz, grid)
    unique_vox, pool_counts = np.unique(vox_ids, return_counts=True)
    sampled_vox_counts = np.array([np.count_nonzero(vox_ids[idx_a] == v) for v in unique_vox])
    expected_counts = n_out * (pool_counts / float(n_pool))
    assert np.all(np.abs(sampled_vox_counts - expected_counts) <= 1.0 + 1e-12)


def test_uniform_weights_realized_shift_is_small_noise_vs_reweighted():
    rng = np.random.default_rng(7)
    n_pool, n_genes, n_out = 2000, 30, 500
    x = np.maximum(rng.normal(2.0, 0.8, size=(n_pool, n_genes)), 0.0).astype(np.float32)
    xyz = rng.normal(0.0, 5.0, size=(n_pool, 3)).astype(np.float32)
    delta = rng.normal(0.0, 0.12, size=n_genes)

    w_unif = np.full(n_pool, 1.0 / n_pool, dtype=np.float64)
    idx_unif = stratified_weighted_sample(w_unif, xyz, n_out, seed=42, grid=4)
    stats_unif = realized_shift_stats(x, idx_unif, delta)

    w_bal, _ = entropy_balance_weights(x, x.mean(axis=0, dtype=np.float64) + delta, lam=1e-4, maxiter=500)
    idx_bal = stratified_weighted_sample(w_bal, xyz, n_out, seed=42, grid=4)
    stats_bal = realized_shift_stats(x, idx_bal, delta)

    assert stats_unif["norm_ratio"] < 0.25
    assert abs(stats_unif["cos"]) < 0.35
    assert stats_bal["cos"] > 0.90
    assert stats_bal["norm_ratio"] > 0.70


def test_prod_output_passes_validate_task2_output_and_panel_contract(tmp_path):
    rng = np.random.default_rng(2026)
    n_pool, n_genes, n_out = 1500, 20, 1000
    panel = np.array([f"Gene_{i:03d}" for i in range(n_genes)], dtype=str)
    x_pool = np.maximum(rng.normal(1.5, 0.6, size=(n_pool, n_genes)), 0.0).astype(np.float32)
    xyz_pool = rng.normal(loc=[5.0, -2.0, 1.0], scale=10.0, size=(n_pool, 3)).astype(np.float32)
    ct_pool = np.array([f"CT_{i % 4}" for i in range(n_pool)], dtype=str)

    delta = rng.normal(0.0, 0.05, size=n_genes)
    w, _ = entropy_balance_weights(x_pool, x_pool.mean(axis=0, dtype=np.float64) + delta, lam=1e-3, maxiter=500)
    idx = stratified_weighted_sample(w, xyz_pool, n_out, seed=42, grid=4)
    xyz_out = inherit_positions(xyz_pool, idx, scale=1.318)

    out_path = tmp_path / "heart_v2_a2.h5ad"
    contract = _save_t2_h5ad(
        out_path,
        x_pool[idx],
        xyz_out,
        panel,
        [f"heart_v2_{i}" for i in range(n_out)],
        obs={"celltype": ct_pool[idx]},
        min_cells=HEART_MIN_CELLS,
        max_cells=HEART_MAX_CELLS,
    )
    assert contract is not None
    assert contract["shape"] == f"{n_out}x{n_genes}"
    assert contract["dtype"] == "float32"
    assert contract["spatial_dtype"] == "float32"

    adata_loaded = ad.read_h5ad(out_path)
    try:
        res = validate_task2_output(
            adata_loaded, panel, min_cells=HEART_MIN_CELLS, max_cells=HEART_MAX_CELLS,
        )
        assert res["shape"] == f"{n_out}x{n_genes}"
        assert np.array_equal(adata_loaded.var_names.to_numpy(dtype=str), panel)

        # Painel fora de ordem deve falhar
        wrong_order = adata_loaded[:, panel[::-1]].copy()
        with pytest.raises(ValueError, match="ordem/identidade"):
            validate_task2_output(
                wrong_order, panel, min_cells=HEART_MIN_CELLS, max_cells=HEART_MAX_CELLS,
            )

        # Abaixo do mínimo (999 < 1000) deve falhar
        too_few = adata_loaded[: HEART_MIN_CELLS - 1].copy()
        with pytest.raises(ValueError, match="mínimo"):
            validate_task2_output(
                too_few, panel, min_cells=HEART_MIN_CELLS, max_cells=HEART_MAX_CELLS,
            )
    finally:
        if getattr(adata_loaded, "file", None) is not None:
            adata_loaded.file.close()

    # Acima do máximo do coração (34642 > 34641) deve falhar
    too_many = ad.AnnData(
        X=np.zeros((HEART_MAX_CELLS + 1, 2), dtype=np.float32),
        obs=pd.DataFrame(index=[f"c_{i}" for i in range(HEART_MAX_CELLS + 1)]),
        var=pd.DataFrame(index=["G0", "G1"]),
    )
    too_many.obsm["spatial_3D"] = np.zeros((HEART_MAX_CELLS + 1, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="máximo"):
        validate_task2_output(
            too_many, ["G0", "G1"], min_cells=HEART_MIN_CELLS, max_cells=HEART_MAX_CELLS,
        )


def test_evaluate_e117_val_criteria_selects_smallest_valid_alpha():
    n_out = 8393
    make_summary = lambda total, expr, state, shape, local: {
        "total_mean": total,
        "blocks": {
            "expression_change": {"mean": expr},
            "state_distribution": {"mean": state},
            "shape_scale": {"mean": shape},
            "local_organization": {"mean": local},
        },
    }
    make_diag = lambda alpha, ess, cos_vals: {
        "mode": "strat",
        "alpha": alpha,
        "ess": ess,
        "per_seed": {str(s): {"cos": c} for s, c in zip((42, 43, 44), cos_vals)},
    }

    arm_summaries = {
        "copy_strat": make_summary(49.8, 48.6, 47.7, 51.8, 51.1),
        # alpha=1 falha expressão (< 51.64)
        "bal_strat_a1": make_summary(51.5, 51.0, 49.0, 51.5, 51.2),
        # alpha=2 passa todos os critérios
        "bal_strat_a2": make_summary(52.4, 52.2, 49.5, 51.2, 51.5),
        # alpha=4 também passa, mas é maior que 2
        "bal_strat_a4": make_summary(52.8, 53.0, 49.0, 50.8, 51.0),
        # alpha=8 falha ESS (< 3*n_out)
        "bal_strat_a8": make_summary(53.0, 53.5, 48.5, 50.5, 50.5),
    }
    arm_diagnostics = {
        "copy_strat": make_diag(0.0, 53742.0, [0.0, 0.0, 0.0]),
        "bal_strat_a1": make_diag(1.0, 40000.0, [0.97, 0.96, 0.98]),
        "bal_strat_a2": make_diag(2.0, 32000.0, [0.98, 0.97, 0.99]),
        "bal_strat_a4": make_diag(4.0, 26000.0, [0.99, 0.99, 0.99]),
        "bal_strat_a8": make_diag(8.0, 15000.0, [0.99, 0.99, 0.99]),
    }

    crit = evaluate_e117_val_criteria(arm_summaries, arm_diagnostics, n_out=n_out)
    assert crit["chosen_arm"] == "bal_strat_a2"
    assert crit["chosen_alpha"] == 2.0
    assert crit["accepted"] is True

    # Se uma seed tiver cos < 0.95 em alpha=2, cai para alpha=4
    arm_diagnostics["bal_strat_a2"]["per_seed"]["43"]["cos"] = 0.94
    crit2 = evaluate_e117_val_criteria(arm_summaries, arm_diagnostics, n_out=n_out)
    assert crit2["chosen_arm"] == "bal_strat_a4"
    assert crit2["chosen_alpha"] == 4.0


def test_voxel_balance_weights_hits_target_and_keeps_voxel_mass():
    """sbal: média ponderada = μ*, massa por voxel = fração do pool, α=0 → pesos uniformes."""
    from src.scripts.run_e117_t2_heart_reweight import _assign_voxel_ids, voxel_balance_weights

    rng = np.random.default_rng(0)
    n, g = 4000, 6
    X = rng.gamma(2.0, 1.0, size=(n, g))
    xyz = rng.normal(size=(n, 3))
    vox = _assign_voxel_ids(xyz, 3)
    mu0 = X.mean(0)
    w0, _ = voxel_balance_weights(X, mu0, vox, lam=0.0)
    np.testing.assert_allclose(w0, np.full(n, 1.0 / n), atol=1e-9)

    mu = mu0 + 0.05 * rng.normal(size=g)
    w, info = voxel_balance_weights(X, mu, vox, lam=1e-6)
    assert info["converged"]
    np.testing.assert_allclose(X.T @ w, mu, atol=1e-3)
    _, inv = np.unique(vox, return_inverse=True)
    mass = np.bincount(inv, weights=w)
    np.testing.assert_allclose(mass, np.bincount(inv) / n, atol=1e-12)
