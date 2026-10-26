import numpy as np

from src.scripts.run_e031_selective_activation import scale_prediction


def case():
    rng = np.random.default_rng(0)
    source = {"proportion": np.array([.5, .3, .2], np.float32), "latent_mean": rng.normal(size=(3, 4)).astype(np.float32),
              "latent_dispersion": np.ones((3, 4), np.float32)}
    pred = {"proportion": np.array([.2, .3, .5], np.float32), "latent_mean": rng.normal(size=(3, 4)).astype(np.float32),
            "latent_dispersion": 2 * np.ones((3, 4), np.float32)}
    return source, pred


def test_gamma_one_is_identity():
    source, pred = case()
    assert scale_prediction(pred, source, 1.0) is pred


def test_gamma_scales_linearly():
    source, pred = case()
    for g in (0.5, 1.5):
        out = scale_prediction(pred, source, g)
        np.testing.assert_allclose(out["latent_mean"] - source["latent_mean"],
                                   g * (pred["latent_mean"] - source["latent_mean"]), atol=1e-6)
        assert abs(out["proportion"].sum() - 1) < 1e-6
        # log-ratio of proportions to source scales linearly up to the normalising constant
        lr = np.log(out["proportion"] / source["proportion"])
        target = g * np.log(pred["proportion"] / source["proportion"])
        np.testing.assert_allclose(lr - lr.mean(), target - target.mean(), atol=1e-5)
        np.testing.assert_array_equal(out["latent_dispersion"], pred["latent_dispersion"])


def test_gamma_zero_returns_source():
    source, pred = case()
    out = scale_prediction(pred, source, 0.0)
    np.testing.assert_allclose(out["proportion"], source["proportion"], atol=1e-6)
    np.testing.assert_allclose(out["latent_mean"], source["latent_mean"], atol=1e-6)


def test_group_gamma_constant_matches_scalar_and_rows_scale():
    source, pred = case()
    np.testing.assert_allclose(scale_prediction(pred, source, np.full(3, 1.25))["latent_mean"],
                               scale_prediction(pred, source, 1.25)["latent_mean"], atol=1e-6)
    g = np.array([0.5, 1.0, 2.0])
    out = scale_prediction(pred, source, g)
    np.testing.assert_allclose(out["latent_mean"] - source["latent_mean"],
                               g[:, None] * (pred["latent_mean"] - source["latent_mean"]), atol=1e-6)
    lr = np.log(out["proportion"] / source["proportion"])
    target = g * np.log(pred["proportion"] / source["proportion"])
    np.testing.assert_allclose(lr - lr.mean(), target - target.mean(), atol=1e-5)
