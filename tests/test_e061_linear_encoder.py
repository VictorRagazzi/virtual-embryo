import subprocess
import sys

import numpy as np
import pytest
from sklearn.decomposition import PCA

from src.approaches.population_transformer.nonlinear_pca import ApproximateKernelPCA, LinearPCAEncoder, build_encoder
from src.scripts.build_e061_group_gamma import build_profile


def test_build_encoder_kinds():
    assert type(build_encoder("nystrom", 16, 5, 0.002, 0.01, 0)) is ApproximateKernelPCA
    assert type(build_encoder("linear", 16, 5, 0.002, 0.01, 0)) is LinearPCAEncoder
    with pytest.raises(ValueError):
        build_encoder("bogus", 16, 5, 0.002, 0.01, 0)


def test_linear_encoder_matches_sklearn_pca_and_decodes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 20)).astype(np.float32)
    expr = np.abs(rng.normal(size=(200, 30))).astype(np.float32)
    enc = build_encoder("linear", 16, 5, 0.002, 0.01, 0).fit_embedding(x)
    z = enc.transform(x)
    assert z.shape == (200, 5) and z.dtype == np.float32
    ref = PCA(n_components=5, random_state=0).fit(x).transform(x).astype(np.float32)
    np.testing.assert_allclose(z, ref, atol=1e-5)
    enc.fit_decoder([z[:100], z[100:]], [expr[:100], expr[100:]])
    out = enc.inverse_transform(z)
    assert out.shape == (200, 30) and out.dtype == np.float32 and (out >= 0).all()


def _diagnostics():
    counts = [100, 200, 5, 300]
    star = [[1.0, 2.0, 9.0, 3.0], [1.2, 2.2, 9.0, 3.2], [0.8, 1.8, 9.0, 2.8]]
    ck = {str(42 + i): {"gamma_group": s, "gamma_global": g} for i, (s, g) in enumerate(zip(star, [1.5, 1.6, 1.4]))}
    return {"summary": {"target_counts": counts, "valid_group_ids": [0, 1, 3]}, "checkpoints": ck}


def test_build_profile():
    out = build_profile(_diagnostics(), 2.0)
    w = np.array([100, 200, 5, 300.0]); v = np.array([0, 1, 3])
    r, r0 = np.array(out["r_k"]), np.array(out["r_k_e054"])
    assert (w[v] * r[v]).sum() / w[v].sum() == pytest.approx(1.0)
    assert (w[v] * r0[v]).sum() / w[v].sum() == pytest.approx(1.0)
    assert r[2] == 1.0 and r0[2] == 1.0
    np.testing.assert_allclose(out["group_gamma"], 2.0 * r)
    assert out["valid_groups"] == [0, 1, 3] and out["gamma_global_median"] == pytest.approx(1.5)
    assert r0[3] > r0[0] and r[3] < r[0]  # larger gamma_k* -> smaller inverted r


@pytest.mark.parametrize("script", ["run_e029_grouped_official", "run_e031_selective_activation", "diagnose_e054_group_gamma"])
def test_encoder_flag_default(script):
    out = subprocess.run([sys.executable, "-m", f"src.scripts.{script}", "--help"], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and "--encoder {nystrom,linear}" in out.stdout
