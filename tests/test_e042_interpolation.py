import inspect
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "scripts"))
import run_e042_d012_interpolation as m  # noqa: E402


def test_arm_shifts_do_not_touch_e95():
    assert list(inspect.signature(m.arm_shifts).parameters) == ["m_src", "m_ext", "t"]
    for fn in (m.arm_shifts, m.binned_median_fit, m.quantile_map, m.full_shifts, m.apply_shift):
        src = inspect.getsource(fn).lower()
        assert "e95" not in src and "e9.5" not in src
    # E9.5 so e lido no diagnostico/submissao
    assert "E95" in inspect.getsource(m.true_delta_diagnostic)
    assert 'official_mean("E95")' not in inspect.getsource(m.run_local)


def test_shifts_properties():
    rng = np.random.default_rng(0)
    m85 = rng.gamma(2, 0.3, 500)
    m14 = m85 * 0.5 + 0.7 + rng.normal(0, 0.05, 500)
    s = m.arm_shifts(m85, m14, 1 / 6)
    assert np.allclose(s["A1"], (m14 - m85) / 6)
    assert np.all(s["A0"] == 0)
    assert (s["A4_k100"] != 0).sum() == 100 and (s["A4_k500"] != 0).sum() == 500
    assert np.allclose(s["A4_k100"][s["A4_k100"] != 0], s["A2"][s["A4_k100"] != 0])
    # residualizacao remove tendencia: A2 menor que A1 em norma
    assert np.linalg.norm(s["A2"]) < np.linalg.norm(s["A1"])
    mapped = m.quantile_map(m85, m14)
    assert np.allclose(np.sort(mapped), np.sort(m85))


def test_output_contract_synthetic(tmp_path):
    genes = [f"g{i}" for i in range(20)]
    x = np.abs(np.random.default_rng(1).normal(size=(6, 20))).astype(np.float32)
    shift = np.zeros(20, np.float32)
    shift[:10] = -5.0
    y = m.apply_shift(x, shift)
    assert y.dtype == np.float32 and (y >= 0).all() and np.isfinite(y).all()
    p = tmp_path / "t.h5ad"
    ad.AnnData(X=y, obs=pd.DataFrame(index=[f"c{i}" for i in range(6)]), var=pd.DataFrame(index=genes)).write_h5ad(p)
    rep = m.validate(p, genes, 6)
    assert rep["shape"] == "6x20" and rep["dtype"] == "float32"
