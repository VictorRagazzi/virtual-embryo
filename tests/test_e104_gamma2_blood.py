import numpy as np
import pandas as pd
import pytest

from src.scripts.run_e104_gamma2_blood import evaluate_criteria, make_adata, swap_blood_rows


def test_troca_so_linhas_de_sangue():
    M = np.arange(30, dtype=np.float32).reshape(6, 5); mask = np.array([0, 1, 0, 0, 1, 0], bool)
    repl = np.full((2, 5), 100, np.float32); repl[1] += 1; orig = M.copy()
    out = swap_blood_rows(M, mask, repl)
    assert out.shape == M.shape and out.dtype == np.float32
    np.testing.assert_array_equal(M, orig)  # entrada intacta
    np.testing.assert_array_equal(out[~mask], M[~mask])  # fora do sangue igual, mesma ordem
    np.testing.assert_array_equal(out[mask], repl)  # sangue substituído na ordem


def test_troca_erros():
    M = np.zeros((4, 3), np.float32)
    with pytest.raises(ValueError): swap_blood_rows(M, np.array([1, 1, 0, 0], bool), np.zeros((1, 3)))
    with pytest.raises(ValueError): swap_blood_rows(M, np.array([1, 0, 0, 0], bool), np.zeros((1, 4)))


def test_make_adata_preserva_genes_e_n():
    obs = pd.DataFrame({"group_id": ["a", "b", "c"]}, index=["x", "y", "z"])
    a = make_adata(np.ones((3, 4), np.float64), obs, pd.Index(list("wxyz")), "T", fonte=["pred", "E10.5_real", "pred"])
    assert a.n_obs == 3 and list(a.var_names) == list("wxyz") and a.X.dtype == np.float32
    assert len(set(a.obs_names)) == 3 and list(a.obs["fonte"]) == ["pred", "E10.5_real", "pred"]


def test_criterios():
    real = {"Hbb-bs_sangue": 4.4, "Hbb-bt_sangue": 28.0, "Mki67_sangue": 15.9}
    ok = {"sarcomero_cardiomiocitos": 281.0, "Hbb-bs_sangue": 5.0, "Hbb-bt_sangue": 30.0, "Mki67_sangue": 30.0}
    assert evaluate_criteria(ok, real) == {"c1_sarcomero_230_350": True, "c2_globinas_adultas_ge_real": True, "c3_Mki67_le_2x_real": True}
    bad = {"sarcomero_cardiomiocitos": 590.0, "Hbb-bs_sangue": 1.0, "Hbb-bt_sangue": 17.0, "Mki67_sangue": 67.0}
    assert not any(evaluate_criteria(bad, real).values())
