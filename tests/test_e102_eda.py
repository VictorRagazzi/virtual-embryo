import numpy as np
import pandas as pd
import pytest

from src.scripts.analyze_e102_eda import (composition, increase_leak, leak_mass, leak_ratio, load_group_map,
                                          map_labels, purity_entropy, resolve_gene_sets, set_cp10k, weighted_corr)


def test_group_csv_covers_official_classes():
    from src.scripts.e086_celltype_knn import to_class
    gmap = load_group_map("src/scripts/e102_celltype_groups.csv")
    for ct, row in gmap.iterrows():
        assert (to_class([ct])[0] == "surrounding") == bool(row["ao_redor"])
    with pytest.raises(ValueError):
        map_labels(["Inexistente"], gmap)


def test_resolve_gene_sets_regex_and_missing(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("conjunto,genes,donos\nribo,^Rp[ls],\nglob,Hbb-y Xyz,sangue\n")
    s = resolve_gene_sets(p, ["Rpl1", "Rps2", "Hbb-y", "Actb"])
    assert list(s["ribo"]["idx"]) == [0, 1] and s["ribo"]["donos"] == ()
    assert list(s["glob"]["idx"]) == [2] and s["glob"]["ausentes"] == ["Xyz"]


def test_set_cp10k():
    X = np.log1p(np.array([[1., 3., 0.], [0., 0., 5.]], dtype=np.float32))
    val, det, tot, ng = set_cp10k(X, {"a": {"idx": np.array([0, 1])}})
    np.testing.assert_allclose(val[:, 0], [4, 0], rtol=1e-6)
    assert det[:, 0].tolist() == [True, False]
    np.testing.assert_allclose(tot, [4, 5], rtol=1e-6); assert ng.tolist() == [2, 1]


def test_composition_and_leak():
    g = np.array(["a", "a", "b", "c"])
    c = composition(g, order=("a", "b", "c"), keep=g != "c")
    assert c.round(3).tolist() == [66.667, 33.333, 0.0]
    v = np.array([1., 1., 2., 0.])
    assert leak_mass(v, g, ("a",)) == pytest.approx(0.5)
    assert leak_ratio(v, g, ("a",)) == pytest.approx(((2 + 0) / 2) / 1)
    # aumento só no grupo não dono b
    assert increase_leak({"a": 1, "b": 1}, {"a": 1, "b": 3}, {"a": .5, "b": .5}, ("a",)) == 1.0


def test_purity_entropy_and_corr():
    pur, ent = purity_entropy([[10, 0], [5, 5], [0, 0]])
    assert pur.tolist() == [1.0, 0.5, 0.0]
    np.testing.assert_allclose(ent, [0, 1, 0], atol=1e-12)
    assert weighted_corr([1, 2, 3], [2, 4, 6], [1, 1, 1]) == pytest.approx(1.0)
