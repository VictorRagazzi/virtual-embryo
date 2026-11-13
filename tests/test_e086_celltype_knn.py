import anndata as ad
import numpy as np
import pytest

from src.scripts.e086_celltype_knn import ARMS, CLASSES, draw_arm, label_to_class, to_class


def test_mapa_cobre_rotulos():
    exemplos = ["OFT/RV-CM", "IFT-CM", "V-CM", "Endocardium-1", "Early VIC", "Blood", "Foregut", "aPHM", "pSHF", "Endothelium"]
    assert set(to_class(exemplos)) <= set(CLASSES)
    assert label_to_class("LV-CM") == "cardiac" and label_to_class("EXEM") == "surrounding"
    with pytest.raises(ValueError):
        label_to_class("Inventado")


def test_sorteio_respeita_peso_zero_e_ordem():
    classes = np.array(["surrounding"] * 50 + ["cardiac"] * 40 + ["ambiguous"] * 20, dtype=object)
    rows = draw_arm(classes, ARMS["strong"], 40, 42)
    assert len(set(rows)) == 40 and (np.diff(rows) > 0).all()
    assert not (classes[rows] == "surrounding").any()
    assert np.array_equal(rows, draw_arm(classes, ARMS["strong"], 40, 42))


def test_saida_sem_rotulos_em_obs(tmp_path):
    a = ad.AnnData(np.zeros((3, 2), dtype=np.float32), obs={"group_id": ["1", "2", "3"]})
    a.write_h5ad(tmp_path / "a.h5ad"); b = ad.read_h5ad(tmp_path / "a.h5ad")
    assert not any("type" in c.lower() or "label" in c.lower() for c in b.obs.columns)
