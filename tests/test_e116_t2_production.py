from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from src.m0_contract import validate_task2_output
from src.scripts.run_e113_t2_heart_v0 import compute_rms, inherit_positions
from src.scripts.run_e115_t2_embryo_interp import select_panel_genes
from src.scripts.run_e116_t2_production import (
    EMBRYO_MAX_CELLS,
    EMBRYO_MIN_CELLS,
    HEART_MAX_CELLS,
    HEART_MIN_CELLS,
    _update_config_and_manifest,
    build_heart_prod_stages,
    chain_inherit_positions,
    fit_gene_standardization,
    load_panel_genes,
    sample_decoder_blocks,
)


def _synthetic_t2_adata(n_obs: int, genes: list[str]) -> ad.AnnData:
    rng = np.random.default_rng(13)
    x = np.abs(rng.normal(1.0, 0.4, size=(n_obs, len(genes)))).astype(np.float32)
    coords = rng.normal(0.0, 5.0, size=(n_obs, 3)).astype(np.float32)
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame(index=[f"c_{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=genes),
    )
    adata.obsm["spatial_3D"] = coords
    return adata


def test_load_panel_genes_and_exact_reordering(tmp_path: Path):
    panel_list = ["GeneC", "GeneA", "GeneD", "GeneB"]
    panel_file = tmp_path / "panel.txt"
    panel_file.write_text("\n  GeneC  \n\nGeneA\nGeneD\nGeneB\n", encoding="utf-8")

    panel = load_panel_genes(panel_file)
    assert list(panel) == panel_list

    src_genes = np.array(["AI646519", "GeneB", "Casp4", "GeneA", "GeneD", "Pnliprp1", "GeneC"], dtype=str)
    x_src = np.arange(5 * len(src_genes), dtype=np.float32).reshape(5, len(src_genes))

    aligned, discarded = select_panel_genes(x_src, src_genes, panel)
    assert aligned.dtype == np.float32
    assert aligned.shape == (5, 4)
    assert discarded == ["AI646519", "Casp4", "Pnliprp1"]
    col_idx = {g: i for i, g in enumerate(src_genes)}
    expected = x_src[:, [col_idx[g] for g in panel_list]]
    assert np.array_equal(aligned, expected)

    # Duplicado ou vazio no painel deve falhar
    dup_file = tmp_path / "dup.txt"
    dup_file.write_text("G1\nG2\nG1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicados"):
        load_panel_genes(dup_file)

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="vazio"):
        load_panel_genes(empty_file)


def test_two_step_chained_position_inheritance():
    rng = np.random.default_rng(77)
    xyz0 = rng.normal(loc=[20.0, -10.0, 5.0], scale=3.5, size=(24, 3)).astype(np.float32)
    # Índices propositalmente não triviais (permutados e subconjunto) para detectar composição errada
    sel1 = np.array([19, 3, 14, 0, 22, 8, 11, 5, 17, 2], dtype=np.int64)
    sel2 = np.array([7, 1, 9, 0, 4], dtype=np.int64)
    s1 = 1.25
    s2 = 1.40

    xyz2 = chain_inherit_positions(xyz0, [sel1, sel2], [s1, s2])
    assert xyz2.shape == (len(sel2), 3)
    assert xyz2.dtype == np.float32

    # Composição explícita equivalente passo a passo
    step1 = inherit_positions(xyz0, sel1, scale=s1)
    step2 = inherit_positions(step1, sel2, scale=s2)
    assert np.array_equal(xyz2, step2)

    # Deslocamentos relativos entre células i, j devem seguir sel1[sel2] e fator s1 * s2
    composed_idx = sel1[sel2]
    expected_diffs = (xyz0[composed_idx][:, None, :] - xyz0[composed_idx][None, :, :]).astype(np.float64) * (s1 * s2)
    actual_diffs = (xyz2[:, None, :] - xyz2[None, :, :]).astype(np.float64)
    np.testing.assert_allclose(actual_diffs, expected_diffs, rtol=1e-5, atol=1e-4)

    # RMS da nuvem final é exatamente s1 * s2 * RMS(xyz0[sel1[sel2]])
    np.testing.assert_allclose(
        compute_rms(xyz2),
        s1 * s2 * compute_rms(xyz0[composed_idx]),
        rtol=1e-5,
    )


def test_rejects_gene_out_of_order_and_cell_count_limits():
    genes = [f"G{i}" for i in range(6)]
    valid_min = _synthetic_t2_adata(HEART_MIN_CELLS, genes)
    res_h = validate_task2_output(valid_min, genes, min_cells=HEART_MIN_CELLS, max_cells=HEART_MAX_CELLS)
    assert res_h["shape"] == f"{HEART_MIN_CELLS}x6"

    res_e = validate_task2_output(valid_min, genes, min_cells=EMBRYO_MIN_CELLS, max_cells=EMBRYO_MAX_CELLS)
    assert res_e["shape"] == f"{EMBRYO_MIN_CELLS}x6"

    # Gene fora de ordem
    swapped = valid_min[:, [1, 0, 2, 3, 4, 5]].copy()
    with pytest.raises(ValueError, match="ordem/identidade"):
        validate_task2_output(swapped, genes, min_cells=HEART_MIN_CELLS, max_cells=HEART_MAX_CELLS)

    # Gene faltando
    missing_gene = valid_min[:, :-1].copy()
    with pytest.raises(ValueError, match="ordem/identidade"):
        validate_task2_output(missing_gene, genes, min_cells=EMBRYO_MIN_CELLS, max_cells=EMBRYO_MAX_CELLS)

    # Abaixo do mínimo (999 < 1000)
    too_few = _synthetic_t2_adata(999, genes)
    with pytest.raises(ValueError, match="mínimo"):
        validate_task2_output(too_few, genes, min_cells=HEART_MIN_CELLS, max_cells=HEART_MAX_CELLS)
    with pytest.raises(ValueError, match="mínimo"):
        validate_task2_output(too_few, genes, min_cells=EMBRYO_MIN_CELLS, max_cells=EMBRYO_MAX_CELLS)

    # Acima do máximo do embrião (5001 > 5000)
    too_many_embryo = _synthetic_t2_adata(EMBRYO_MAX_CELLS + 1, ["G0", "G1"])
    with pytest.raises(ValueError, match="máximo"):
        validate_task2_output(
            too_many_embryo, ["G0", "G1"], min_cells=EMBRYO_MIN_CELLS, max_cells=EMBRYO_MAX_CELLS,
        )

    # Acima do máximo do coração (34642 > 34641)
    too_many_heart = _synthetic_t2_adata(HEART_MAX_CELLS + 1, ["G0", "G1"])
    with pytest.raises(ValueError, match="máximo"):
        validate_task2_output(
            too_many_heart, ["G0", "G1"], min_cells=HEART_MIN_CELLS, max_cells=HEART_MAX_CELLS,
        )


def test_fit_gene_standardization_and_decoder_sampling(tmp_path: Path):
    rng = np.random.default_rng(5)
    b1 = rng.normal(1.0, 0.5, size=(120, 8)).astype(np.float32)
    b2 = rng.normal(2.0, 1.2, size=(300, 8)).astype(np.float32)

    mean, scale = fit_gene_standardization([b1, b2], chunk_size=50)
    stacked = np.concatenate([b1, b2], axis=0)
    exp_mean = stacked.mean(axis=0, dtype=np.float64).astype(np.float32)
    exp_scale = (stacked.std(axis=0, dtype=np.float64) + 1e-4).astype(np.float32)
    np.testing.assert_allclose(mean, exp_mean, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(scale, exp_scale, rtol=1e-5, atol=1e-6)

    z1 = np.zeros((120, 4), dtype=np.float32)
    z2 = np.ones((300, 4), dtype=np.float32)
    z_out, x_out, info = sample_decoder_blocks([z1, z2], [b1, b2], ["E9.5", "E10.5"], max_cells_per_stage=150, seed=42)
    assert len(z_out[0]) == 120 and len(x_out[0]) == 120
    assert len(z_out[1]) == 150 and len(x_out[1]) == 150
    assert info["E9.5"]["subsampled"] is False
    assert info["E10.5"]["subsampled"] is True
    assert info["E10.5"]["used_for_decoder"] == 150

    stages = build_heart_prod_stages()
    assert [s["name"] for s in stages] == ["E8.25", "E8.5", "E8.75", "E9.5", "E10.5"]

    cfg_path, man_path = _update_config_and_manifest(
        tmp_path, "heart", {"k": 1}, {"heart_P1": {"n_cells": 1000}}, {"s_day": 1.3},
    )
    _update_config_and_manifest(
        tmp_path, "embryo", {"k": 2}, {"embryo_P1": {"n_cells": 1000}}, {"alpha": 0.5},
    )
    assert '"heart"' in cfg_path.read_text() and '"embryo"' in cfg_path.read_text()
    man_text = man_path.read_text()
    assert '"heart_P1"' in man_text and '"embryo_P1"' in man_text
