import numpy as np
import torch

from src.approaches.population_transformer.group_cell_sets import (
    GroupCellSetTransitionTransformer, sample_group_cells)


def inputs():
    torch.manual_seed(42)
    model = GroupCellSetTransitionTransformer(4, 3, 8, 2, 1, 0).eval()
    cells = torch.randn(1, 3, 5, 4)
    valid = torch.tensor([[[True]*5, [True, True, False, False, False], [False]*5]])
    proportion = torch.tensor([[.7, .3, 0.]])
    centers = torch.randn(1, 3, 4)
    return model, cells, valid, proportion, centers, torch.arange(3)[None]


def test_cell_order_and_padding_do_not_change_population_prediction():
    model, cells, valid, proportion, centers, ids = inputs()
    original = model(cells, valid, proportion, centers, ids)
    order = torch.tensor([4, 1, 3, 0, 2])
    changed = cells.clone().masked_fill(~valid[..., None], 10000.)
    shuffled = model(changed[:, :, order], valid[:, :, order], proportion, centers, ids)
    for key in original:
        torch.testing.assert_close(original[key], shuffled[key], atol=2e-6, rtol=1e-5)


def test_empty_groups_are_finite_and_backpropagate():
    model, cells, valid, proportion, centers, ids = inputs()
    valid[:] = False
    result = model(cells, valid, proportion, centers, ids)
    assert all(torch.isfinite(x).all() for x in result.values())
    torch.testing.assert_close(result["proportion"].sum(-1), torch.ones(1))
    assert (result["latent_dispersion"] >= 0).all()
    sum(v.square().mean() for v in result.values()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_group_sampling_is_reproducible_unique_and_masked():
    latent = np.arange(40, dtype=np.float32).reshape(10, 4)
    labels = np.array([0]*8 + [1]*2)
    cells, valid, rows = sample_group_cells(latent, labels, 3, 4, 42)
    again = sample_group_cells(latent, labels, 3, 4, 42)
    assert all(np.array_equal(a, b) for a, b in zip((cells, valid, rows), again))
    assert valid.sum(1).tolist() == [4, 2, 0]
    assert len(np.unique(rows[valid])) == 6 and (rows[~valid] == -1).all()
    np.testing.assert_array_equal(cells[valid], latent[rows[valid]])
