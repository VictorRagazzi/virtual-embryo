import torch

from src.approaches.population_transformer.group_cell_deltas import (
    GroupCellDeltaTransformer, cell_delta_loss, masked_group_distribution_loss)


def model_inputs():
    torch.manual_seed(42)
    model = GroupCellDeltaTransformer(4, 3, 8, 2, 1, 0).eval()
    cells = torch.randn(1, 3, 5, 4)
    valid = torch.tensor([[[True]*5, [True, False, False, False, False], [False]*5]])
    return model, cells, valid, torch.tensor([[.8, .2, 0.]]), torch.arange(3)[None]


def test_zero_initialized_delta_is_identity_and_masks_padding():
    model, cells, valid, prop, ids = model_inputs()
    pred = model(cells, valid, prop, ids)
    torch.testing.assert_close(pred["cells"], cells.masked_fill(~valid[..., None], 0))
    assert not pred["delta"].any()
    torch.testing.assert_close(pred["proportion"].sum(-1), torch.ones(1))


def test_queries_are_equivariant_and_context_is_order_invariant_after_nonzero_delta():
    model, cells, valid, prop, ids = model_inputs()
    torch.nn.init.normal_(model.cell_delta[-1].weight, std=.02)
    queries = torch.randn(1, 3, 7, 4); query_mask = torch.ones(1, 3, 7, dtype=torch.bool)
    original = model(cells, valid, prop, ids, queries, query_mask)
    order = torch.tensor([4, 2, 0, 3, 1]); qo = torch.tensor([6, 2, 1, 0, 5, 4, 3])
    changed = cells.clone().masked_fill(~valid[..., None], 10000.)
    permuted = model(changed[:, :, order], valid[:, :, order], prop, ids, queries[:, :, qo], query_mask[:, :, qo])
    for key in ["cells", "delta"]:
        torch.testing.assert_close(permuted[key], original[key][:, :, qo], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(permuted["proportion"], original["proportion"], atol=2e-6, rtol=1e-5)


def test_distribution_loss_accepts_unequal_sets_without_pairs_and_ignores_padding():
    torch.manual_seed(42)
    left = torch.randn(1, 2, 5, 4, requires_grad=True)
    right = torch.randn(1, 2, 8, 4)
    valid = torch.tensor([[[True]*5, [True, False, False, False, False]]])
    target_valid = torch.tensor([[[True]*8, [True, True, False, False, False, False, False, False]]])
    directions = torch.nn.functional.normalize(torch.randn(8, 4), dim=1)
    q = (torch.arange(16) + .5) / 16
    terms = masked_group_distribution_loss(left, valid, right, target_valid, directions, q)
    order = torch.randperm(8)
    changed = right.masked_fill(~target_valid[..., None], 10000.)
    permuted = masked_group_distribution_loss(left, valid, changed[:, :, order], target_valid[:, :, order], directions, q)
    for key in terms:
        torch.testing.assert_close(terms[key], permuted[key])
    sum(terms.values()).backward()
    assert torch.isfinite(left.grad).all()


def test_empty_distributions_and_singletons_have_finite_training_gradients():
    model, cells, valid, prop, ids = model_inputs()
    target = torch.randn(1, 3, 2, 4)
    target_valid = torch.tensor([[[False, False], [True, False], [True, True]]])
    directions = torch.nn.functional.normalize(torch.randn(8, 4), dim=1)
    q = (torch.arange(16) + .5) / 16
    loss, terms = cell_delta_loss(model(cells, valid, prop, ids), valid, target, target_valid, prop, directions, q)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in terms.values())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
