import numpy as np
import pytest
import torch

from src.approaches.population_transformer.gene_space_loss import (
    gene_direction_loss, group_pseudobulk_delta, group_weights)


def test_pseudobulk_delta_per_group_and_absent_groups():
    source = np.array([[1, 0], [3, 2], [5, 5]], np.float32)
    target = np.array([[2, 2], [10, 0]], np.float32)
    delta, present = group_pseudobulk_delta(source, np.array([0, 0, 1]), target, np.array([0, 2]), groups=3)
    np.testing.assert_array_equal(present, [True, False, False])
    np.testing.assert_allclose(delta[0], [0, 1])  # mean target [2,2] - mean source [2,1]
    np.testing.assert_array_equal(delta[1:], 0)


def test_group_weights_renormalise_present_groups():
    w = group_weights(np.array([.5, .3, .2]), np.array([True, False, True]))
    np.testing.assert_allclose(w, [.5 / .7, 0, .2 / .7], rtol=1e-6)
    with pytest.raises(ValueError):
        group_weights(np.array([1.0]), np.array([False]))


def case():
    g = torch.Generator().manual_seed(0)
    decoder = torch.randn(4, 50, generator=g)
    source = torch.randn(1, 3, 4, generator=g)
    true_shift = torch.randn(3, 4, generator=g)
    return decoder, source, true_shift, true_shift @ decoder


def test_loss_zero_when_direction_matches_and_scale_invariant():
    decoder, source, shift, target = case()
    weights = torch.full((3,), 1 / 3)
    for scale in (0.1, 1.0, 7.0):
        loss = gene_direction_loss(source + scale * shift, source, decoder, target, weights)
        assert abs(float(loss)) < 1e-5
    opposite = gene_direction_loss(source - shift, source, decoder, target, weights)
    assert abs(float(opposite) - 2) < 1e-5


def test_zero_weight_groups_are_ignored_and_gradient_flows():
    decoder, source, shift, target = case()
    wrong = (source + shift).clone()
    wrong[0, 2] = source[0, 2] - shift[2]  # group 2 points the wrong way
    weights = torch.tensor([.5, .5, 0.])
    assert abs(float(gene_direction_loss(wrong, source, decoder, target, weights))) < 1e-5
    predicted = (source + 0.3 * torch.randn(1, 3, 4)).requires_grad_()
    gene_direction_loss(predicted, source, decoder, target, torch.full((3,), 1 / 3)).backward()
    assert torch.isfinite(predicted.grad).all() and predicted.grad.abs().sum() > 0
