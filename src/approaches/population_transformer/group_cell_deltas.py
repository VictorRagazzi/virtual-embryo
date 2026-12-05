"""Predict cell-set deformations; compare unordered, unequal-sized populations."""

from __future__ import annotations

import torch
from torch import nn

from src.approaches.population_transformer.group_cell_sets import GroupCellSetTransitionTransformer


class GroupCellDeltaTransformer(GroupCellSetTransitionTransformer):
    """Learn a population-conditioned delta for each observed latent cell.

    Context cells are capped; query cells can include the full source population.
    Anchors are not supervised against individual target cells or lineage labels.
    """

    def __init__(self, latent_dim, groups, model_dim, heads, layers, dropout):
        super().__init__(latent_dim, groups, model_dim, heads, layers, dropout)
        del self.center_delta, self.dispersion
        self.cell_delta = nn.Sequential(nn.Linear(model_dim * 2, model_dim), nn.GELU(),
                                        nn.Linear(model_dim, latent_dim))
        nn.init.zeros_(self.cell_delta[-1].weight)
        nn.init.zeros_(self.cell_delta[-1].bias)

    def forward(self, cells, valid, proportion, group_ids, query_cells=None, query_valid=None):
        batch, groups, count, dim = cells.shape
        flat_valid = valid.reshape(batch * groups, count)
        nonempty = flat_valid.any(-1)
        safe_valid = flat_valid.clone(); safe_valid[~nonempty, 0] = True
        clean = cells.masked_fill(~valid[..., None], 0).reshape(batch * groups, count, dim)
        hidden = self.cell_encoder(self.cell_projection(clean), src_key_padding_mask=~safe_valid)
        pooled, _ = self.pool(self.pool_query.expand(batch * groups, -1, -1), hidden, hidden,
                              key_padding_mask=~safe_valid, need_weights=False)
        pooled = pooled[:, 0].masked_fill(~nonempty[:, None], 0).reshape(batch, groups, -1)
        abundance = torch.stack([proportion, (~valid.any(-1)).to(proportion.dtype)], -1)
        context = self.group_encoder(pooled + self.abundance_projection(abundance) + self.group_embedding(group_ids))
        query_cells = cells if query_cells is None else query_cells
        query_valid = valid if query_valid is None else query_valid
        clean_query = query_cells.masked_fill(~query_valid[..., None], 0)
        query_hidden = self.cell_projection(clean_query)
        context = context[:, :, None].expand(-1, -1, query_cells.shape[2], -1)
        delta = self.cell_delta(torch.cat([query_hidden, context], -1)).masked_fill(~query_valid[..., None], 0)
        future = (clean_query + delta).masked_fill(~query_valid[..., None], 0)
        return {"cells": future, "delta": delta,
                "proportion": torch.softmax(self.proportion(context[:, :, 0]).squeeze(-1), -1)}


def masked_group_distribution_loss(predicted, valid, target, target_valid, directions, quantiles):
    """Equal-group moment + sliced quantile loss with no cell correspondence.

    Quantiles use a shared grid, so unequal source/target cardinalities are valid.
    Groups unoccupied on either side contribute no cell-distribution loss.
    """
    terms = {name: [] for name in ["mean", "dispersion", "sliced_wasserstein"]}
    for batch in range(predicted.shape[0]):
        for group in range(predicted.shape[1]):
            left = predicted[batch, group][valid[batch, group]]
            right = target[batch, group][target_valid[batch, group]]
            if not len(left) or not len(right):
                continue
            terms["mean"].append((left.mean(0) - right.mean(0)).square().mean())
            terms["dispersion"].append((left.std(0, unbiased=False) - right.std(0, unbiased=False)).square().mean())
            lp = torch.quantile(left @ directions.T, quantiles, dim=0)
            rp = torch.quantile(right @ directions.T, quantiles, dim=0)
            terms["sliced_wasserstein"].append((lp - rp).square().mean())
    zero = predicted.sum() * 0
    return {name: torch.stack(values).mean() if values else zero for name, values in terms.items()}


def cell_delta_loss(prediction, valid, target, target_valid, target_proportion,
                    directions, quantiles, delta_weight=.01):
    terms = masked_group_distribution_loss(prediction["cells"], valid, target, target_valid, directions, quantiles)
    terms["proportion"] = (prediction["proportion"] - target_proportion).square().mean()
    denominator = valid.sum().clamp_min(1) * prediction["delta"].shape[-1]
    terms["delta_regularization"] = prediction["delta"].square().sum() / denominator
    total = sum(terms[name] for name in ["mean", "dispersion", "sliced_wasserstein", "proportion"])
    total = total + delta_weight * terms["delta_regularization"]
    return total, terms
