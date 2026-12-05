"""Permutation-invariant encoding of observed cells within shared groups."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def sample_group_cells(latent, labels, groups: int, cells_per_group: int, seed: int):
    """Sample without replacement; padded slots are masked, never repeated cells."""
    latent = np.asarray(latent, dtype=np.float32)
    labels = np.asarray(labels)
    if cells_per_group < 1 or latent.ndim != 2 or len(labels) != len(latent):
        raise ValueError("Invalid cell set dimensions")
    if ((labels < 0) | (labels >= groups)).any():
        raise ValueError("Group labels outside vocabulary")
    rng = np.random.default_rng(seed)
    cells = np.zeros((groups, cells_per_group, latent.shape[1]), dtype=np.float32)
    valid = np.zeros((groups, cells_per_group), dtype=bool)
    rows = np.full((groups, cells_per_group), -1, dtype=np.int64)
    for group in range(groups):
        members = np.flatnonzero(labels == group)
        if len(members) > cells_per_group:
            members = np.sort(rng.choice(members, cells_per_group, replace=False))
        cells[group, :len(members)] = latent[members]
        valid[group, :len(members)] = True
        rows[group, :len(members)] = members
    return cells, valid, rows


class GroupCellSetTransitionTransformer(nn.Module):
    """Attend within groups, pool learned tokens, then predict population summaries.

    No cell position encoding or cell-level targets are used. Full observed group
    centers supply only the existing residual output path; dispersion is not input.
    """

    def __init__(self, latent_dim: int, groups: int, model_dim: int, heads: int,
                 layers: int, dropout: float):
        super().__init__()
        self.cell_projection = nn.Linear(latent_dim, model_dim)
        cell_layer = nn.TransformerEncoderLayer(model_dim, heads, model_dim * 2,
            dropout, batch_first=True, activation="gelu", norm_first=True)
        self.cell_encoder = nn.TransformerEncoder(cell_layer, 1, enable_nested_tensor=False)
        self.pool_query = nn.Parameter(torch.randn(1, 1, model_dim) * .02)
        self.pool = nn.MultiheadAttention(model_dim, heads, dropout=dropout, batch_first=True)
        self.abundance_projection = nn.Linear(2, model_dim)
        self.group_embedding = nn.Embedding(groups, model_dim)
        group_layer = nn.TransformerEncoderLayer(model_dim, heads, model_dim * 2,
            dropout, batch_first=True, activation="gelu", norm_first=True)
        self.group_encoder = nn.TransformerEncoder(group_layer, layers, enable_nested_tensor=False)
        self.proportion = nn.Linear(model_dim, 1)
        self.center_delta = nn.Linear(model_dim, latent_dim)
        self.dispersion = nn.Linear(model_dim, latent_dim)

    def forward(self, cells: torch.Tensor, valid: torch.Tensor, proportion: torch.Tensor,
                source_center: torch.Tensor, group_ids: torch.Tensor):
        batch, groups, count, dim = cells.shape
        flat_valid = valid.reshape(batch * groups, count)
        nonempty = flat_valid.any(-1)
        safe_valid = flat_valid.clone()
        safe_valid[~nonempty, 0] = True  # Empty groups need one dummy key to avoid NaN attention.
        clean = cells.masked_fill(~valid[..., None], 0).reshape(batch * groups, count, dim)
        hidden = self.cell_encoder(self.cell_projection(clean), src_key_padding_mask=~safe_valid)
        pooled, _ = self.pool(self.pool_query.expand(batch * groups, -1, -1), hidden, hidden,
                              key_padding_mask=~safe_valid, need_weights=False)
        pooled = pooled[:, 0].masked_fill(~nonempty[:, None], 0).reshape(batch, groups, -1)
        abundance = torch.stack([proportion, (~valid.any(-1)).to(proportion.dtype)], -1)
        tokens = pooled + self.abundance_projection(abundance) + self.group_embedding(group_ids)
        hidden = self.group_encoder(tokens)
        return {"proportion": torch.softmax(self.proportion(hidden).squeeze(-1), -1),
                "latent_mean": source_center + self.center_delta(hidden),
                "latent_dispersion": torch.nn.functional.softplus(self.dispersion(hidden))}
