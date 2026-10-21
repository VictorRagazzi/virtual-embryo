"""E045: direction loss on group-center deltas measured in the 32,285-gene space.

The latent state loss treats every PCA coordinate equally, although the scorer works on genes.
Here the predicted center shift is mapped through the linear decoder (pre-ReLU) and compared
with the observed per-group pseudobulk shift of the real expression, without any cell pairing.
"""

from __future__ import annotations

import numpy as np
import torch


def group_pseudobulk_delta(source_expression: np.ndarray, source_labels: np.ndarray,
                           target_expression: np.ndarray, target_labels: np.ndarray,
                           groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-group mean expression of the target stage minus that of the source stage.

    Groups are the shared K-means ids; a group absent in either stage gets a zero row and
    ``present=False``. Returns ``(delta [groups, genes] float32, present [groups] bool)``.
    """
    genes = source_expression.shape[1]
    if target_expression.shape[1] != genes:
        raise ValueError("Gene dimension mismatch")
    means = []
    for expression, labels in ((source_expression, source_labels), (target_expression, target_labels)):
        labels = np.asarray(labels, dtype=np.int64)
        total = np.zeros((groups, genes), np.float64)
        np.add.at(total, labels, np.asarray(expression, np.float64))
        counts = np.bincount(labels, minlength=groups)
        means.append((total / np.maximum(counts, 1)[:, None], counts > 0))
    present = means[0][1] & means[1][1]
    delta = np.where(present[:, None], means[1][0] - means[0][0], 0)
    return delta.astype(np.float32), present


def group_weights(target_proportion: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Target-stage proportions restricted to groups present in both stages, renormalised."""
    weights = np.where(present, np.asarray(target_proportion, np.float64), 0)
    if weights.sum() <= 0:
        raise ValueError("No group present in both stages")
    return (weights / weights.sum()).astype(np.float32)


def gene_direction_loss(predicted_mean: torch.Tensor, input_mean: torch.Tensor, decoder_weight: torch.Tensor,
                        target_delta: torch.Tensor, weights: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Weighted mean over groups of ``1 - cos(Δz_k W, Δg_k)``.

    ``predicted_mean``/``input_mean``: [..., groups, latent]; ``decoder_weight``: [latent, genes]
    (decoder rows without the intercept, which cancels in a delta); ``target_delta``: [groups, genes];
    ``weights``: [groups], zero for groups excluded from the loss.
    """
    predicted_delta = (predicted_mean - input_mean) @ decoder_weight
    cosine = torch.nn.functional.cosine_similarity(predicted_delta, target_delta.expand_as(predicted_delta),
                                                   dim=-1, eps=eps)
    return ((1 - cosine) * weights).sum(-1).mean()
