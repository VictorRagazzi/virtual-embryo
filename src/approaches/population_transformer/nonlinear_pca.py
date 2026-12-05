"""Approximate nonlinear PCA and population-level temporal models for E027."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.kernel_approximation import Nystroem
from sklearn.decomposition import PCA, FactorAnalysis, FastICA
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestNeighbors
from torch import nn


class ApproximateKernelPCA:
    """RBF kernel PCA approximated by Nyström features, with a linear pre-image."""

    def __init__(self, n_landmarks: int, n_components: int, gamma: float, ridge: float, seed: int,
                 kernel: str = "rbf"):
        self.kernel = Nystroem(kernel=kernel, gamma=gamma, n_components=n_landmarks, random_state=seed)
        self.pca = PCA(n_components=n_components, random_state=seed)
        self.ridge = float(ridge)
        self.decoder_: np.ndarray | None = None

    def fit_embedding(self, expression: np.ndarray) -> "ApproximateKernelPCA":
        features = self.kernel.fit_transform(np.asarray(expression, dtype=np.float32))
        self.pca.fit(features)
        return self

    def transform(self, expression: np.ndarray) -> np.ndarray:
        return self.pca.transform(self.kernel.transform(np.asarray(expression, dtype=np.float32))).astype(np.float32)

    def fit_decoder(self, latent_blocks: list[np.ndarray], expression_blocks: list[np.ndarray]) -> None:
        dim = latent_blocks[0].shape[1]
        gram = np.zeros((dim + 1, dim + 1), dtype=np.float64)
        cross = np.zeros((dim + 1, expression_blocks[0].shape[1]), dtype=np.float64)
        for latent, expression in zip(latent_blocks, expression_blocks, strict=True):
            design = np.column_stack([latent, np.ones(len(latent), dtype=np.float32)]).astype(np.float64)
            gram += design.T @ design
            cross += design.T @ np.asarray(expression, dtype=np.float64)
        gram.flat[:: dim + 2] += self.ridge
        gram[-1, -1] -= self.ridge
        self.decoder_ = np.linalg.solve(gram, cross).astype(np.float32)

    def inverse_transform(self, latent: np.ndarray) -> np.ndarray:
        if self.decoder_ is None:
            raise RuntimeError("fit_decoder must be called first")
        design = np.column_stack([latent, np.ones(len(latent), dtype=np.float32)])
        return np.maximum(design @ self.decoder_, 0).astype(np.float32)


class LinearPCAEncoder(ApproximateKernelPCA):
    """E061: plain linear PCA on the normalized input (no Nyström/RBF); decoder shared with the base class."""

    def __init__(self, n_landmarks: int, n_components: int, gamma: float, ridge: float, seed: int):
        self.pca = PCA(n_components=n_components, random_state=seed)
        self.ridge = float(ridge)
        self.decoder_: np.ndarray | None = None

    def fit_embedding(self, expression: np.ndarray) -> "LinearPCAEncoder":
        self.pca.fit(np.asarray(expression, dtype=np.float32))
        return self

    def transform(self, expression: np.ndarray) -> np.ndarray:
        return self.pca.transform(np.asarray(expression, dtype=np.float32)).astype(np.float32)


class NystromLaplacianEncoder(ApproximateKernelPCA):
    """Nystrom approximation of the Laplacian kernel followed by PCA."""

    def __init__(self, n_landmarks: int, n_components: int, gamma: float, ridge: float, seed: int):
        super().__init__(n_landmarks, n_components, gamma, ridge, seed, kernel="laplacian")


class _SklearnEncoder(ApproximateKernelPCA):
    """Encoder wrapping a single sklearn-style reducer with fit/transform."""

    def __init__(self, reducer, ridge: float):
        self.reducer = reducer
        self.ridge = float(ridge)
        self.decoder_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def _raw_transform(self, expression: np.ndarray) -> np.ndarray:
        return np.asarray(self.reducer.transform(np.asarray(expression, dtype=np.float32)))

    def fit_embedding(self, expression: np.ndarray):
        expression = np.asarray(expression, dtype=np.float32)
        self.reducer.fit(expression)
        z = self._raw_transform(expression).astype(np.float64)
        self.mean_ = z.mean(axis=0)
        self.std_ = z.std(axis=0) + 1e-8
        return self

    def transform(self, expression: np.ndarray) -> np.ndarray:
        raw = self._raw_transform(expression).astype(np.float64)
        return ((raw - self.mean_) / self.std_).astype(np.float32)


class ICAEncoder(_SklearnEncoder):
    def __init__(self, n_landmarks: int, n_components: int, gamma: float, ridge: float, seed: int):
        super().__init__(FastICA(n_components=n_components, random_state=seed, whiten="unit-variance",
                                 max_iter=1000), ridge)


class FactorAnalysisEncoder(_SklearnEncoder):
    def __init__(self, n_landmarks: int, n_components: int, gamma: float, ridge: float, seed: int):
        super().__init__(FactorAnalysis(n_components=n_components, random_state=seed), ridge)


class IsomapEncoder(_SklearnEncoder):
    def __init__(self, n_landmarks: int, n_components: int, gamma: float, ridge: float, seed: int):
        super().__init__(Isomap(n_neighbors=15, n_components=n_components,
                                eigen_solver="dense"),  # ARPACK uses a random v0 (non-deterministic)
                         ridge)


class UMAPEncoder(_SklearnEncoder):
    """UMAP; random_state makes it single-threaded and deterministic (intended)."""

    def __init__(self, n_landmarks: int, n_components: int, gamma: float, ridge: float, seed: int):
        import umap  # lazy import

        super().__init__(umap.UMAP(n_components=n_components, n_neighbors=15, min_dist=0.1,
                                   random_state=seed), ridge)


class AutoencoderEncoder(ApproximateKernelPCA):
    """Small CPU MLP autoencoder; latent standardized on the training set. Ridge decoder is inherited."""

    def __init__(self, n_landmarks: int, n_components: int, gamma: float, ridge: float, seed: int,
                 epochs: int = 200, hidden: int = 256, batch_size: int = 256,
                 layers: int = 1, noise: float = 0.0, lr: float = 1e-3, dropout: float = 0.0):
        self.layers = int(layers)
        self.noise = float(noise)
        self.lr = float(lr)
        self.dropout = float(dropout)
        self.n_components = int(n_components)
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.hidden = int(hidden)
        self.batch_size = int(batch_size)
        self.ridge = float(ridge)
        self.decoder_: np.ndarray | None = None
        self.net_: nn.Module | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit_embedding(self, expression: np.ndarray) -> "AutoencoderEncoder":
        data = np.asarray(expression, dtype=np.float32)
        n, dim = data.shape
        torch.manual_seed(self.seed)
        widths = [max(self.hidden // (2 ** i), 1) for i in range(self.layers)]
        enc_layers: list[nn.Module] = []
        previous = dim
        for width in widths:
            enc_layers += [nn.Linear(previous, width), nn.GELU()]
            if self.dropout > 0:
                enc_layers.append(nn.Dropout(self.dropout))
            previous = width
        enc_layers.append(nn.Linear(previous, self.n_components))
        encoder = nn.Sequential(*enc_layers)
        dec_layers: list[nn.Module] = []
        previous = self.n_components
        for width in reversed(widths):
            dec_layers += [nn.Linear(previous, width), nn.GELU()]
            previous = width
        dec_layers.append(nn.Linear(previous, dim))
        decoder = nn.Sequential(*dec_layers)
        params = list(encoder.parameters()) + list(decoder.parameters())
        optimizer = torch.optim.Adam(params, lr=self.lr, weight_decay=1e-5)
        tensor = torch.from_numpy(data)
        rng = np.random.RandomState(self.seed)
        noise_gen = torch.Generator().manual_seed(self.seed) if self.noise > 0 else None
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch = tensor[torch.from_numpy(order[start:start + self.batch_size])]
                inputs = batch if noise_gen is None else batch + self.noise * torch.randn(
                    batch.shape, generator=noise_gen, dtype=batch.dtype)
                loss = torch.nn.functional.mse_loss(decoder(encoder(inputs)), batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        encoder.eval()
        self.net_ = encoder
        with torch.no_grad():
            latent = encoder(tensor).numpy().astype(np.float64)
        self.mean_ = latent.mean(0)
        self.std_ = latent.std(0) + 1e-8
        return self

    def transform(self, expression: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            latent = self.net_(torch.from_numpy(np.asarray(expression, dtype=np.float32))).numpy().astype(np.float64)
        return ((latent - self.mean_) / self.std_).astype(np.float32)


_ENCODER_CLASSES = {
    "nystrom": ApproximateKernelPCA,
    "linear": LinearPCAEncoder,
    "ica": ICAEncoder,
    "fa": FactorAnalysisEncoder,
    "nystrom_laplacian": NystromLaplacianEncoder,
    "isomap": IsomapEncoder,
    "umap": UMAPEncoder,
    "autoencoder": AutoencoderEncoder,
}
ENCODER_KINDS = tuple(_ENCODER_CLASSES)


def build_encoder(kind: str, n_landmarks: int, n_components: int, gamma: float, ridge: float, seed: int,
                  **options) -> ApproximateKernelPCA:
    if kind not in _ENCODER_CLASSES:
        raise ValueError(f"unknown encoder kind: {kind!r}")
    if options and kind != "autoencoder":
        raise ValueError(f"options {sorted(options)} are only supported by the autoencoder encoder, not {kind!r}")
    return _ENCODER_CLASSES[kind](n_landmarks, n_components, gamma, ridge, seed, **options)


def decode_variants(model: ApproximateKernelPCA, predicted: np.ndarray, source_latent: np.ndarray,
                    source_expression: np.ndarray) -> dict[str, np.ndarray]:
    """Decode directly, add an empirical PCA residual, or copy the nearest cell."""
    nearest = NearestNeighbors(n_neighbors=1).fit(source_latent).kneighbors(predicted, return_distance=False).ravel()
    raw = model.inverse_transform(predicted)
    source_raw = model.inverse_transform(source_latent[nearest])
    residual = np.maximum(raw + source_expression[nearest] - source_raw, 0).astype(np.float32)
    return {"decoder_raw": raw, "decoder_residual": residual,
            "nearest_neighbor": source_expression[nearest].astype(np.float32, copy=True)}


def decode_zero_weighted_change(model, predicted, source_latent, source_expression,
                                source_groups, group_support, beta, return_anchor_zero=False, change_gate=None,
                                group_hook=None, self_anchor=False):
    """Apply full decoded change on expressed entries and shrink new activations.

    E053: with `return_anchor_zero=True` returns (output, anchor == 0); default unchanged.
    E084: `change_gate(anchor, change) -> change` edits the decoded change before it is applied (None = unchanged).
    E092: `group_hook(anchor, change, groups) -> (change, allow|None)` (None = unchanged).
    E106: self_anchor=True usa a própria célula sorteada como âncora (sem vizinho mais próximo).
    """
    if self_anchor:
        if len(predicted) != len(source_latent):
            raise ValueError("self_anchor requires len(predicted) == len(source_latent)")
        nearest = np.arange(len(predicted))
    else:
        nearest = NearestNeighbors(n_neighbors=1).fit(source_latent).kneighbors(predicted, return_distance=False).ravel()
    anchor = np.asarray(source_expression[nearest], dtype=np.float32)
    change = model.inverse_transform(predicted) - model.inverse_transform(source_latent[nearest])
    if change_gate is not None: change = change_gate(anchor, change)
    allow = None
    if group_hook is not None:  # E092: pesos por grupo × gene; `allow` = (célula, gene) que pode ligar a partir de zero
        change, allow = group_hook(anchor, change, np.asarray(source_groups, dtype=np.int64)[nearest])
    output = np.maximum(anchor + change, 0)
    zero = anchor == 0
    supported = group_support[np.asarray(source_groups, dtype=np.int64)[nearest]]
    activation = np.float32(beta) * np.maximum(change, 0)
    output[zero] = np.where(supported[zero], activation[zero], 0)
    if allow is not None:
        m = zero & allow; output[m] = np.maximum(change[m], 0)
    if return_anchor_zero:
        return output.astype(np.float32), zero
    return output.astype(np.float32)


def decode_three_class(model, predicted, source_latent, source_expression, source_groups, group_support, beta,
                       selected, W=None, nonhvg_zero_mode="beta", nonhvg_expressed_mode="decoder"):
    """E049: per-entry classes (selected / non-selected zero anchor / non-selected expressed anchor).

    Defaults reproduce `decode_zero_weighted_change` exactly.
    """
    if nonhvg_zero_mode not in ("beta", "copy") or nonhvg_expressed_mode not in ("decoder", "copy", "correlation"):
        raise ValueError("invalid non-HVG mode")
    if nonhvg_expressed_mode == "correlation" and W is None:
        raise ValueError("correlation mode requires W")
    nearest = NearestNeighbors(n_neighbors=1).fit(source_latent).kneighbors(predicted, return_distance=False).ravel()
    anchor = np.asarray(source_expression[nearest], dtype=np.float32)
    change = model.inverse_transform(predicted) - model.inverse_transform(source_latent[nearest])
    output = np.maximum(anchor + change, 0)
    zero = anchor == 0
    supported = group_support[np.asarray(source_groups, dtype=np.int64)[nearest]]
    activation = np.float32(beta) * np.maximum(change, 0)
    output[zero] = np.where(supported[zero], activation[zero], 0)
    del activation, supported, change
    selected = np.asarray(selected, dtype=np.int64)
    other = np.ones(anchor.shape[1], dtype=bool)
    other[selected] = False
    if nonhvg_zero_mode == "copy":
        output[zero & other[None, :]] = 0
    if nonhvg_expressed_mode != "decoder":
        expressed = ~zero & other[None, :]
        if nonhvg_expressed_mode == "copy":
            output[expressed] = anchor[expressed]
        else:
            delta_sel = output[:, selected] - anchor[:, selected]
            cols = np.flatnonzero(other)
            for start in range(0, len(cols), 4096):
                block = cols[start:start + 4096]
                value = np.maximum(anchor[:, block] + delta_sel @ W[:, block], 0)
                mask = expressed[:, block]
                sub = output[:, block]
                sub[mask] = value[mask]
                output[:, block] = sub
    return output.astype(np.float32)


class CellSetTransformer(nn.Module):
    """Predict a future population from individual cells without cell pairing."""

    def __init__(self, latent_dim: int, model_dim: int, heads: int, layers: int, dropout: float):
        super().__init__()
        self.projection = nn.Linear(latent_dim + 1, model_dim)
        layer = nn.TransformerEncoderLayer(model_dim, heads, model_dim * 2, dropout,
                                           batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.delta = nn.Linear(model_dim, latent_dim)

    def forward(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        minus_two = torch.full((*first.shape[:-1], 1), -2.0, device=first.device)
        minus_one = torch.full((*second.shape[:-1], 1), -1.0, device=second.device)
        values = torch.cat([torch.cat([minus_two, first], -1), torch.cat([minus_one, second], -1)], 1)
        hidden = self.encoder(self.projection(values))[:, -second.shape[1]:]
        return second + self.delta(hidden)


class GroupSummaryTransformer(nn.Module):
    """Baseline that consumes proportion, mean and dispersion per K-means group."""

    def __init__(self, latent_dim: int, model_dim: int, heads: int, layers: int, dropout: float):
        super().__init__()
        self.latent_dim = latent_dim
        self.projection = nn.Linear(2 * latent_dim + 2, model_dim)
        layer = nn.TransformerEncoderLayer(model_dim, heads, model_dim * 2, dropout,
                                           batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.delta = nn.Linear(model_dim, latent_dim)

    def forward(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        minus_two = torch.full((*first.shape[:-1], 1), -2.0, device=first.device)
        minus_one = torch.full((*second.shape[:-1], 1), -1.0, device=second.device)
        values = torch.cat([torch.cat([minus_two, first], -1), torch.cat([minus_one, second], -1)], 1)
        hidden = self.encoder(self.projection(values))[:, -second.shape[1]:]
        return second[..., 1:1 + self.latent_dim] + self.delta(hidden)


class SingleStageCellTransformer(nn.Module):
    """Transform one unpaired source population into a target population."""

    def __init__(self, latent_dim: int, model_dim: int, heads: int, layers: int, dropout: float):
        super().__init__()
        self.projection = nn.Linear(latent_dim, model_dim)
        layer = nn.TransformerEncoderLayer(model_dim, heads, model_dim * 2, dropout,
                                           batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.delta = nn.Linear(model_dim, latent_dim)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        return source + self.delta(self.encoder(self.projection(source)))


class GroupTransitionTransformer(nn.Module):
    """Map one shared K-means population state to the next state."""

    def __init__(self, latent_dim: int, groups: int, model_dim: int, heads: int, layers: int, dropout: float,
                 zero_init_center: bool = False):
        super().__init__()
        self.groups = groups
        self.projection = nn.Linear(2 * latent_dim + 2, model_dim)
        self.group_embedding = nn.Embedding(groups, model_dim)
        layer = nn.TransformerEncoderLayer(model_dim, heads, model_dim * 2, dropout,
                                           batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.proportion = nn.Linear(model_dim, 1)
        self.center_delta = nn.Linear(model_dim, latent_dim)
        self.dispersion = nn.Linear(model_dim, latent_dim)
        if zero_init_center:  # E044 (opt-in): every seed starts at "predicted center = input center"
            nn.init.zeros_(self.center_delta.weight)
            nn.init.zeros_(self.center_delta.bias)

    def forward(self, state: torch.Tensor, group_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.encoder(self.projection(state) + self.group_embedding(group_ids))
        center = state[..., 1:1 + self.center_delta.out_features]
        return {"proportion": torch.softmax(self.proportion(hidden).squeeze(-1), dim=-1),
                "latent_mean": center + self.center_delta(hidden),
                "latent_dispersion": torch.nn.functional.softplus(self.dispersion(hidden))}


class ConditionedGroupTransitionTransformer(GroupTransitionTransformer):
    """E125: GroupTransitionTransformer com embedding de condição somado a todos os tokens."""

    def __init__(self, latent_dim: int, groups: int, model_dim: int, heads: int, layers: int, dropout: float,
                 n_conditions: int, zero_init_center: bool = False):
        super().__init__(latent_dim, groups, model_dim, heads, layers, dropout, zero_init_center)
        self.condition_embedding = nn.Embedding(n_conditions, model_dim)

    def forward(self, state: torch.Tensor, group_ids: torch.Tensor,
                condition_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.encoder(self.projection(state) + self.group_embedding(group_ids)
                              + self.condition_embedding(condition_ids)[:, None, :])
        center = state[..., 1:1 + self.center_delta.out_features]
        return {"proportion": torch.softmax(self.proportion(hidden).squeeze(-1), dim=-1),
                "latent_mean": center + self.center_delta(hidden),
                "latent_dispersion": torch.nn.functional.softplus(self.dispersion(hidden))}


class SpatialGroupTransitionTransformer(nn.Module):
    """Map one shared K-means population state (latent + canonical 3D spatial) to the next state."""

    def __init__(self, latent_dim: int, groups: int, model_dim: int, heads: int, layers: int, dropout: float,
                 spatial_dim: int = 3, zero_init_center: bool = False):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.groups = int(groups)
        self.spatial_dim = int(spatial_dim)
        self.projection = nn.Linear(2 * self.latent_dim + 2 + 2 * self.spatial_dim, model_dim)
        self.group_embedding = nn.Embedding(groups, model_dim)
        layer = nn.TransformerEncoderLayer(model_dim, heads, model_dim * 2, dropout,
                                           batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.proportion = nn.Linear(model_dim, 1)
        self.center_delta = nn.Linear(model_dim, self.latent_dim)
        self.dispersion = nn.Linear(model_dim, self.latent_dim)
        self.spatial_center_delta = nn.Linear(model_dim, self.spatial_dim)
        self.spatial_dispersion = nn.Linear(model_dim, self.spatial_dim)
        if zero_init_center:
            nn.init.zeros_(self.center_delta.weight)
            nn.init.zeros_(self.center_delta.bias)
            nn.init.zeros_(self.spatial_center_delta.weight)
            nn.init.zeros_(self.spatial_center_delta.bias)

    def forward(self, state: torch.Tensor, group_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.encoder(self.projection(state) + self.group_embedding(group_ids))
        center = state[..., 1:1 + self.latent_dim]
        sp_offset = 2 * self.latent_dim + 2
        spatial_center = state[..., sp_offset:sp_offset + self.spatial_dim]
        return {
            "proportion": torch.softmax(self.proportion(hidden).squeeze(-1), dim=-1),
            "latent_mean": center + self.center_delta(hidden),
            "latent_dispersion": torch.nn.functional.softplus(self.dispersion(hidden)),
            "spatial_center": spatial_center + self.spatial_center_delta(hidden),
            "spatial_dispersion": torch.nn.functional.softplus(self.spatial_dispersion(hidden)),
        }


def distribution_loss(prediction: torch.Tensor, target: torch.Tensor, projections: torch.Tensor) -> torch.Tensor:
    """Permutation-invariant mean, dispersion and sliced-Wasserstein loss."""
    moment = (prediction.mean(1) - target.mean(1)).square().mean()
    moment = moment + (prediction.std(1) - target.std(1)).square().mean()
    pred_projection = torch.sort(prediction @ projections.T, dim=1).values
    target_projection = torch.sort(target @ projections.T, dim=1).values
    return moment + (pred_projection - target_projection).square().mean()


def grouped_latent(latent: np.ndarray, clusterer: MiniBatchKMeans) -> tuple[np.ndarray, np.ndarray]:
    labels = clusterer.predict(latent)
    centers = np.zeros_like(clusterer.cluster_centers_, dtype=np.float32)
    for group in range(len(centers)):
        members = latent[labels == group]
        centers[group] = members.mean(0) if len(members) else clusterer.cluster_centers_[group]
    return centers, labels
