import numpy as np
import pytest
import torch
from torch import nn

from src.approaches.population_transformer.nonlinear_pca import (
    ENCODER_KINDS, ApproximateKernelPCA, AutoencoderEncoder, build_encoder)

N_COMP = 8


# Frozen verbatim copy of AutoencoderEncoder before the layers/noise/lr/dropout options were added.
class _ReferenceAE(ApproximateKernelPCA):
    """Small CPU MLP autoencoder; latent standardized on the training set. Ridge decoder is inherited."""

    def __init__(self, n_landmarks: int, n_components: int, gamma: float, ridge: float, seed: int,
                 epochs: int = 200, hidden: int = 256, batch_size: int = 256):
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
        encoder = nn.Sequential(nn.Linear(dim, self.hidden), nn.GELU(), nn.Linear(self.hidden, self.n_components))
        decoder = nn.Sequential(nn.Linear(self.n_components, self.hidden), nn.GELU(), nn.Linear(self.hidden, dim))
        params = list(encoder.parameters()) + list(decoder.parameters())
        optimizer = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-5)
        tensor = torch.from_numpy(data)
        rng = np.random.RandomState(self.seed)
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch = tensor[torch.from_numpy(order[start:start + self.batch_size])]
                loss = torch.nn.functional.mse_loss(decoder(encoder(batch)), batch)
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



def _data():
    rng = np.random.default_rng(0)
    return rng.standard_normal((600, 64)).astype(np.float32)


def _make(kind):
    enc = build_encoder(kind, 100, N_COMP, 0.01, 1.0, 7)
    if isinstance(enc, AutoencoderEncoder):
        enc.epochs = 5
    return enc


@pytest.mark.parametrize("kind", ENCODER_KINDS)
def test_encoder(kind):
    x = _data()
    z = []
    for _ in range(2):
        enc = _make(kind).fit_embedding(x)
        z.append(enc.transform(x))
    if kind == "umap":
        assert np.allclose(z[0], z[1], atol=1e-5)
    else:
        assert np.array_equal(z[0], z[1])
    assert z[0].shape == (600, N_COMP)
    assert z[0].dtype == np.float32
    assert np.isfinite(z[0]).all()
    enc.fit_decoder([z[0]], [np.maximum(x, 0)])
    out = enc.inverse_transform(z[0])
    assert out.shape == x.shape and out.dtype == np.float32
    assert np.isfinite(out).all() and (out >= 0).all()


def test_nystrom_unchanged():
    x = _data()
    a = build_encoder("nystrom", 100, N_COMP, 0.01, 1.0, 7).fit_embedding(x).transform(x)
    b = ApproximateKernelPCA(100, N_COMP, 0.01, 1.0, 7).fit_embedding(x).transform(x)
    assert np.array_equal(a, b)


def test_unknown_kind():
    with pytest.raises(ValueError):
        build_encoder("nope", 1, 1, 1.0, 1.0, 0)


@pytest.mark.parametrize("kind", ["ica", "fa", "isomap", "umap"])
def test_sklearn_latent_standardized(kind):
    x = _data()
    z = _make(kind).fit_embedding(x).transform(x).astype(np.float64)
    assert np.abs(z.mean(axis=0)).max() < 1e-3
    assert np.abs(z.std(axis=0) - 1.0).max() < 1e-3


def _ae(**kw):
    return AutoencoderEncoder(100, N_COMP, 0.01, 1.0, 7, **kw)


def test_ae_defaults_bit_identical_to_reference():
    x = _data()
    ref = _ReferenceAE(100, N_COMP, 0.01, 1.0, 7, epochs=5).fit_embedding(x).transform(x)
    new = _ae(epochs=5).fit_embedding(x).transform(x)
    explicit = _ae(hidden=256, epochs=5, layers=1, noise=0.0, lr=1e-3, dropout=0.0).fit_embedding(x).transform(x)
    assert np.array_equal(ref, new)
    assert np.array_equal(ref, explicit)


@pytest.mark.parametrize("opts", [{"layers": 2}, {"noise": 0.1}, {"dropout": 0.1}, {"lr": 3e-3}])
def test_ae_options(opts):
    x = _data()
    z = [_ae(epochs=5, **opts).fit_embedding(x).transform(x) for _ in range(2)]
    assert np.array_equal(z[0], z[1])
    assert z[0].shape == (600, N_COMP) and z[0].dtype == np.float32
    assert np.isfinite(z[0]).all()
    assert np.allclose(z[0].mean(0), 0, atol=1e-4) and np.allclose(z[0].std(0), 1, atol=1e-3)
    ref = _ReferenceAE(100, N_COMP, 0.01, 1.0, 7, epochs=5).fit_embedding(x).transform(x)
    assert not np.array_equal(z[0], ref)


def test_build_encoder_options():
    with pytest.raises(ValueError):
        build_encoder("linear", 100, N_COMP, 0.01, 1.0, 7, hidden=64)
    enc = build_encoder("autoencoder", 100, N_COMP, 0.01, 1.0, 7, hidden=64, layers=2)
    assert enc.hidden == 64 and enc.layers == 2
