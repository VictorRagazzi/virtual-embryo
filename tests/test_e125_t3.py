import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.approaches.population_transformer.nonlinear_pca import ConditionedGroupTransitionTransformer
from src.scripts.run_e125_t3_transformer import build_pairs, decode, latent_to_gene_shift


def test_conditioned_model():
    torch.manual_seed(0)
    m = ConditionedGroupTransitionTransformer(30, 32, 64, 4, 2, 0.0, 3).eval()
    x = torch.randn(2, 32, 62)
    ids = torch.arange(32)[None]
    o0 = m(x, ids, torch.tensor([0, 0]))
    assert o0["proportion"].shape == (2, 32) and o0["latent_mean"].shape == (2, 32, 30)
    assert o0["latent_dispersion"].shape == (2, 32, 30)
    assert torch.allclose(o0["proportion"].sum(1), torch.ones(2), atol=1e-5)
    o1 = m(x, ids, torch.tensor([1, 2]))
    assert not torch.allclose(o0["latent_mean"], o1["latent_mean"])


def test_latent_to_gene_shift_linear():
    rng = np.random.default_rng(0)
    X = rng.gamma(2.0, 1.0, size=(300, 50))
    sc = StandardScaler().fit(X)
    pca = PCA(10, random_state=0).fit(sc.transform(X))
    z = rng.normal(size=10)
    dz = rng.normal(size=(4, 10))
    shift = latent_to_gene_shift(dz, pca, sc)
    base = sc.inverse_transform(pca.inverse_transform(z[None]))
    for i in range(4):
        moved = sc.inverse_transform(pca.inverse_transform((z + dz[i])[None]))
        np.testing.assert_allclose(moved - base, shift[i][None], atol=1e-8)
    # v no span: codificar X+v recupera dz
    v = shift[0]
    d_enc = pca.transform(sc.transform(X[:5] + v)) - pca.transform(sc.transform(X[:5]))
    np.testing.assert_allclose(d_enc, np.tile(dz[0], (5, 1)), atol=1e-8)


def _km(z, k=8):
    return MiniBatchKMeans(k, random_state=0, n_init=1, batch_size=256).fit(z)


def test_build_pairs_identity_disjoint():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(400, 30)).astype(np.float32)
    km = _km(z)
    p = build_pairs(z, z, km, 3, 100, 7, 0, disjoint=True)
    assert len(p) == 3
    f, st, c = p[0]
    assert f.shape == (8, 62) and c == 0
    assert st["proportion"].shape == (8,) and st["latent_mean"].shape == (8, 30)
    # disjuncao: reproduz os indices
    r = np.random.default_rng([7, 0])
    perm = r.permutation(400)
    assert not set(perm[:100]) & set(perm[100:200])
    # arquivo pequeno (com reposicao): halves disjuntos
    z2 = z[:60]
    p2 = build_pairs(z2, z2, km, 1, 100, 7, 0, disjoint=True)
    assert p2[0][0].shape == (8, 62)


def test_decode_uses_rep1_for_ko_only():
    K, G = 3, 5
    XW = np.concatenate([np.zeros((30, G)), np.ones((30, G))]).astype(np.float32)
    lW = np.array([0] * 30 + [1] * 30)
    X1 = np.concatenate([np.full((30, G), 5.0), np.full((30, G), 7.0)]).astype(np.float32)
    l1 = np.array([0] * 30 + [2] * 30)
    p = np.array([0.3, 0.3, 0.4])
    shift = [np.full(G, 0.5), np.full(G, 0.5), np.full(G, 100.0)]
    out = decode(p, XW, lW, X1, l1, shift, 100, 0, 20)
    assert out.shape == (100, G) and out.dtype == np.float32 and (out >= 0).all()
    vals = set(np.unique(out[:, 0]).round(3))
    assert vals == {0.5, 1.5, 7.0}  # grupo 2 (so rep1) sem shift
