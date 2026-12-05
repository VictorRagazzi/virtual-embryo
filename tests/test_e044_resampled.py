import numpy as np
import torch

from src.approaches.population_transformer.nonlinear_pca import GroupTransitionTransformer
from src.scripts.run_e029_grouped_official import state_loss
from src.scripts.run_e044_resampled_training import (
    Resampler, make_val_set, multi_val_loss, partition_indices, split_pools, state_from_labels, validation_pairs)


def test_zero_init_gives_copy_center_and_default_unchanged():
    torch.manual_seed(0)
    state = torch.randn(1, 6, 2 * 4 + 2); ids = torch.arange(6)[None]
    zero = GroupTransitionTransformer(4, 6, 16, 2, 1, 0.0, zero_init_center=True).eval()
    out = zero(state, ids)
    assert torch.equal(out["latent_mean"], state[..., 1:5])
    assert float(zero.center_delta.weight.abs().sum()) == 0 and float(zero.center_delta.bias.abs().sum()) == 0
    torch.manual_seed(1)
    default = GroupTransitionTransformer(4, 6, 16, 2, 1, 0.0)
    assert float(default.center_delta.weight.abs().sum()) > 0


def test_zero_init_keeps_other_parameters_identical():
    torch.manual_seed(5); a = GroupTransitionTransformer(4, 6, 16, 2, 1, 0.0)
    torch.manual_seed(5); b = GroupTransitionTransformer(4, 6, 16, 2, 1, 0.0, zero_init_center=True)
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
        if not na.startswith("center_delta"):
            assert torch.equal(pa, pb), na


def test_split_pools_disjoint_and_partition_matches_rng():
    pools = split_pools(5000, (100, 20, 300), 42, 400, 7)
    assert not set(pools["val"]) & set(pools["train"])
    assert not set(pools["val"]) & set(pools["local_test"]) and not set(pools["train"]) & set(pools["local_test"])
    assert not set(pools["val"]) & (set(pools["old_train"]) | set(pools["old_val"]))
    assert len(pools["val"]) == 400 and len(pools["train"]) + 400 + 300 == 5000
    assert set(pools["old_train"]) <= set(pools["train"])
    assert np.array_equal(partition_indices(5000, (100, 20, 300), 42)[0], pools["old_train"])


def test_resampler_draws_from_train_pool_only_and_is_deterministic():
    pools = split_pools(5000, (100, 20, 300), 42, 400, 7)
    a, b = Resampler(3, pools["train"], pools["train"], 64), Resampler(3, pools["train"], pools["train"], 64)
    c = Resampler(4, pools["train"], pools["train"], 64)
    d1, d2, d3 = a.draw(), b.draw(), c.draw()
    assert np.array_equal(d1[0], d2[0]) and np.array_equal(d1[1], d2[1]) and not np.array_equal(d1[0], d3[0])
    assert not np.array_equal(d1[0], a.draw()[0])  # fresh each epoch
    for draw in (d1, d3):
        for rows in draw:
            assert len(set(rows)) == 64 and set(rows) <= set(pools["train"])
            assert not set(rows) & (set(pools["val"]) | set(pools["local_test"]))


def test_multi_subsample_validation_deterministic():
    rng = np.random.default_rng(0)
    lat = rng.normal(size=(600, 4)).astype(np.float32); lab = rng.integers(0, 6, 600)
    val = np.arange(300, 600)
    p1, p2 = validation_pairs(val, val, 5, 64, 9), validation_pairs(val, val, 5, 64, 9)
    assert all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(p1, p2))
    torch.manual_seed(0)
    model = GroupTransitionTransformer(4, 6, 16, 2, 1, 0.5, zero_init_center=True)
    ids = torch.arange(6)[None]
    vs = make_val_set(p1, lat, lab, lat, lab, "cpu", 6)
    a, b = multi_val_loss(model, vs, ids), multi_val_loss(model, vs, ids)  # dropout off in eval
    assert a == b and np.isfinite(a)
    other = make_val_set(validation_pairs(val, val, 5, 64, 10), lat, lab, lat, lab, "cpu", 6)
    assert multi_val_loss(model, other, ids) != a


def test_state_from_labels_matches_group_state():
    from sklearn.cluster import MiniBatchKMeans
    from src.scripts.run_e029_grouped_official import group_state
    rng = np.random.default_rng(1); lat = rng.normal(size=(300, 4)).astype(np.float32)
    km = MiniBatchKMeans(6, random_state=0, n_init=2).fit(lat)
    s1, f1, labels = group_state(lat, km); s2, f2 = state_from_labels(lat, labels, 6)
    assert np.array_equal(f1, f2) and all(np.array_equal(s1[k], s2[k]) for k in s1)
