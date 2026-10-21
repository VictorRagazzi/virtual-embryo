import numpy as np

from src.approaches.population_transformer.state_ensemble import ensemble_states


def make(seed, groups=6, dim=4):
    rng = np.random.default_rng(seed)
    p = rng.random(groups).astype(np.float32); p /= p.sum()
    return {"proportion": p, "latent_mean": rng.normal(size=(groups, dim)).astype(np.float32),
            "latent_dispersion": rng.random((groups, dim)).astype(np.float32)}


def test_single_checkpoint_is_identity():
    s = make(0)
    e = ensemble_states([s])
    for key in s:
        assert np.array_equal(e[key], s[key]) and e[key].dtype == np.float32


def test_proportions_sum_to_one_and_means_are_arithmetic():
    states = [make(i) for i in range(5)]
    e = ensemble_states(states)
    assert abs(float(e["proportion"].sum()) - 1) < 1e-6
    np.testing.assert_allclose(e["latent_mean"], np.mean([s["latent_mean"] for s in states], 0), rtol=1e-6)
    np.testing.assert_allclose(e["latent_dispersion"], np.mean([s["latent_dispersion"] for s in states], 0), rtol=1e-6)


def test_deterministic_and_order_invariant():
    states = [make(i) for i in range(4)]
    a, b = ensemble_states(states), ensemble_states(states[::-1])
    c = ensemble_states(states)
    for key in a:
        assert np.array_equal(a[key], c[key])
        np.testing.assert_allclose(a[key], b[key], rtol=1e-6)


def test_duplicate_states_give_same_state():
    s = make(3)
    e = ensemble_states([s, s, s])
    for key in s:
        np.testing.assert_allclose(e[key], s[key], rtol=1e-6)
