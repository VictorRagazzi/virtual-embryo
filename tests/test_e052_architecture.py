import torch

from src.approaches.population_transformer.nonlinear_pca import GroupTransitionTransformer
from src.scripts.run_e052_small_architectures import ARCHS, SMALL, parameters
from src.scripts import run_e029_grouped_official as e029, run_e031_selective_activation as e031


def test_archs_valid_and_smaller():
    base = parameters(SMALL)
    for name, (dim, heads, layers) in ARCHS.items():
        assert dim % heads == 0, name
        assert parameters((dim, heads, layers)) <= base, name
    assert all(parameters(a) < base for n, a in ARCHS.items() if n != "d64_h4_l1")


def test_forward_shape_smallest():
    model = GroupTransitionTransformer(32, 32, *ARCHS["d16_h2_l1"], 0.05).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 32, 66), torch.arange(32)[None])
    assert out["latent_mean"].shape == (1, 32, 32)


def test_scripts_expose_option():
    for module in (e029, e031):
        assert "--small-architecture" in open(module.__file__).read()
