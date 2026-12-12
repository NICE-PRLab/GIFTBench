import torch

from forenscope.models.decoder.mixer import DynamicLayerMixer, EqualLayerMixer, StaticLayerMixer


def test_static_mixer_is_global_and_normalized():
    features = tuple(torch.randn(2, 4, 3, 3) for _ in range(4))
    mixer = StaticLayerMixer(4)
    mixed, weights = mixer(features)
    assert mixed.shape == (2, 4, 3, 3)
    assert weights.shape == (2, 4)
    assert torch.allclose(weights[0], weights[1])
    assert torch.allclose(weights.sum(dim=1), torch.ones(2))


def test_equal_mixer_has_exact_uniform_weights():
    features = tuple(torch.ones(1, 2, 2, 2) * index for index in range(4))
    mixer = EqualLayerMixer(4)
    mixed, weights = mixer(features)
    assert torch.allclose(weights, torch.full((1, 4), 0.25))
    assert torch.allclose(mixed, torch.full_like(mixed, 1.5))


def test_dynamic_mixer_returns_per_image_weights():
    features = tuple(torch.randn(3, 4, 3, 3) for _ in range(4))
    mixer = DynamicLayerMixer(channels=4, num_layers=4)
    _, weights = mixer(features)
    assert weights.shape == (3, 4)
    assert torch.allclose(weights.sum(dim=1), torch.ones(3))
