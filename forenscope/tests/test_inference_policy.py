import torch

from forenscope.strategies import AuxiliaryBlendPolicy, PrototypeBank, PrototypeCorrectionPolicy


def test_spatial_prototype_policy_uses_h37_features():
    logits = torch.zeros(2, 1, 8, 8)
    features = {37: torch.randn(2, 4, 2, 2)}
    policy = PrototypeCorrectionPolicy(
        PrototypeBank(torch.ones(4), -torch.ones(4)), alpha=0.2
    )
    corrected = policy(logits, features=features)
    assert corrected.shape == logits.shape
    assert not torch.equal(corrected, logits)


def test_auxiliary_policy_blends_at_final_resolution():
    logits = torch.ones(1, 1, 8, 8)
    aux = {37: torch.zeros(1, 1, 2, 2)}
    corrected = AuxiliaryBlendPolicy(scale=37, alpha=0.25)(logits, aux=aux)
    assert torch.allclose(corrected, torch.full_like(logits, 0.75))
