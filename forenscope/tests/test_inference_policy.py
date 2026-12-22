import torch
import torch.nn.functional as F

from forenscope.strategies import (
    AuxiliaryBlendPolicy,
    PrototypeBank,
    PrototypeCorrectionPolicy,
    TrimPrototypePolicy,
    build_inference_policy,
)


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


def test_trim_prototype_policy_matches_per_image_rule():
    torch.manual_seed(0)
    logits = torch.randn(1, 1, 4, 4)
    feature = torch.randn(1, 8, 2, 2)
    policy = build_inference_policy("prototype_trim", feature_scale=37)
    assert isinstance(policy, TrimPrototypePolicy)
    corrected = policy(logits, features={37: feature})

    normalized = F.normalize(feature, p=2, dim=1)
    tokens = normalized.flatten(2).transpose(1, 2)
    q = torch.sigmoid(
        F.interpolate(logits, size=(2, 2), mode="bilinear", align_corners=False)
    ).flatten(1)
    w_pos = F.relu(q - 0.7)
    w_neg = F.relu(0.3 - q)
    if w_pos.sum() <= 1e-6:
        w_pos = q
    if w_neg.sum() <= 1e-6:
        w_neg = 1.0 - q
    pos = F.normalize((tokens * w_pos.unsqueeze(-1)).sum(1), p=2, dim=1).unsqueeze(-1)
    neg = F.normalize((tokens * w_neg.unsqueeze(-1)).sum(1), p=2, dim=1).unsqueeze(-1)
    margin = ((tokens @ pos).squeeze(-1) - (tokens @ neg).squeeze(-1)).reshape(1, 1, 2, 2)
    margin = F.interpolate(margin, size=(4, 4), mode="bilinear", align_corners=False)
    expected = logits + 8.0 * margin
    assert corrected.shape == logits.shape
    assert torch.allclose(corrected, expected)
