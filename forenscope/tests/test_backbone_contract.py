import torch
from torch import nn

from forenscope.backbones import DinoV2FeatureEncoder, inject_dinov2_lora


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(3, 3)
        self.proj = nn.Linear(3, 3)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _Attention()

    def forward(self, value):
        return value


class _FakeDino(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(), _Block()])
        self.norm = nn.Identity()

    def prepare_tokens_with_masks(self, images, masks=None):
        # CLS, two registers, and four patch tokens: 2x2 patch grid.
        batch = images.shape[0]
        return torch.arange(batch * 7 * 3, dtype=torch.float32).reshape(batch, 7, 3)


def test_corrected_register_layout_is_removed_before_reshape():
    encoder = DinoV2FeatureEncoder(_FakeDino(), target_layers=(0, 1), register_tokens=2, freeze=True)
    batch = encoder(torch.zeros(1, 3, 4, 4))
    assert batch.patches[0].shape == (1, 3, 2, 2)
    # Position 0 is CLS, positions 1/2 are registers, so patch sequence starts at 3.
    assert torch.equal(batch.patches[0][0, :, 0, 0], torch.tensor([9.0, 10.0, 11.0]))
    assert torch.equal(batch.cls[0], torch.tensor([0.0, 1.0, 2.0]))


def test_dinov2_lora_injection_uses_checkpoint_names():
    encoder = DinoV2FeatureEncoder(_FakeDino(), target_layers=(0,), register_tokens=2, freeze=False)
    assert inject_dinov2_lora(encoder, rank=2, alpha=4.0, blocks=(1,)) == 2
    names = {name for name, _ in encoder.named_parameters()}
    assert any(name.endswith("attn.qkv.lora_A") for name in names)
    assert any(name.endswith("attn.proj.lora_B") for name in names)
