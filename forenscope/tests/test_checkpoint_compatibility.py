import torch

from forenscope.io import load_checkpoint
from forenscope.models.decoder import LateLayerScaleDecoder


def test_legacy_ema_checkpoint_is_selected_strictly(tmp_path):
    live = LateLayerScaleDecoder(in_channels=4, channels=8, image_size=32)
    ema = LateLayerScaleDecoder(in_channels=4, channels=8, image_size=32)
    with torch.no_grad():
        ema.mixers["s74"].logits.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    path = tmp_path / "best_ema.pth"
    torch.save({"decoder": live.state_dict(), "ema_decoder": ema.state_dict()}, path)

    restored = LateLayerScaleDecoder(in_channels=4, channels=8, image_size=32)
    load_checkpoint(path, restored, weights="ema", strict=True)
    assert torch.equal(restored.mixers["s74"].logits, ema.mixers["s74"].logits)


def test_equal_mixer_allows_only_mixer_checkpoint_difference(tmp_path):
    learned = LateLayerScaleDecoder(in_channels=4, channels=8, image_size=32)
    path = tmp_path / "learned.pth"
    torch.save({"ema_decoder": learned.state_dict()}, path)
    equal = LateLayerScaleDecoder(in_channels=4, channels=8, image_size=32, mixer="equal")
    load_checkpoint(
        path, equal, weights="ema", strict=True,
        allowed_mismatch_prefixes=("mixers.",),
    )
