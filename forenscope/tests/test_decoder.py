import torch

from forenscope.models.decoder import LateLayerScaleDecoder


def _inputs(batch=2, channels=16, depth=4):
    return [torch.randn(batch, channels, 8, 8) for _ in range(depth)], torch.randn(batch, channels)


def test_full_decoder_shapes_and_auxiliary_outputs():
    patches, cls = _inputs()
    decoder = LateLayerScaleDecoder(
        feature_layers=(8, 11, 14, 17), in_channels=16, channels=8, image_size=128
    )
    output = decoder(patches, cls)
    assert output.logits.shape == (2, 1, 128, 128)
    assert set(output.aux) == {19, 37, 74}
    assert set(output.features) == {19, 37, 74}
    assert {key: value.shape[-1] for key, value in output.aux.items()} == {19: 2, 37: 4, 74: 8}
    assert all(value.shape == (2, 4) for value in output.weights.values())


def test_no_cls_decoder_does_not_need_cls_token():
    patches, _ = _inputs()
    decoder = LateLayerScaleDecoder(
        feature_layers=(8, 11, 14, 17), in_channels=16, channels=8, image_size=128, use_cls=False
    )
    output = decoder(patches)
    assert output.logits.shape[-2:] == (128, 128)


def test_exposed_h37_is_post_film_and_pre_fusion():
    patches, cls = _inputs(batch=1)
    decoder = LateLayerScaleDecoder(
        feature_layers=(8, 11, 14, 17), in_channels=16, channels=8, image_size=128
    ).eval()
    with torch.no_grad():
        expected, _ = decoder._mix_scale(37, patches)
        expected = decoder.film37(
            expected, decoder.cond_net(cls), strength=decoder.film37_strength
        )
        output = decoder(patches, cls)
    assert torch.allclose(output.features[37], expected)
