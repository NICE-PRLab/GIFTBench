from forenscope.config import DecoderConfig
from forenscope.strategies import REGISTRY


def test_dynamic_mixer_strategies_are_registered():
    names = {spec.name for spec in REGISTRY.specs()}
    assert {"full", "no_cls", "h37_only", "f17_multiscale", "equal_mixer", "dynamic_mixer"} <= names


def test_equal_mixer_strategy_is_marked_inference_only():
    assert REGISTRY.get("equal_mixer").inference_only is True


def test_f17_strategy_constructs_with_one_feature_layer():
    config = DecoderConfig(image_size=128, channels=8)
    model = REGISTRY.build("f17_multiscale", config, in_channels=16)
    assert len(model.feature_layers) == 1
