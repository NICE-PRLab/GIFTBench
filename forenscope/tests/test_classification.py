import torch

from forenscope.io import load_cls_head
from forenscope.metrics.classification import (
    aggregate_classification_metrics,
    classification_metrics,
)
from forenscope.models import CLSHead


def test_classification_metrics_perfect_and_reversed():
    perfect = classification_metrics(torch.tensor([0.9, 0.1]), torch.tensor([1, 0]))
    assert perfect["accuracy"] == 1.0
    assert perfect["auc"] == 1.0
    assert perfect["f1"] == 1.0
    reversed_ = classification_metrics(torch.tensor([0.1, 0.9]), torch.tensor([1, 0]))
    assert reversed_["accuracy"] == 0.0
    assert reversed_["auc"] == 0.0
    assert reversed_["f1"] == 0.0


def test_cls_head_output_shape():
    head = CLSHead(1024)
    output = head(torch.randn(3, 1024))
    assert output.shape == (3,)


def test_load_cls_head_roundtrip(tmp_path):
    head = CLSHead(1024).eval()
    path = tmp_path / "encoder.pt"
    torch.save({"cls_head": head.state_dict()}, path)
    restored = CLSHead(1024).eval()
    load_cls_head(path, restored)
    x = torch.randn(2, 1024)
    assert torch.allclose(head(x), restored(x))


def test_aggregate_classification_skips_single_class():
    results = {
        "both": {"accuracy": 0.8, "auc": 0.9, "f1": 0.7, "n_fake": 5, "n_real": 5},
        "fake_only": {"accuracy": 1.0, "auc": float("nan"), "f1": 0.5, "n_fake": 5, "n_real": 0},
    }
    average = aggregate_classification_metrics(results)
    assert average["accuracy"] == 0.8
    assert average["auc"] == 0.9
    assert average["f1"] == 0.7
    assert average["n_datasets"] == 1
