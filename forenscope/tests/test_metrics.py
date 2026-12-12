import pytest
import torch

from forenscope.metrics.localization import aggregate_localization_metrics, binary_auc


def test_auc_assigns_average_rank_to_ties():
    assert binary_auc(torch.tensor([0.5, 0.5]), torch.tensor([0, 1])) == pytest.approx(0.5)
    assert binary_auc(torch.tensor([0.5, 0.5]), torch.tensor([1, 0])) == pytest.approx(0.5)


def test_localization_metrics_are_image_macro_and_separate_real_images():
    scores = torch.tensor([[[[0.9, 0.1]]], [[[0.8, 0.2]]]])
    targets = torch.tensor([[[[1.0, 0.0]]], [[[0.0, 0.0]]]])
    metrics = aggregate_localization_metrics(scores, targets)
    assert metrics["pixel_f1"] == pytest.approx(1.0)
    assert metrics["pixel_iou"] == pytest.approx(1.0)
    assert metrics["real_pred_area"] == pytest.approx(0.5)
    assert metrics["n_fake"] == 1
    assert metrics["n_real"] == 1
