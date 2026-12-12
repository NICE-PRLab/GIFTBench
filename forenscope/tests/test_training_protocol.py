import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from forenscope.backbones.protocols import FeatureBatch
from forenscope.config import DecoderConfig, TrainConfig
from forenscope.engine import DecoderTrainer
from forenscope.models.decoder import DecoderOutput


class _EpochDataset(Dataset):
    def __init__(self):
        self.epochs = []

    def set_epoch(self, epoch):
        self.epochs.append(epoch)

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return {
            "image": torch.ones(1, 2, 2),
            "mask": torch.ones(1, 2, 2),
            "label": torch.tensor(1),
        }


class _Encoder(nn.Module):
    def forward(self, images):
        return FeatureBatch((images,), images.mean((2, 3)), (0,))


class _Decoder(nn.Module):
    feature_layers = (0,)

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, patches, cls_token):
        logits = patches[0][:, :1] * 0.0 + self.bias
        return DecoderOutput(logits, {}, {}, {})


def test_epoch_manifest_is_advanced_each_epoch(tmp_path):
    dataset = _EpochDataset()
    decoder = _Decoder()
    trainer = DecoderTrainer(
        _Encoder(), decoder, torch.optim.SGD(decoder.parameters(), lr=0.1),
        DecoderConfig(image_size=2, feature_layers=(0,), channels=1, aux_weights={}),
        TrainConfig(epochs=2, amp=False, output_dir=str(tmp_path)), device="cpu",
    )
    list(trainer.fit(DataLoader(dataset, batch_size=1)))
    assert dataset.epochs == [0, 1]
