# ForenScope

ForenScope is a modular image-manipulation localization model built around
frozen DINOv2 patch features. This repository contains the reference
implementation released with GIFTBench.

## What is implemented

The public method is the final static ForenScope model:

- a frozen DINOv2 ViT-L/14-reg encoder, optionally loaded with an adapted
  checkpoint;
- an optional preceding `CLSHead` adaptation stage whose encoder checkpoint is
  then frozen for localization;
- patch features from blocks F8/F11/F14/F17 (zero-based DINO block indices);
- three late feature scales H74/H37/H19;
- a trainable, static, scale-specific LayerMixer at each scale;
- the bounded CLS-FiLM conditioning branch at H19 and H37;
- the multi-scale convolutional decoder with auxiliary outputs;
- decoder-only optimization with BCE + Dice and optional EMA.

The decoder is exposed through a small strategy registry
(`forenscope.strategies.REGISTRY`); inference policies are kept separate from
the model definition, so test-time refinement cannot silently change the
trained network.

## Layout

```text
forenscope/
├── configs/                 # portable YAML examples; paths are placeholders
├── docs/                    # method and reproducibility notes
├── scripts/                 # thin train/evaluate entry points
├── src/forenscope/
│   ├── backbones/           # encoder protocols, DINOv2, optional LoRA
│   ├── data/                # manifest-driven datasets
│   ├── engine/              # losses, EMA, training and evaluation loops
│   ├── io/                  # checkpoint and JSONL logging helpers
│   ├── metrics/             # localization and classification metrics
│   ├── models/decoder/      # blocks, mixers, and the late decoder
│   └── strategies/          # registry and inference policies
└── tests/                   # CPU smoke tests for the modular components
```

## Install

```bash
cd forenscope
python -m pip install -e .
python -m forenscope.cli list-strategies
```

The package has no hard-coded dataset, checkpoint, or lab-machine path.
Provide those paths through a YAML config or through your own encoder/data
adapter.  The sample configs intentionally use `/path/to/...` placeholders.

## Minimal model construction

```python
from forenscope.config import DecoderConfig
from forenscope.strategies import REGISTRY

cfg = DecoderConfig()
decoder = REGISTRY.build("full", cfg)

# patch_features is [F8, F11, F14, F17], each [B, 1024, 74, 74]
# cls_token is [B, 1024]
out = decoder(patch_features, cls_token)
print(out.logits.shape, out.weights.keys())
```

## Training configuration

Set `backbone.hub_path` to the local DINOv2 hub and `backbone.checkpoint` to
the ADE-adapted encoder checkpoint. The sample config already declares the
required rank-4, alpha-8 LoRA structure over blocks 8--23; do not remove those
fields when loading the adapter-only checkpoint. Point
`data.train_manifest`/`data.val_manifest` at JSONL manifests. A manifest row
has the portable form:

```json
{"image": "images/a.png", "mask": "masks/a.png", "label": 1, "split": "train", "domain": "source"}
```

The library does not assume that ADE, CASIAv2, CASIAv1, or any other dataset
is installed. Dataset-specific path expansion belongs in a manifest generator
outside the package.

To produce an adapted checkpoint with the public implementation, configure the
CLS dataset and (if using LoRA) `backbone.lora_rank`/`lora_blocks`, then run
`python scripts/train_cls.py`. Point the localization config at the resulting
`best_cls.pt`; the decoder trainer will freeze it.

The training entry point supports ordinary single-GPU execution and PyTorch
DDP. For example:

```bash
torchrun --standalone --nproc_per_node=3 scripts/train.py \
  --config configs/forenscope_static.yaml
```

See [`docs/method.md`](docs/method.md) and
[`docs/reproducibility.md`](docs/reproducibility.md) for the architecture and
the reproducibility checklist.

## Evaluation

For nine-domain OOD evaluation, pass a JSON object mapping each domain name to
its manifest to `scripts/evaluate_ood.py`. The output is one metric object per
domain; no domain is silently folded into an average.

Evaluation defaults to EMA weights and strict checkpoint loading. Use
`--weights live` only when the live decoder is explicitly required. The
reported F1/IoU/AUC values are per-image metrics macro-averaged over manipulated
images; pristine images are reported separately as `real_pred_area`.
