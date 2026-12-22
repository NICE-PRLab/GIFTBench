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

## Testing / evaluation

### 1. Prepare DINOv2 and the released weights

Clone a local DINOv2 hub and point `backbone.hub_path` at it:

```bash
git clone https://github.com/facebookresearch/dinov2
```

Download the released ForenScope weights (see the model repository) and set:

- encoder (`best_cls.pth` for GIFTBench, `final_cls.pth` for Protocol-MVSS)
  -> `backbone.checkpoint`
- decoder (`best.pth` for GIFTBench, `best_val.pth` for Protocol-MVSS)
  -> `--checkpoint`

### 2. Build a manifest

Each line of a `.jsonl` manifest describes one image:

```json
{"image": "/abs/path/img.png", "mask": "/abs/path/mask.png", "label": 1, "split": "test", "domain": "COVERAGE"}
```

`mask` may be `null` for pristine images. `--manifests` takes a JSON object
mapping dataset names to manifest paths:

```json
{"COVERAGE": "/path/to/COVERAGE.jsonl", "casia_v1": "/path/to/casia_v1.jsonl"}
```

### 3. Localization evaluation

```bash
cd forenscope
python -m pip install -e .
python scripts/evaluate_ood.py \
  --config configs/forenscope_static.yaml \
  --manifests manifests.json \
  --checkpoint /path/to/decoder.pth \
  --strategy full --weights ema --device cuda \
  --output results.json
```

- GIFTBench-trained ForenScope: `--weights ema`; expected Avg. F1 `0.6712` /
  IoU `0.5767` on the nine external IFL datasets (direct output).
- Protocol-MVSS ForenScope: use the CASIAv2-adapted encoder and
  `--weights live`; expected Avg. F1 `0.4782` / IoU `0.3822`.
- `--policy direct` is the default; `--policy prototype_correction` is optional.

Images are resized to 1036x1036 with bicubic interpolation and masks with
nearest-neighbour; the localization threshold is 0.5. F1/IoU/AUC are computed
per manipulated image and macro-averaged; pristine images are reported
separately as `real_pred_area`.

### 4. Image-level classification evaluation

The classification branch is the frozen `CLSHead` stored in the encoder
checkpoint (`cls_head`). Evaluate it with the same manifests:

```bash
python scripts/evaluate_classification.py \
  --config configs/forenscope_static.yaml \
  --manifests manifests.json \
  --checkpoint /path/to/encoder_checkpoint.pth \
  --device cuda \
  --output classification.json
```

The output contains per-dataset accuracy/AUC/F1 and an average over datasets
that contain both real and manipulated images:

- GIFTBench-trained ForenScope: Avg. AUC `0.935` / F1 `0.871` (8 datasets).
- Protocol-MVSS ForenScope: Avg. AUC `0.727` / F1 `0.655` (8 datasets).

### 5. Notes and tests

- `batch_size: 8` at 1036x1036 needs about 27 GB of GPU memory without
  xFormers; use 4 or 2 on smaller GPUs.
- Unit tests: `python -m pytest -q` (CPU only).
