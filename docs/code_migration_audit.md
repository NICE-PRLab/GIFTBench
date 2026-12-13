# Code migration audit

This audit covers the code currently kept under the submission directory. It is retained for project records only; construction-code migration is not required for the current public release.

## Safe first candidates

These files have a relatively narrow public role and can be cleaned into standalone tools:

- `visualization/plot_mask_ratio_distribution.py`
- `visualization/visualize_results.py`
- `dataset_generation/cpmv/generate.py`
- `dataset_generation/removal/generate.py`
- `dataset_generation/splicing/`

They still need command-line path arguments, documented input/output schemas, dependency versions, and removal of legacy local-directory assumptions.

## Refactor required before publication

- `dataset_generation/ai_edit/generate/*.py` contains placeholder or machine-specific paths and hard-coded GPU visibility settings.
- `dataset_generation/ai_edit/mask/*.py` uses placeholder paths, local annotation layouts, and model-specific dependencies.
- `vlm/*.py` and `dataset_generation/ai_edit/instruct/*.py` assume local model servers/checkpoints and set environment variables at import time.
- `quality/filter_evaluate/*.py` depends on model weights and local directory layouts that are not distributed with the dataset.

For these files, the public version should expose a configuration/CLI layer and a dry-run example. It should not include checkpoints, private prompts, service credentials, or paths from the original workstation.

## Files to exclude from the public tree

- Python bytecode under `__pycache__/`;
- copied submission papers such as `latest_version.tex`;
- temporary outputs, logs, caches, and experiment-specific result folders;
- any file containing a private local path or unverified third-party asset.

## Current findings

- Several scripts set `CUDA_VISIBLE_DEVICES` to fixed machine-specific values.
- Several scripts use `./create_dataset/...` relative paths rather than arguments.
- The inspected scripts do not contain an obvious API secret, but local model-service endpoints and placeholder keys still need configuration cleanup.
- The prepared fake images, masks, manifest, split files, and evaluator do not require rerunning this construction code.

The current release should therefore omit this unfinished construction pipeline. The repository already supports data verification and evaluation without exposing it. A later release may publish selected construction scripts if the authors decide that this is useful.
