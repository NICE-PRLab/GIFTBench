# Reproducibility checklist

- Record the DINOv2 source revision and the exact adapted encoder checkpoint.
- Record target layers, register-token count, input resolution, and the
  decoder configuration in the run metadata.
- Keep train/validation/OOD manifests outside the package and version their
  checksums.  A manifest row should identify the image, optional mask, label,
  split, and domain.
- Save the decoder checkpoint, optimizer state, EMA state, YAML config, and
  JSONL log together in one run directory.
- Report each OOD domain separately.  An average is useful as a summary but is
  not a substitute for the per-domain numbers.
- Select `live` or `ema` checkpoint weights explicitly; public evaluation
  defaults to EMA and rejects unrecognized parameter mismatches.
- Localization F1/IoU/AUC are computed per manipulated image and then macro
  averaged. Pristine images are summarized separately by predicted area.

The package intentionally does not embed internal dataset paths from the
experiments.  This prevents accidental data leakage and makes the public code
portable.
