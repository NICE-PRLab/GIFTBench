# Troubleshooting

## The verifier reports missing media

Use the directory containing `images/` and `masks/` as `--data-root`; do not pass the `metadata/` directory itself.

## The evaluator reports a shape mismatch

By default, prediction dimensions must equal the released mask dimensions. Use `--resize bilinear` for a continuous probability map or `--resize nearest` for a binary map only when that transformation is part of the method being evaluated; resizing is never implicit.

## The evaluator reports missing or extra IDs

Prediction files must contain exactly one row for every ID in the selected split file. Check for duplicate IDs and for predictions generated from a different protocol.

## A mask is rejected as non-binary

Released masks contain only `0` and `255`. Do not threshold or reinterpret them inside the verifier; inspect the package version and checksum first.

