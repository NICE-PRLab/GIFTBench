# GIFTBench metric policy

The official evaluator computes metrics independently for each image and then
takes the arithmetic mean across the requested evaluation subset.

- F1 and IoU use the probability map threshold `0.5`.
- AUC uses the continuous probability map.
- Every released non-empty mask is evaluated; the default is
  `min_positive_pixels=0`.
- The 12 all-zero masks identified during release preparation were excluded
  from the media package before evaluation.
- Retrained paper results are point estimates from one fixed random seed.

The evaluator keeps `--min-positive-pixels` as an optional command-line switch
for diagnostic experiments, but changing it does not reproduce the official
GIFTBench protocol.
