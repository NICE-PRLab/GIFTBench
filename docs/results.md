# GIFTBench results

The machine-readable numerical artifacts are in [`results/`](../results/).
Each CSV has a JSON companion with the same records, source reference, and
export note. The files are exports of existing paper tables and experiment
summaries; no training or inference was rerun during export.

## Primary result files

The `results/main_paper/` directory contains the results intended to accompany
the paper:

- `protocol1_cross_source.csv`: complete Protocol I source transfer matrix;
- `protocol2_cross_semantic.csv`: complete Protocol II semantic transfer matrix;
- `protocol3_cross_operation.csv`: complete Protocol III operation transfer matrix;
- `protocol4_composition.csv`: formal Protocol IV matched Single-to-Fusion and
  Single-to-Multi-Source comparison;
- `external_generalization_f1.csv`: the paper's Table 6 evaluation on twelve
  external datasets without target-domain fine-tuning;
- `cross_dataset_f1.csv`: external/public checkpoints evaluated on GIFTBench
  source, semantic, operation, composition, and aggregate views;
- `robustness_jpeg_f1.csv`: JPEG, resize, and double-JPEG robustness results;
- `robustness_blur_f1.csv`: Gaussian-blur robustness results.

The robustness files are auxiliary analyses rather than a fifth diagnostic
protocol. They preserve all conditions reported in the supplementary material.

The direction of transfer is explicit: `cross_dataset_f1.csv` measures transfer
into GIFTBench, while `external_generalization_f1.csv` measures transfer from
the three benchmark-training protocols to twelve external datasets.

## Detailed analyses

The `results/auxiliary/` directory contains the detailed Protocol IV Fusion and
Multi-Source breakdowns, including grouping by manipulation type, component
count, operation combination, and model. It also contains the cross-dataset
semantic/operation table. Its legacy UniForBench naming is normalized to the
canonical project name, GIFTBench.

## Interpretation policy

F1, IoU, and AUC are reported as per-image averages over the relevant subset.
F1 and IoU use the fixed threshold of 0.5, while AUC uses continuous
probability maps. Retrained results are point estimates from one fixed seed.
The official evaluator includes every released non-empty mask and applies no
additional fewer-than-50-positive-pixels filter.

The results are published numerical records, not baseline code, predictions, or
model weights. Users can evaluate their own predictions with the reference
evaluator described in [`EVALUATION.md`](../EVALUATION.md).
