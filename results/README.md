# GIFTBench result artifacts

The CSV and JSON files in this directory are machine-readable exports of the
current paper tables and analysis summaries. They restructure existing results;
they do not rerun training or inference.

## Main-paper and supplementary artifacts

The `main_paper/` directory contains the primary result files:

| File | Contents | Records |
| --- | --- | ---: |
| `protocol1_cross_source.csv` | Protocol I, 4 source groups × 4 test groups × 5 models; F1/AUC/IoU | 80 |
| `protocol2_cross_semantic.csv` | Protocol II, 3 semantic groups × 3 test groups × 5 models; F1/AUC/IoU | 45 |
| `protocol3_cross_operation.csv` | Protocol III, 3 operation groups × 3 test groups × 5 models; F1/AUC/IoU | 45 |
| `protocol4_composition.csv` | Formal Protocol IV Single→Fusion/Multi-Source comparison; F1/IoU | 20 |
| `external_generalization_f1.csv` | Paper Table 6, twelve-dataset external generalization without target-domain fine-tuning; F1 | 154 |
| `cross_dataset_f1.csv` | External/public checkpoints evaluated on GIFTBench source, semantic, operation, composition, and aggregate views (transfer into GIFTBench) | 252 |
| `robustness_jpeg_f1.csv` | Complete JPEG, resize, and double-JPEG table across three complexity levels | 135 |
| `robustness_blur_f1.csv` | Complete Gaussian-blur table across three complexity levels | 60 |

Robustness is an auxiliary analysis, not a fifth diagnostic protocol. The
export uses all conditions reported in the supplementary material, including
JPEG Q95/Q85/Q75/Q65/Q50/Q30, blur σ=3/5/9/15, resize, and double JPEG.

The two cross-domain artifacts have opposite directions:
`cross_dataset_f1.csv` evaluates externally trained checkpoints on GIFTBench,
whereas `external_generalization_f1.csv` evaluates benchmark-trained models on
twelve external datasets.

## Auxiliary artifacts

The `auxiliary/` directory preserves detailed Protocol IV analyses:

- `protocol4_fusion_by_type.csv`: Fusion effects by Splicing, CPMV, Removal,
  and overall aggregate;
- `protocol4_multi_by_type.csv`: Multi-Source effects by manipulation type;
- `protocol4_multi_by_k.csv`: Multi-Source effects grouped by the number of
  concurrent components;
- `protocol4_multi_by_combo.csv`: Multi-Source effects by operation combination;
- `protocol4_multi_by_extra_count.csv`: the same analysis grouped by extra
  operation count;
- `protocol4_operation_vs_single.csv`: per-model operation-vs-single summaries;
- `cross_dataset_semantic_operation.csv`: cross-dataset semantic/operation
  results, with the legacy UniForBench name normalized to GIFTBench.

Each CSV has a JSON companion containing the same records, a source reference,
and an export note. `RESULTS_INDEX.json` lists all artifacts and the common
reporting policy.

Run `python tools/validate_result_exports.py` from the repository root to
check all CSV/JSON pairs, expected record counts, the result index, and key
Protocol IV and external-generalization values.

## Reporting policy

Results use per-image averaging. F1 and IoU use the paper's fixed threshold of
0.5; AUC uses continuous prediction maps. Retrained results are point estimates
from one fixed seed. The official evaluator includes every released non-empty
mask and applies no additional fewer-than-50-positive-pixels filter.

The result files do not contain predictions or model weights. They are the
published numerical record; users can use the separate evaluator to score new
predictions.
