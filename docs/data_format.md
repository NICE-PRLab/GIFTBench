# Data format

The manifest is JSONL with one record per released fake-image/mask pair. `sample_id` is globally unique and is the only identifier stored in split files.

Required paths are relative to the data root:

```text
images/<source_family>/<sample_id>.jpg
masks/<source_family>/<sample_id>.png
```

The image and mask have the same width and height. Masks are single-channel `uint8` PNGs with exactly `0` and `255`; convert them to `{0,1}` before metric computation. `mask_positive_pixels` and `mask_positive_ratio` describe the final released mask.

`pristine_id` identifies the ADE20K-derived source used for split leakage checks. The pristine image itself is not included in the data package.

Optional fields may be `null` when construction metadata is unavailable. In particular, Multi-Source component provenance is available for 10,000 of 10,002 retained records.

