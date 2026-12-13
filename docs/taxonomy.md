# Taxonomy

GIFTBench keeps distinct concepts separate:

| Field | Meaning |
| --- | --- |
| `source_family` | construction source: `splicing`, `cpmv`, `removal`, `ai_edit`, `fusion`, or `multi_source` |
| `subtype` | family-specific refinement; `attribute` belongs to CPMV |
| `semantic_granularities` | Protocol II membership: `object`, `component`, or `background` |
| `editing_operations` | Protocol III membership: `add`, `remove`, or `replace` |
| `composition_level` | `single`, `fusion`, or `multi_source` |

Fusion and Multi-Source intentionally have no Protocol II semantic labels and no Protocol III operation labels in the release manifest.

