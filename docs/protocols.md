# Protocols

All protocol files contain sorted `sample_id` arrays. Resolve labels and paths through the manifest.

## Protocol I — Cross-Source

Training subsets are Splicing, CPMV, Removal, and AI-Edit. Test subsets are source-specific files. CPMV includes the Attribute subtype.

## Protocol II — Cross-Semantic

Training and test subsets are Object, Component, and Background. These labels describe the semantic granularity of the edited target and are not source families.

## Protocol III — Cross-Operation

Training and test subsets are Add, Remove, and Replace. `remove` is an editing operation and must not be conflated with the `removal` source family.

## Protocol IV — Cross-Composition

Fusion and Multi-Source are evaluated as composition subsets. The primary Multi-Source target is the union of all visible component masks. Component metadata is auxiliary.

## Equalized variants

`protocol2_equalized/` and `protocol3_equalized/` are separate training variants. They are not merged into the default protocol directories.

