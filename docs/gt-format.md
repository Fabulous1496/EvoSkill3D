# GT format: rsi-gt-1.1

A task contains `public/instruction.txt`, `public/cameras.json`, RGB under `public/previews/`, and evaluator-only `private/gt.json` plus `private/gt.npz`.

JSON top-level fields are `schema_version`, `unit`, `coordinate_frame`, `protocol`, `geometry`, `entities`, and `features`. Values specify meters/Blender world coordinates, numerical sampling/curvature parameters, reference diagonal, entity count and relationship applicability, and fixed encoder/view correspondence. Build history, reviewer records, machine paths and validation digests are absent.

The NPZ has 24 arrays:

| Purpose | Arrays |
|---|---|
| Mesh | `vertices_m`, `triangles` |
| Surface | `sample_xyz`, `sample_normal`, `sample_weight` |
| Regions | `sample_region`, `region_tree`, `region_leaf_nodes`, `face_region`, `fragment_face`, `fragment_barycentric`, `fragment_region` |
| Sharp detail | `sharp_edges`, `sharp_lengths_m` |
| Curvature | `curvature_sample_indices`, `curvature_radii_m`, `curvature_values`, `curvature_valid` |
| Entities | `face_entity`, `entity_centroids_m`, `relation_pairs` |
| Semantics | `feature_uni3d`, `feature_siglip2`, `feature_dinov2` |

Curvature masks identify numerically usable values; invalid entries may contain NaN. Runtime structural validation is implemented in `evoskill3d.gt.release.validate`. For K confirmed entities, reference relationship pairs number K(K−1)/2. `not_applicable_single_entity` and `unavailable_reference_entities` are distinct from applicable but unsuccessfully matched predictions.

Camera poses and intrinsic matrices correspond to each retained RGB image. Semantic references are cached per fixed encoder revision and ordered camera ID. Different model revisions or view ordering must not reuse the same features.

The analytic test fixtures create synthetic references with placeholder features solely for geometry tests; they are not additional benchmark GT or semantic results.

## Current dataset revision: v1.1-lite

The [dataset release](https://huggingface.co/datasets/Fabulous1496/EvoSkill3D-Bench) uses a family-disjoint 100/900 training/test split. Its GT schema remains `rsi-gt-1.1`; this code selects `numeric-six-1.2`. Dataset revisions, task partitions and evaluator protocols are separate. Do not merge scores across evaluator protocols.

GT 1.1 stores the curvature algorithm and support-sampling settings in `protocol`. Values and valid masks are cached once; one million support points are regenerated temporarily when fitting a prediction. Fitting radii are 0.5%, 1%, 2% of the global GT diagonal and are separate from F1 distance thresholds.

981 assets use 4096 stored curvature anchors. The remaining 19 have `curvature_anchor_profile="fixed-subset-2048-v1"` and `curvature_anchor_count=2048`; the stored `curvature_sample_indices` select the anchors. Values have shape `(anchors, 3, 2)` (H, K), and masks `(anchors, 3)`. Readers must use actual stored indices, not assume 4096. The profile preserves the original mesh, fit radii/gates and million-point support budget. No support cloud or build/validation receipts are included in GT.

Seven references have no eligible curvature anchors; curvature and combined detail are N/A for them. This differs from a prediction missing correspondences to eligible GT anchors, which contributes zero to curvature similarity. The original mesh remains available for surface, edge and other applicable measurements.

Entity/relation and SigLIP arrays remain in the unchanged v1.1-lite input schema for data compatibility; the current six-metric evaluator does not score them. Removing these arrays would require a separate dataset/schema revision.
