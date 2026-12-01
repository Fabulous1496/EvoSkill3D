# Evaluation contract

GT `rsi-gt-1.1` uses `numeric-six-1.2` (`configs/evaluator.release-six-v1.2.json`, identical in the wheel). Older GT protocols require historical code tags. One global bounding-box-center translation is removed. Rotation, scale and individual object alignment are not fitted.

The public `scores.json` and RSI feedback contain exactly six scalar values in `metrics`:

| Field | Meaning | Direction |
|---|---|---|
| `surface_f1` | Area-weighted surface precision/recall harmonic mean at 1% of the GT bounding-box diagonal D | Higher |
| `normalized_chamfer` | Sum of the two directional mean Euclidean surface distances, divided by D (CD-L1; no additional factor 1/2) | Lower |
| `detail_score` | sqrt(E × C): independent global sharp-edge F1@1% and multiscale curvature similarity | Higher |
| `scale_error` | Arithmetic mean of absolute relative XYZ bounding-box extent errors over nondegenerate reference axes | Lower |
| `uni3d` | Frozen point-feature cosine similarity | Higher |
| `dinov2` | Arithmetic mean of paired fixed-view image-feature cosine similarities | Higher |

Relative structure is excluded from this protocol. Default scoring does not run entity matching.

The only public attempt states are `computed` and `fail`. Low geometry scores and missing curvature correspondences are ordinary measured quality, not `partial` failures. A requested encoder failure produces `fail`. Missing/inapplicable values are null, not zero. `scores.diagnostics.json` retains internal component/region/scale measurements and errors; those are not extra published metrics or Actor feedback. Default encoders are Uni3D and DINOv2; SigLIP scoring is not supported.

Aggregation returns means over finite applicable values, valid/applicable counts and all attempted counts, plus computed/fail totals and measured time. Failed attempts remain in the denominator of valid rates. Do not drop failed attempts or mix protocols. There is no overall total score. Generation tokens and time are recorded separately by the controller.

Mesh NPZ inputs contain `vertices` (N×3 meters) and integer `faces` (M×3). The model creates a standalone Blender 5 scene at frame 1 with visible finite mesh geometry and built-in/procedural materials; instances must be realizable. The harness controls saving, cameras, lighting and rendering. The supported reference lighting schemas are `lights: [...]` and `key_light: {...}`; normalization does not rewrite the recorded camera manifest. Trusted `rsi-export` is not a sandbox; use the controller's isolated extraction service for untrusted submissions.

Default evaluation includes curvature and both encoders. `--semantics` with no values and `--skip-curvature` are diagnostic modes only, and produce nulls for disabled metrics. Use a fresh output path. GT values/masks, reference images, family splits and thresholds are unchanged. See [curvature formulas and local support](metrics.md).

Auxiliary feedback `auxiliary_metrics.local_surface_f1` is the GT-area-weighted mean of regional F1 at each region’s 1% tolerance. It reuses existing regional results. The release reporting command also derives Local-Detail from finite regional Detail and positive GT area weights, renormalizing over valid regions and retaining zero scores. These two local metrics supplement the six canonical scalar fields. Frozen tests do not call per-task Evolver or append training experiences.

Evolver also receives `regional_feedback`: stable task-local region IDs, GT area weights, surface F1, edge F1, curvature score and sqrt(E_r*C_r). Rows include normalized regional AABB center/bounds, relative to the whole GT box center and diagonal in Blender XYZ. The versioned feedback contract is `six-regional-spatial-2`; no raw mesh, absolute GT dimensions or semantic labels are exposed. All six main metrics remain visible to Evolver. Global detail is computed independently, not as a mean of regional detail.

The [release README](../README.md) and [RSI protocol](rsi.md) specify experiment commands, unrestricted memory learning and the frozen Acquire/Transfer/Composition masks.

When GT has no valid curvature anchors at every scale and Edge F1 is available, global and regional Detail use their edge scores. Missing prediction correspondences or skipped curvature do not trigger fallback. This policy is numeric-six-1.2; do not silently mix it with 1.1.
