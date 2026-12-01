# Frozen metric protocol: numeric-six-1.2

GT 1.1 selects `configs/evaluator.release-six-v1.2.json`; its wheel copy is identical. The six metrics and reporting requirements are in [evaluation.md](evaluation.md). The score formulas and thresholds remain fixed; numeric-six-1.2 retains bounded prediction-side support recovery and adds the GT-inapplicable-curvature edge fallback.

## Independent edge and curvature, then combined detail

E is global sharp-edge F1 at 1% of the GT bounding-box diagonal. Curvature is evaluated separately at the stored GT anchors, using radii h = 0.5%, 1%, 2% of that same global diagonal. H is mean curvature and K is Gaussian curvature. At each paired-valid anchor:

```text
eH = h * abs(abs(H_prediction) - abs(H_GT))
eK = h^2 * abs(K_prediction - K_GT)
q  = 1 / (1 + eH + sqrt(eK))
C_scale = sum(paired_valid_weight * q) / sum(all_GT_eligible_weight)
C = equal mean of C_scale over GT-applicable scales
Detail = sqrt(E * C)
```

Weights are the GT surface-sample area weights at the selected anchors. Eligibility is determined by each cached GT validity mask. Prediction correspondence uses distance and normal gates; curvature fits exclude sharp neighborhoods and require the fixed numerical validity conditions. Missing prediction correspondences contribute zero through the fixed GT denominator. A scale with no eligible GT is excluded, not assigned zero. If no scale is applicable, C is N/A. When all GT scales have no eligible curvature anchors, Detail equals valid E. Other missing components remain unavailable; prediction failures do not trigger fallback.

E, C and Detail are raw 0–1 values; multiply by 100 for display. The public output is `metrics.detail_score`. The diagnostics sidecar retains H/K errors (conditional on paired-valid anchors), coverage, component scores and internal statuses.

## Global and regional thresholds

Global surface and edge F1 use 1% of the overall GT diagonal. Regional surface and edge F1 use 1% of each GT region diagonal, capped at the corresponding global tolerance. Global metrics are computed independently; they are not a mean of regional F1. Curvature radii remain global; regional curvature summaries restrict the anchor/weight pool to each region. The emitted combined detail uses global E and C.

## Cached GT and limitations

The v1.1-lite dataset contains 981 references with 4096 anchors and 19 with the explicit `fixed-subset-2048-v1` profile. Predictions use stored indices and cached GT values/masks. Both profiles use the original mesh and one million temporary support samples. The lightweight profile changes the number of curvature anchors, not the mesh or surface/edge/semantic protocol.

This is a fixed descriptive scoring protocol. Cross-sampling self-match bias and mild small-error response remain; a deterministic implementation does not establish perceptual calibration. Seven current GT references have no usable curvature and no combined detail score. Report applicability, valid counts and coverage with means; do not drop failed attempts or merge protocols. There is no overall geometry/semantic total score.

## Bounded local support in numeric-six-1.2

The baseline million-point sample remains deterministic and ephemeral. Only prediction anchor/scale neighborhoods rejected for too few neighbors receive one additional support draw: at most 256 samples from connected smooth-sheet triangles clipped to the radius bounding cube, followed by sphere rejection. A neighborhood above 4096 candidate faces is skipped. The original minimum neighbor count, normal agreement, fit conditioning/residual checks and sharp-edge exclusions still apply. No spatial/normal correspondence is relaxed; existing valid fits are unchanged.

The GT H/K cache, validity masks, anchors and denominators remain unchanged. This is prediction-side recovery of an unmeasurable fit, not a GT regeneration. It can change C and Detail, so scores are numeric-six-1.2 and cannot be aggregated with numeric-seven-1.3. Cross-seed estimator bias remains. Fixed sample/face budgets bound work deterministically; they do not promise a fixed wall time for every asset.

## GT curvature inapplicability

Detail equals Edge F1 when all GT curvature scales have zero valid anchors and Edge F1 is available. Otherwise the geometric mean applies when both components are available. Prediction correspondence failures or skipped curvature do not trigger fallback. Regional feedback uses the same GT-global inapplicability condition.
