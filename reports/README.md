# Experimental evidence

## Midterm measurements

The [midterm folder](midterm/) contains the reviewed manifest, source audit, model predictions, comparison metrics and figures. The [baseline metrics](pilot_baseline_metrics.json) and [original baseline report](pilot_baseline_2026-12-03.md) retain the first measured run. The [midterm report](../docs/MIDTERM_REVIEW.md) is the current interpretation.

## Generation feasibility

| Trials | Evidence | Outcome |
|---|---|---|
| v1-v2: 12 candidates | [Review](synthetic_feasibility_2026-12-03.md), [records](synthetic_feasibility_2026-12-03.json) | 4 label-valid controls, 6 rejects, 2 hole prototypes |
| v3: 4 candidates | [Records](synthetic_highres_review_2026-12-03.json), [source recipe](mytv_generation_config.json) | 1 label-valid control, 3 rejects |
| v4: 2 candidates | [Review](preserved_damage_pilot_2026-12-03.md), [records](preserved_damage_review_2026-12-03.json), [source recipe](preserve_damage_generation_config.json) | 2 provisionally accepted graphic edits preserving an existing real puncture |

Total: 18 candidates, none used in classifier training. The two v4 images share one physical source; they are not independent examples. Failed generations remain part of the evidence. Earlier untracked single-image explorations are not included in these counts.

Recipes specify local source paths and hashes. Restore the corresponding image and cached model before running them; do not replace a source without reviewing its masks. Generated images and model weights remain local under `outputs/`.
