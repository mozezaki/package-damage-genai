# Synthetic feasibility batch — 3 December 2026

Twelve SDXL inpainting candidates were generated on the local GPU using one
reviewed negative source photograph (pilot ID 24, group `box_024`). The source
has a large printed logo. Equal-size irregular edit masks were placed on plain
cardboard and beside/overlapping the logo. This is a generation feasibility
experiment, not a generic-versus-targeted classifier comparison.

| Batch | Settings | Outcome |
|---|---|---|
| v1 | 128-pixel crop padding, guidance 5, seeds 101/102, both labels and locations | Four label-valid intact controls; four failed positives with no convincing hole |
| v2 | 32-pixel crop padding, guidance 9, stronger puncture prompt, seeds 43/44, positive label only | Two logo-adjacent hole prototypes; two rejected miniature-box-like openings on plain cardboard |

All trials used 30 requested inference steps, strength 0.99, and four-pixel
inward feathering at 1024x1024. The model is
`diffusers/stable-diffusion-xl-1.0-inpainting-0.1`, loaded from its locally cached
snapshot. Exact revision, prompts, seeds and reviews are in the accompanying
JSON report; full scheduler/package metadata and outputs remain local.

## Decision

No generated examples were added to classifier training. Four negative controls
have valid provisional labels, but offer little diversity from one source.
Two positive prototypes contain visible holes, but their sharp edges and smooth
interiors mismatch the original low-resolution photograph. The other six
candidates are rejected. Generation succeeded technically; training-quality
puncture synthesis is not yet established.

Multiple settings changed between batches, so this does not isolate whether crop
size, guidance, prompt or seed caused improvement. All 12 candidates share one
source group and do not count as 12 independent boxes. Baseline metrics remain
unchanged; no synthetic-data improvement has been measured.

## Integrity checks

- All 12 outputs completed and their recorded SHA256 hashes match the files.
- Pixels outside each edit mask exactly match the resized source image.
- Every output records its source group and the evaluation fold in which it
  must never enter training. Other unknown source relatives remain a grouping risk.
- No originals were modified. The edit masks are not damage segmentation labels.
- Visual review used full-image context and magnified region contact sheets.

## Code

`scripts/generate_synthetic_batch.py` loads SDXL once per batch and logs each trial.
Its source hash locks the reviewed mask geometry to this photograph; it is not
yet a general generator for arbitrary source images. It requires the existing
local reviewed manifest, fold predictions, cached SDXL snapshot and GPU environment.

```powershell
python scripts/generate_synthetic_batch.py --manifest outputs/pilot_baseline/reviewed_manifest.csv --predictions outputs/pilot_baseline/run_01/predictions.csv --source-id 24 --output outputs/synthetic_feasibility_v1
python scripts/review_synthetic_batch.py outputs/synthetic_feasibility_v1
```

For v2, use a new output folder, `--labels 1 --seeds 43 44 --crop-padding 32
--guidance 9 --puncture-prompt PROMPT`; the exact prompt is preserved in the JSON.
Review decisions were written after inspection; the generator never approves
its own labels automatically.

## Next step

Do not scale this recipe yet. Address the mismatch in texture/resolution and
opening geometry on a second reviewed, higher-quality training source, with a
small fixed seed set. Keep intact controls and rejected trials. Only after the
realism review passes should an equal-budget classifier comparison proceed.
