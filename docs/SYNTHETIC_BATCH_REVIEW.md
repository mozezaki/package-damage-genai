# Main synthetic batch v1: human review

This batch is **60 candidates, not 60 accepted training examples**. It uses 30
training-only source images from the frozen 219-image real dataset: 15 positive
and 15 negative, each from a different recorded conservative group.

Each source receives two SDXL inpainting edits using the same mask, seed, strength,
guidance and number of steps:

- **Generic:** ordinary cardboard texture, slight paper-color variation and faint
  superficial wear.
- **Targeted:** a dark printed geometric logo, stripes or a circular stamp.

This first matched batch tests **printed graphics**, not all tape/dirt anomalies.
It preserves existing damage instead of trying to synthesize new holes. Masks
were visually placed on cardboard away from visible tears. Known damage bounding
regions and all pixels outside the edit mask are protected and checked against
the resized source. This pixel check does not prove realism or correct labels.

## Review

Open `outputs/synthetic_main_v1/review.html` on the generation computer. The page
requires its adjacent `candidates` directory; it is not a standalone HTML file.
It shows the source and both generated versions. Click an image for full size.

For each generated image:

1. **Accept** if it looks photographic and the original visible-puncture label
   still holds. A targeted image must also contain a plausible printed graphic.
2. **Reject** if the edit introduces or hides damage, looks pasted/raised, changes
   box geometry, has a conspicuous halo, or fails to create the requested graphic.
3. **Unsure** if you cannot judge. Leave a short reason for rejected/uncertain images.

Example: a dark stamp beside an unchanged real tear can be accepted. A black
cavity or raised plastic object in that area must be rejected.

Download the review CSV and return it in the conversation. Download a JSON backup
if reviewing across sessions. Browser storage is a convenience, not the only copy.

## Reproduction

With the source export, cached SDXL checkpoint and generation dependencies:

```powershell
python scripts/generate_main_synthetic.py --plan reports/main_dataset/synthetic_v1_source_plan.json --manifest reports/main_dataset/v1/manifest.csv --dataset PATH_TO_BOXCONDITION_V1 --output outputs/synthetic_main_v1/candidates
python scripts/build_synthetic_review.py outputs/synthetic_main_v1
```

Import completed human decisions into a fresh folder:

```powershell
python scripts/import_synthetic_review.py --batch outputs/synthetic_main_v1 --review PATH_TO_DOWNLOADED_CSV --manifest reports/main_dataset/v1/manifest.csv --output outputs/synthetic_main_v1/review_import_01
```

The importer preserves all decisions, verifies source/output hashes and exports
only **pairs where both versions were accepted**. Thus the generic and targeted
arms retain exactly the same source images and label counts. If one arm fails,
neither version from that pair enters this matched comparison. This can reduce
the final count below 30 per arm and introduce review-selection bias; report it.

No synthetic image is assigned to validation or test. All derivatives inherit
their source group. No synthetic-data improvement can be claimed until the
matched training experiment has actually run.
