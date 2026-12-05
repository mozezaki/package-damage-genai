# Main dataset construction - started 5 December 2026

## Status and scope

The source export is obtained; the 82-image development pilot is complete.
The main puncture-specific dataset v1 is now prepared with 219 accepted images; see [the current report](MAIN_DATASET_STATUS.md). The
existing slides describe pilot results and must be updated after the main data
review and model rerun. Synthetic training data are a separate pending stage.

Working scope: aim for roughly 300 usable real photographs if the source has
enough distinct, clearly labeled groups. This is a planning target, not a course
requirement or a guarantee of sufficient statistical power. Review in batches
of 120 and adjust based on usable class counts and independent groups. Do not
inflate the total with alternate views or generated variants.

## Daniel's part

Open the offline review page prepared under `outputs/main_dataset/review_batch_01/`.
For each new image choose punctured, not punctured, or uncertain. Tick visible
graphics/text, tape/labels/straps, and dirt/stains/dark marks independently of
the damage label. Mention suspected repeated views in the optional note.

Label 1 requires an unintended through-hole/through-tear. Crushing alone is 0
when the surface is clear. Opened flaps, unclear dark patches, or unresolved
multiple boxes should be uncertain. Do not guess. Existing pilot labels are
preserved and are not being requested again.

The page hides original source labels. It saves locally when browser storage is
available, but download the labels CSV before closing. Partial CSVs are valid;
the page can restore them. Keep IDs and hashes unchanged.

## Assistant's part

1. Inventory the whole export, verify image decoding and exact hashes.
2. Link likely related files by export filename, rotation/mirror perceptual hash
   (distance <=8), and existing pilot groups. These are provisional candidate
   groups; inspect possible collisions and missed relationships before splitting.
3. Exclude all previously reviewed files and detected relatives from the new
   review queue. Sample one representative per new candidate group, with equal
   coverage of the original broad classes where available. This sampling does
   not estimate real-world puncture prevalence and does not assign target labels.
4. Validate returned CSV identities and labels, resolve ambiguous/group issues,
   and combine accepted new records with the existing reviewed pilot.
5. Reserve approximately 20% of the final independent groups for real-only test
   evaluation, if class counts permit; keep all pilot-related groups in development.
   Freeze the test IDs before model or generator tuning. Human label review does
   not itself make images training data; model results must not drive test selection.
6. Publish the locked manifest, counts, exclusions, source and split records;
   update EDA and rerun the baseline. No final split exists at the preparation stage.

Test images must remain free of synthetic variants. Synthesis uses training
sources only and every derivative inherits its source group. Avoid claims about
unseen artwork unless artwork families are separately reviewed and held out.

## Preparation command

```powershell
python scripts/prepare_main_dataset.py --dataset PATH_TO_BOXCONDITION_V1 --output outputs/main_dataset/review_batch_01
```

Outputs: full inventory, candidate group links, preserved pilot labels, batch
manifest, summary, local review images and `review.html`. The script refuses to
overwrite an existing output directory. Raw images and individual review answers
remain local; public preparation summaries contain aggregate counts only.

## Completion gate

- [x] New labels collected and ambiguous cases held.
- [x] Candidate groups reviewed; leakage risks documented.
- [x] Main manifest and class/group counts fixed.
- [x] Independent real test allocation fixed, or its absence explicitly disclosed.
- [x] Main-data EDA and baseline run completed.
- [ ] Presentation, report and readiness checklist updated to those actual results.
