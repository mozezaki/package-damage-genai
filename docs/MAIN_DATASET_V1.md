# Main dataset v1 and baseline - 5 December 2026

## Current deliverable

The first main task-specific dataset is prepared: **219 accepted photographs**,
107 positive and 112 negative, with fixed training, validation and reserved test
assignments. This is a small course-project dataset, not a deployment benchmark.
The earlier 300-image figure was a planning target, not an acceptance requirement.
We retained clear labels instead of filling that target with questionable data.

The authoritative [manifest](../reports/main_dataset/v1/manifest.csv) records
export-relative source paths, exact hashes, human labels, original review batch,
surface-feature tags, review decisions and conservative split groups. Original
images and model weights stay local. Published pilot results remain historical.

## How the collection was built

- Source export: 3,972 files / 3,970 distinct hashes, originally broadly labeled.
- Pilot review: 139 images, 82 previously retained.
- New human reviews: batch 1 = 120; batch 2 = 160. Of these, 60 were uncertain.
- Across the pilot and both batches, 419 images were reviewed. The prior pilot
  held 57, leaving 302 decisive labels for the expanded screening.
- All 302 decisive records were screened across this and the preceding audit.
  Eighty-three are excluded from v1; 219 remain. The 200 non-included reviewed
  records comprise 117 earlier held/uncertain cases and 83 v1 exclusions.

Exclusions include unresolved multi-box target selection, drawings/mockups,
uncertain photographic provenance, open/disassembled packages, and insufficient
evidence of a through-tear. Foreground target boxes can have incidental background
objects; unresolved competing target boxes are held. No human answer was changed
to a different class. Exclusion decisions are separate from the original labels.
Visual photographic screening cannot independently authenticate image provenance.

All accepted files decode, match recorded source hashes, and measure 640x640.
There are no exact duplicate accepted files. The [exclusion ledger](../reports/main_dataset/v1/excluded.csv)
and [review decisions](../reports/main_dataset/v1_review_decisions.csv) preserve reasons.

## Groups and locked splits

Automatic filename/perceptual-hash components are combined with visually found
relationships and prior pilot groups. Known examples include alternate views of
the turquoise box on a black/yellow-grid table and repeated stock-photo boxes.
Conservative components may combine different physical boxes. Their count is
**163 leakage-control groups**, not 163 verified independent physical objects.
The largest component has 46 images and remains in training; we retained its
transitive links rather than split suspected relatives based on convenience.

| Split | Images | Negative | Positive | Conservative groups |
|---|---:|---:|---:|---:|
| Training | 133 | 56 | 77 | 82 |
| Validation | 43 | 28 | 15 | 43 |
| Reserved test | 43 | 28 | 15 | 38 |

All 75 retained pilot images and all identified pilot-linked components are
training-only. Fresh components are assigned by fixed StratifiedGroupKFold,
seed 20261205, before training: first fold test, second validation, third train.
No recorded group crosses a split. These checks do not prove all physical
relationships are known. There is no claim of unseen-artwork generalization.

The test set is untouched by **model evaluation**, not by human labeling or
dataset-quality inspection. The new baseline filters out test rows before image
loading and feature extraction. Do not run test evaluation during tuning.

## Interpreted EDA

![Dataset overview](../reports/main_dataset/v1/data_overview.svg)

The accepted collection is nearly class-balanced, but training is 57.9% positive
and validation/test are 34.9% positive. This is a consequence of keeping the
already-used pilot in training. It matters for threshold behavior and precision;
report balanced accuracy, recall and false alarms alongside accuracy.

Surface tags are available for 144 new accepted images: 57 contain graphics,
102 tape/labels/straps, and 8 dirt/stains/dark marks. Tags overlap. All 75 retained
pilot images have unknown tags, not negative tags. Dirt is too sparse to support
a strong subgroup conclusion. Graphics/text is a broad tag; it does not establish
that a design is unusual or that graphics caused a model error.

The source combines ordinary photos and stock/catalog contexts. Upstream
ownership and photographer provenance are not independently verified; publisher
metadata declares CC BY 4.0. Source/context correlation with labels remains a risk.

## Baseline actually run

Frozen ImageNet ResNet18 extracts 512 features from full-image, pad-to-square,
224x224 inputs. StandardScaler and balanced logistic regression (C=1,
max_iter=2000, seed 42) fit training data only. Threshold is fixed at 0.5.
No hyperparameter search, synthetic training data, or test evaluation occurred.

| Validation metric | Result |
|---|---:|
| Correct predictions | 41 / 43 |
| Accuracy | 95.35% |
| Balanced accuracy | 94.88% |
| Precision | 93.33% |
| Puncture recall | 93.33% |
| F1 | 93.33% |
| Average precision | 0.9690 |
| False alarms / misses | 1 / 1 |

![Validation confusion matrix](../reports/main_dataset/v1/validation_confusion.svg)

The training-majority reference predicts positive and gets only 34.9% validation
accuracy because the class mix differs. A constant negative prediction would get
65.1% on this validation set. Neither reference replaces the learned baseline.

This is one small validation set. It is **not comparable as a controlled improvement**
to the old 82-image pilot's 78.0% accuracy: images, screening and split protocol
changed. It is not evidence of synthetic-data benefit or final generalization.

## Validation errors inspected

| ID | Error | Visible context and next check |
|---|---|---|
| source_1999 | Miss, score 0.1243 | Foreground taped box with torn cardboard exposing white material; surrounding boxes and watermark. Low contrast/scene context may matter; inspect a predefined crop as a future development experiment. |
| source_0559 | False alarm, score 0.9399 | Printed Coupang box with a crushed/folded corner. Creases and printing may contribute; cannot infer the cause from one example. |

The graphics-present validation subgroup has 14 images and one false alarm; the
graphics-absent subgroup has 29 and one miss. These small counts do not establish
that graphics are the dominant failure mode. A good real-only baseline makes the
remaining targeted-augmentation hypothesis harder to demonstrate; report no gain
honestly if the controlled experiment does not improve results.

## Reproduce and next work

From the repository root, install core requirements and compatible PyTorch, obtain
the source export separately, then run:

```powershell
python scripts/run_main_baseline.py --manifest reports/main_dataset/v1/manifest.csv --dataset PATH_TO_BOXCONDITION_V1 --output outputs/main_dataset/baseline_reproduction
```

Exact environment versions and manifest fingerprint are in
[baseline_metrics.json](../reports/main_dataset/v1/baseline_metrics.json).
The original reviewed input and local review answers are needed to rebuild the
manifest with `build_main_dataset.py`; frozen public manifests can be used directly
for classifier reproduction. Scripts refuse to overwrite existing run/version folders.

On 13 December we compared 32 accepted generic edits and 32 targeted edits from the same 25 training photos, in separate runs. The real-only and two augmented models each got 41/43 correct with the same errors. Average precision was 0.9690, 0.9645 and 0.9625 respectively. The 43 test images remain reserved. [Comparison results](../reports/main_dataset/flux_comparison/results.json).
