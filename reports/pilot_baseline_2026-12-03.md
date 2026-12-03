# Pilot baseline — 3 December 2026

The first classifier run completed on CUDA. Its main weakness in this pilot is
false alarms: 14 of 29 negative images were classified as punctured/torn.

## Data and review

- Desktop pilot: 139 files, including 66 positive, 40 negative and 33 uncertain.
- All 106 labeled images received assistant contact-sheet review. This is a
  provisional visual review, not independent annotation or physical inspection.
- Held out all 33 uncertain images plus 24 additional ambiguous/opened/multi-box
  images. Per-image reasons are in `outputs/pilot_baseline/reviewed_manifest.csv`.
- Used 82 images: 53 positive and 29 negative, in 66 conservative box/scene groups.
- Grouping combines rotation/mirror perceptual-hash candidates with visual review.
  Different views and suspected same-box stock photographs were grouped together.
  This reduces leakage but does not prove all physical-box identities are known.
- No source images were moved, deleted or relabeled on Desktop. Labels and
  exclusions exist only in the experiment manifest. Earlier anomaly collection
  and the rest of the original dataset were not used in this run.

## Method

`scripts/run_pilot_baseline.py` loads torchvision's ImageNet ResNet18 weights,
freezes the feature extractor in evaluation mode, and trains balanced logistic
regression on its 512-dimensional features. The CNN itself was not fine-tuned.
Images are padded to square and resized to 224x224, preserving the full field
of view. ImageNet normalization is applied. There is no synthetic augmentation.

Three-fold StratifiedGroupKFold uses seed 42. Every image is evaluated once by a
classifier that did not train on its box group. StandardScaler is fitted only on
each training fold. C=1 and threshold=0.5 are fixed; no tuning was performed.
This is development cross-validation, not an untouched final test or evidence
of generalization to unseen packaging designs. Probabilities are not calibrated.

## Results

| Measure | Result |
|---|---:|
| Accuracy | 78.0% |
| Majority-class accuracy | 64.6% |
| Balanced accuracy | 72.1% |
| Puncture/tear precision | 77.8% |
| Puncture/tear recall | 92.5% |
| Puncture/tear F1 | 84.5% |
| Correct negatives | 15 / 29 |
| False positives | 14 / 29 |
| Missed positives | 4 / 53 |
| Correct positives | 49 / 53 |

Fold accuracies: 71.4%, 74.1%, 88.9%. The small sample, class imbalance and related
images make these unstable estimates. The repeated views are grouped for splitting
but still receive individual weight in pooled image-level metrics.

Error sheets include false alarms on crushed/taped boxes and missed tears in
printed or taped boxes. These observations do not establish that graphics/tape
caused the errors: image scale, backgrounds, crushing and source artifacts also
vary. Attribute-balanced evaluation and controlled synthetic comparisons remain
necessary. Source provenance and stock-image permissions have not been verified;
the pilot images should not be redistributed as a public dataset.

## Reproduce

From the repository root, using the existing project environment:

```powershell
python scripts/run_pilot_baseline.py --manifest outputs/pilot_baseline/reviewed_manifest.csv --output outputs/pilot_baseline/run_01
```

Local outputs include `metrics.json`, `predictions.csv`, three trained classifier
files (`classifier_fold_*.joblib`) and two error contact sheets. The reviewed
manifest preserves image SHA256 checksums, provisional labels, exclusion reasons
and groups. The run verifies unchanged images and disjoint groups in every fold.

Next: add explicit graphics/tape/marks attributes to development images, refine
the synthetic pilot using these errors, and compare equal-budget generic and
targeted augmentation on fixed real evaluation folds. Keep a separate future
test collection unexamined by model-error-driven generation decisions.
