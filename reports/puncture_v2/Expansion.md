# Does adding FLUX help on real parcels?

**The result is inconclusive.** Adding 833 generated images to the same 1,167 real photos raised mean balanced accuracy from 95.18% to 95.35%. The paired difference was **+0.17 percentage points** with a 95% interval of **−0.41 to +0.82**. The 184 real test images were previously inspected in the [original study](TestResults.md). This is an exploratory follow-up, not a fresh independent test.

## Data audit

| Source | Puncture | No puncture | Total |
|---|---:|---:|---:|
| Real photographs | 779 | 759 | 1,538 |
| FLUX | 550 | 554 | 1,104 |
| Total | 1,329 | 1,313 | 2,642 |

The original training pool grew from 1,488 to 2,000. Validation (323) and test (319) kept exactly the same files and labels. The new real examples came from New Box Dataset v1 (56 positive, 140 negative), FinalBox v3 (74 positive, zero negative), and Last Damage Detection v2 (20 positive, 10 negative). This source imbalance is a risk. A classifier might learn studio or camera cues.

We generated 226 new 1024 × 1024 FLUX images locally from text. AI-assisted inspection excluded 14, including unnatural openings, repeated folds and insufficient crushing. The 212 retained images cover 106 pairs of scene descriptions, one with a hole and one without. Each image was generated independently. The expanded cohort had unique file and decoded pixel hashes. Visual review of 11 rotation-aware perceptual matches at distance ≤8 found no duplicates, including two cross-split matches. Similarity screening cannot rule out every repeated physical parcel.

## Test results

All rows below use five epochs and a 0.5 decision threshold. Balanced accuracy averages puncture recall and specificity. Frozen encoders use a learned binary head and seed 42. Tuned runs update the last SigLIP 2 block and head. The expanded training set has 1,007 positives and 993 negatives.

| Full training pool | Real BA (184) | FLUX BA (135) | Real misses / 94 | Real false alarms / 90 |
|---|---:|---:|---:|---:|
| ConvNeXt V2 frozen | 89.20% | 100% | 13 | 7 |
| DINOv2 frozen | 92.43% | 100% | 9 | 5 |
| SigLIP 2 frozen | 91.95% | 100% | 12 | 3 |
| SigLIP 2 tuned, seed 42 | 95.72% | 100% | 7 | 1 |

### Fine-tuned SigLIP 2 with the same real photos

| Seed | Real only | Real + FLUX | Misses, real → mixed | False alarms, real → mixed |
|---|---:|---:|---:|---:|
| 42 | 95.19% | 95.72% | 8 → 7 | 1 → 1 |
| 43 | 95.72% | 95.17% | 7 → 7 | 1 → 2 |
| 44 | 94.63% | 95.17% | 8 → 7 | 2 → 2 |

All six runs missed the same **seven** punctures and falsely flagged the same crushed end (a70f811c). Examples include a vertical tear among folds (4f9a4c68), a hole behind a strap (7494a091) and a taped corner (21e41b23). These visual observations from the [error audit](ErrorAudit.csv) are hypotheses. Some reference labels merit independent review. None were changed.

The confidence interval resamples 146 real test groups together across all six models, with 20,000 draws and seed 42. It captures test-sample uncertainty conditional on these three seeds. Augmented training also increases optimizer updates from 730 to 1,250. Perfect performance on the familiar synthetic test set does not imply transfer to real photos. Next, match update counts and collect independently labeled photos from unseen sources, including crushed negatives.

## Reproduce the checks

Run `python scripts/puncture_v2/verify_expansion.py` with NumPy installed and assertions enabled. It verifies all 84 balanced accuracies and confusion matrices from 13,482 [binary predictions](expansion_predictions.csv) in [original cohort](cohort.csv) order, filtered by split. [Metrics](expansion_metrics.csv) also cover the 300-real control, 600-real, 600-FLUX and 300+300 frozen runs. The smaller runs sample the expanded pool with seed 42, so they differ from the original draws.

For training, use the [original environment and weights](../../docs/ReproduceFinal.md). Append [the 512 training records](expansion_additions.csv) in order to cohort.csv, excluding the second header. Supply absolute paths to authorized files matching each SHA-256 in a path column and set review to approved. Save as outputs/puncture_v2/cohort_v2/manifest.csv alongside the existing cohort_v1 directory. From outputs/puncture_v2 run `python ../../scripts/puncture_v2/train_expansion.py` then `python ../../scripts/puncture_v2/evaluate_expansion.py`. The protocol records the actual training selection for each arm. The full and allreal arms override the legacy sample-count argument. Validation replay must pass before test scoring.

The v1 release covers the original images only. The added image files and checkpoints are not distributed here. Verification of saved predictions requires neither.

