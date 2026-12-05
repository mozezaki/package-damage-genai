# Main dataset v1: aggregate status - 5 December 2026

The first main dataset version is fixed: **219 images**, 107 punctured and 112
not punctured. Of 302 decisive labels, 83 were excluded for scope, visual ambiguity,
or uncertain photographic provenance. Original user labels are preserved.
Across the pilot and two new batches, 419 images were reviewed, including 117
previously held/uncertain records. The 300-image target was provisional, not a
course requirement; clear labels took priority over reaching that number.

| Split | Images | Negative | Positive | Conservative groups |
|---|---:|---:|---:|---:|
| Training | 133 | 56 | 77 | 82 |
| Validation | 43 | 28 | 15 | 43 |
| Reserved test | 43 | 28 | 15 | 38 |

The 163 conservative components are leakage-control groups, not verified
independent physical boxes. The largest has 46 images and remains in training.
All retained pilot images and identified relatives are training-only. No recorded
group crosses splits. Filename/perceptual matching and visual review cannot prove
that every physical relationship is known. No unseen-artwork claim is made.

![Data overview](../reports/main_dataset/v1/data_overview.svg)

All accepted files decode, match recorded source hashes, and are 640x640. There
are no exact duplicate accepted files. Source metadata declares CC BY 4.0, but
upstream stock-photo ownership and photographic provenance are not independently
verified. Visual screening is not expert inter-rater validation.

Surface tags are known for 144 new accepted images: 57 graphics, 102 tape/labels/
straps, and 8 dirt/stains/dark marks. Tags overlap. The 75 retained pilot images
have missing tags, not negative tags. Dirt is too sparse for strong conclusions.
Training is 57.9% positive; validation/test are 34.9% positive because prior pilot
cases were restricted to training. Report balanced accuracy alongside accuracy.

## Baseline actually run

Frozen ImageNet ResNet18 features feed training-only StandardScaler and balanced
logistic regression (C=1, max_iter=2000, seed=42). Full images are padded/resized
to 224x224. Threshold is fixed at 0.5. No synthetic training examples were used.

| Validation metric | Result |
|---|---:|
| Correct | 41 / 43 |
| Accuracy | 95.35% |
| Balanced accuracy | 94.88% |
| Precision / recall / F1 | 93.33% each |
| Average precision | 0.9690 |
| False alarms / missed punctures | 1 / 1 |

![Validation confusion](../reports/main_dataset/v1/validation_confusion.svg)

The miss involved torn cardboard, tape and a complex stock-photo scene. The
false alarm involved printing and a folded/crushed corner. These are hypotheses
about visible context, not evidence of the model's attention. Graphics-present
validation images numbered 14 with one false alarm; graphics-absent images
numbered 29 with one miss. Graphics are not established as the dominant cause.

This result is from one small validation set, with different images and splits
from the old 82-image pilot. **It is not a controlled 78%-to-95% improvement and
not evidence that synthetic data helps.** The training-majority reference scores
34.9% validation accuracy because of the shifted class mix; a constant negative
rule would score 65.1%. The 43 test images were not loaded by the baseline runner
or evaluated. Human labeling/quality inspection is distinct from model evaluation.

See [data_summary.json](../reports/main_dataset/v1/data_summary.json),
[baseline_metrics.json](../reports/main_dataset/v1/baseline_metrics.json), and
[verification.json](../reports/main_dataset/v1/verification.json).

The per-image manifest, predictions and review decisions are currently retained
locally pending explicit publication approval. With the local manifest and source
export, reproduce from the repository root using:

```powershell
python scripts/run_main_baseline.py --manifest reports/main_dataset/v1/manifest.csv --dataset PATH_TO_BOXCONDITION_V1 --output outputs/main_dataset/baseline_reproduction
```

A fresh GitHub clone alone cannot reproduce the main-data run until those records
are supplied. Raw images and weights remain local. The old pilot presentation
still needs updating to this main-data result before submission. Next experimental
work is matched generic/targeted synthesis from training sources only, followed
by the same validation protocol. Keep final test evaluation reserved.
