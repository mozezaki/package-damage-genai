# Detecting punctures in cardboard packages

[Presentation (PDF)](slides/Package_GenAI_Midterm_preview.pdf) · [PowerPoint](slides/Package_GenAI_Midterm.pptx) · [Midterm report](docs/MIDTERM_REVIEW.md) · [Reproduction guide](docs/REPRODUCE_MIDTERM.md)

Can training on synthetic graphics, tape and straps help a classifier distinguish real punctures from harmless surface features? We compared targeted edits with generic surface wear using the same training photographs and equal numbers of accepted edits.

## Validation results

All three models correctly classified **41 of 43 real validation photographs**. Each missed one tear and flagged one printed, folded carton. Targeted edits showed no improvement at the fixed decision threshold of 0.5.

| Training set | Images | Accuracy | Balanced accuracy | Puncture recall | Average precision |
|---|---:|---:|---:|---:|---:|
| Real photographs | 133 | 95.35% | 94.88% | 93.33% | 0.9690 |
| Real + generic wear | 165 | 95.35% | 94.88% | 93.33% | 0.9645 |
| Real + targeted edits | 165 | 95.35% | 94.88% | 93.33% | 0.9625 |

The comparison uses a single validation split with 15 positives. The 43 reserved test photographs remain unevaluated. [Results](reports/main_dataset/flux_comparison/results.json) · [Predictions](reports/main_dataset/flux_comparison/predictions.csv)

## Experiment

1. **Data.** We relabeled [BoxCondition v1](docs/DATA_SOURCES.md) for visible unintended holes and through-tears. The [219-image dataset](docs/MAIN_DATASET_V1.md) includes 107 positives and 112 negatives. Related images stay in the same split.
2. **Generation.** FLUX.2 klein 4B produced 200 edits from 50 training photographs. Human review accepted 109 edits. Both versions passed in 32 pairs from 25 source photos, giving each augmented model 32 additional examples.
3. **Classification.** Frozen ResNet18 features feed a class-weighted logistic regression model. We refit the classifier separately for each training set and evaluated all three on the same validation photos.

![Acceptance by edit type](reports/midterm/flux_acceptance.png)

## Research materials

- [Label definitions](docs/LABELING_GUIDE.md) and [fixed split manifest](reports/main_dataset/v1/manifest.csv)
- [Generation and review method](docs/FLUX_BATCH_200.md) and [human review audit](scripts/audit_flux_review.py)
- [Real-only baseline](scripts/run_main_baseline.py) and [matched comparison](scripts/compare_flux.py)

The source photos, full generated batch and model weights are stored separately. The report includes prior work, both validation errors, study limitations and the completion plan.
