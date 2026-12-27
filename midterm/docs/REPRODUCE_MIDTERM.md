# Reproducing the midterm results

The [per-image validation scores](../reports/main_dataset/flux_comparison/predictions.csv) and [metrics](../reports/main_dataset/flux_comparison/results.json) are available without the image collection. To fit the models, obtain the [original export](DATA_SOURCES.md) and preserve the source folder names. Install compatible PyTorch and torchvision packages and run `python -m pip install -r requirements.txt`. The first run may download ImageNet weights.

## Real-only classifier

Run from the repository root and substitute the export directory for the placeholder.

```powershell
python scripts/run_main_baseline.py --manifest reports/main_dataset/v1/manifest.csv --dataset PATH_TO_BOXCONDITION_V1 --output outputs/main_dataset/baseline_reproduction
```

This uses the published fixed split and does not evaluate the reserved test set. The source image export and pretrained weights are required separately.

## Matched FLUX comparison

See [FLUX generation and review](FLUX_BATCH_200.md). The nested review.training_performed flag describes the audit step alone. The validation section records the three subsequent fitted models.

From the repository root with the original local batch, run the following commands in PowerShell. Replace the dataset path with the local export folder.

```powershell
$env:BOX_DATA = 'PATH_TO_BOXCONDITION_V1'
python scripts/audit_flux_review.py outputs/flux_main_200_v1/review_resolved_2026-12-10.csv
python scripts/compare_flux.py $env:BOX_DATA
```

The matched run needs the exact local FLUX plan, original generated PNGs and resolved human review CSV. The audit checks hashes and outputs the review directory used by the comparison script. A newly generated batch needs its own review. The original files and checkpoints are excluded from Git.

## Historical pilot

Slide 16 summarizes an earlier experiment on 82 photos using grouped cross-validation. [Pilot predictions](../reports/midterm/baseline_predictions.csv), [fine-tuning predictions](../reports/midterm/finetuned_predictions.csv) and [the pilot comparison](../reports/midterm/comparison.json) document this separate protocol.
