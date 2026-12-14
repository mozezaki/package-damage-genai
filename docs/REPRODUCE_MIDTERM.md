# Reproduce the current main baseline

From the repository root, with dependencies installed and the original BoxCondition v1 image export available:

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
python scripts/build_midterm.py
python scripts/render_midterm_preview.py
```

The comparison requires the exact approved images, final review CSV and generation plan in the local output folder. The deck also uses local pilot artifacts. A fresh clone alone cannot reconstruct manual decisions or exact generated files. Saved predictions and summary metrics allow independent inspection without running generation.

## Historical pilot workflow

# Reproduce the measured midterm results

Obtain the BoxCondition v1 folder export separately and place it under
`data/raw/boxcondition_v1/`, preserving its train/valid/test subfolders. The
published reviewed manifest refers to those files by relative path and SHA256.
Its labels are the revised puncture task; never substitute original class labels.
All 139 reviewed files were verified against the original export on 4 December.

Install GPU-compatible torch/torchvision separately, then `pip install -r requirements.txt`.
The actual model-run versions are recorded in `reports/midterm/finetuned_metrics.json`.
The following commands run from the repository root:

```powershell
python scripts/run_pilot_baseline.py --manifest reports/midterm/reviewed_manifest.csv --output outputs/pilot_baseline/run_01
python scripts/train_midterm_alternative.py
python scripts/demo_pilot.py --id 79
```

The first command verifies source hashes, trains three fold-specific logistic
regressions and writes predictions. It computes deterministic group folds with
seed 42 from the reviewed manifest order; the published `fold` column records
the reference assignment. The second uses these exact folds and runs eight
epochs per fold, updating only the final block/head. Both use real images only.
The third loads a locally saved fine-tuned checkpoint on CPU without downloading
weights. Checkpoints are deliberately not committed. Hardware/library differences
can affect exact numeric reproducibility; compare configurations and predictions.

For slide generation, run `python -m pip install -r requirements-presentation.txt`. `scripts/build_midterm.py` uses measured JSONs
and local sample/generation images; those images must be restored from the source
dataset and generation recipes first. The committed PPT/PDF and speaker notes
can be viewed without regenerating them. The portable PDF renderer is not a
PowerPoint-native export. Python-pptx 1.0.2 was used to build the deck.

For the source audit, after running the baseline, run:

```powershell
python scripts/midterm_audit.py --dataset data/raw/boxcondition_v1
```

For generation, run `python -m pip install -r requirements-generation.txt`.
The generator also requires a locally cached SDXL inpainting snapshot. Exact generation
versions/revision and portable source recipes are in the generation reports.
Generator quality is reviewed manually; a successful process exit does not
approve a synthetic image. All synthesis derivatives inherit their source group.

No untouched final test set, final synthetic comparison, external review-bot
submission or personal rehearsal is implied by these reproducibility instructions.

The fine-tuning runner accepts `--predictions PATH` for a different baseline output. The audit accepts `--manifest PATH` and `--predictions PATH`; defaults use the published reviewed manifest and the baseline output above. Run commands from the repository root so relative image paths resolve.
