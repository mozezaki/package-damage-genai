# Final study verification

Run in outputs/puncture_v2 with Python 3.13.17, torch 2.14.1+cu130, transformers 5.25.0, Pillow 13.0.0, numpy 2.5.4 and ImageHash 4.3.2. These are the observed local versions. The private cohort_v1 directory contains manifest.csv, reviewed files in images/, training outputs, evaluation_lock.json and final_test/. The weights directory holds the three pretrained models. See reports/puncture_v2/Validation.md for the manifest digest and exact model revisions. Source counts and labels are in the manifest. Source downloads alone cannot recreate the exact private review decisions.

## Verify the existing run

    python ../../scripts/puncture_v2/lock_evaluation.py

Verified December 27, 2026. The lock covers 56 configurations, 319 test identifiers and 53 artifacts. Do not recreate it to resolve mismatches. FinalEvaluation.md describes the protocol. TestResults.md and test_audit.json record the main outcome and audit.

## Separate Parcel3D replication

The local parcel250 directory contains plan.json, ai_review.csv and sorted/accept with original and edited subdirectories. Use scores.csv from score_parcel250.py and the saved SigLIP 2 final test predictions. Run in a separate copy of the workspace to replicate training with a fresh parcel250/transfer directory. The trainer reuses complete prediction files when present.

    python ../../scripts/puncture_v2/parcel_transfer.py
    python ../../scripts/puncture_v2/report_transfer.py

The paired split is defined by transfer/split.csv. Training identifiers are in flux_train.csv and parcel_train.csv. The seed-specific prediction tables and metrics.csv support ParcelTransfer.md. This is a secondary analysis of previously inspected cases. It cannot replace an independent test.

## Error audit

ErrorAudit.csv lists failed predictions only. The 49 validation records correspond to 20 distinct photos across five SigLIP 2 runs. The 12 real test and 16 Parcel3D errors use seed 42 from the original and adapted models respectively. Observations are visual hypotheses. Recheck flags identify possible ambiguity without changing the reference labels.

## Preprocessing check

A local check of three original images and processor views examined the spatial transformations before normalization. Each example is a missed real puncture from the seed 42 tuned model. The openings remain visible in all three 224-pixel processor views, although center cropping reduces the lower margin in 54ae33da. Crop removal alone cannot explain these three errors. This small visual check does not measure information loss across the dataset.

## Public replication without image files

From the repository root, run `python scripts/puncture_v2/verify_results.py`. Python 3.11+ is sufficient for decision and metric checks. Install numpy==2.5.4 in the recorded Python environment to replay the paired primary interval. The script checks the published prediction digest, labels, decision thresholds, class counts, balanced accuracy and matched transfer results. It does not run inference.

## Reconstruct training inputs

With authorized copies of the exact retained image bytes in a local directory, run the following in a fresh checkout. Use the dependencies in requirements.txt with a CUDA-compatible PyTorch build for GPU training. Do not write into the original locked run.

```powershell
python scripts/puncture_v2/rebuild_manifest.py PATH_TO_IMAGES outputs/puncture_v2/cohort_v1/manifest.csv
Set-Location outputs/puncture_v2
python ../../scripts/puncture_v2/classify.py cohort_v1/manifest.csv cohort_v1/siglip_mixed --model siglip --arm mixed --per-class 300 --local-model weights/siglip --dry-run
```

The lookup uses the public cohort.csv in its original row order. The rebuilt CSV has new local paths and a different file digest. Use it for new training only. The historical lock requires the original private manifest. For a full training run put the pretrained checkpoints at the exact revisions listed in [Validation.md](../reports/puncture_v2/Validation.md) under weights/convnext, weights/dino and weights/siglip. From outputs/puncture_v2 in PowerShell, run compare.ps1 for each encoder and tune.ps1 for the mixed final-block comparison.

```powershell
foreach ($model in 'convnext','dino','siglip') { & ../../scripts/puncture_v2/compare.ps1 -Model $model }
& ../../scripts/puncture_v2/tune.ps1
```

Verified locally by rebuilding all 2,130 rows from image hashes and reproducing the four training selections. No full retraining was performed during this verification. Source exports, snapshots, checkpoint caches and ComfyUI are separate prerequisites. The archived generator scripts depend on the author's local workflow configuration. Reproducing metrics from the public scores does not require those assets.
