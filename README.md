# Package Damage GenAI

Can targeted synthetic examples reduce confusion between visible cardboard tears/punctures and harmless tape, graphics, stickers, straps and manufactured openings?

## Midterm package — 4 December 2026

- [Presentation](slides/Package_GenAI_Midterm.pptx) and [PDF preview](slides/Package_GenAI_Midterm_preview.pdf): 13 main slides plus three backups.
- [Full evidence / official ten-item checklist](docs/MIDTERM_REVIEW.md), [speaker notes](slides/midterm_speaker_notes.md), and [explanation / rehearsal guide](docs/MIDTERM_DEFENSE.md).
- [Portable data manifest](reports/midterm/reviewed_manifest.csv), [data audit](reports/midterm/data_audit.json), and [comparison metrics](reports/midterm/comparison.json).
- Frozen-feature baseline: **78.0% accuracy / 72.1% balanced accuracy**, 14 false alarms / 4 misses.
- Last-block fine-tuning: **79.3% / 75.4%**, 11 false alarms / 6 misses. One extra correct image is not convincing superiority; the error tradeoff matters.
- Same 82 images, 66 groups and three development folds. No untouched final test and no synthetic images used in these classifiers.

Run the latest alternative with `python scripts/train_midterm_alternative.py`;
it uses the original local prediction manifest to preserve folds. A portable
manifest with original export-relative paths is supplied for reconstruction.
`python scripts/demo_pilot.py --id 79` runs a saved held-out checkpoint on CPU.
See the defense guide for its local data/checkpoint prerequisites.
The PPT includes illustrative development examples with dataset attribution;
the PDF is a portable raster preview, not a PowerPoint-native export. Review
the actual PPT in PowerPoint before presenting. Oral rehearsal is not yet verified.

### Earlier milestones

**Status (3 December 2026):** First pilot completed on GPU: frozen ImageNet ResNet18 features plus a trained logistic-regression classifier, evaluated with three grouped folds on 82 reviewed images (66 box/scene groups). Accuracy: 78.0%; balanced accuracy: 72.1%; puncture/tear recall: 92.5%. There were 14 false positives out of 29 negatives. These are preliminary development results, not final test performance. See the [pilot report](reports/pilot_baseline_2026-12-03.md) and [machine-readable metrics](reports/pilot_baseline_metrics.json).

**Current next step:** produce and review a small synthetic batch, then compare generic and targeted augmentation at equal budgets. No synthetic images have been accepted for training yet. The original notebook is a broad-damage scaffold; use `scripts/run_pilot_baseline.py` for the current pilot.

**Generation update:** A 12-candidate SDXL feasibility run produced four label-valid intact controls, two puncture prototypes and six rejected outputs. None have entered training; texture and geometry need improvement before scaling. See the [generation report](reports/synthetic_feasibility_2026-12-03.md) and `scripts/generate_synthetic_batch.py`.

**Follow-up:** Four higher-resolution trials did not resolve puncture quality. Two further trials successfully added plausible printed symbols while preserving an existing real puncture pixel-for-pixel outside the edit region. These pass provisional visual review only; no classifier retraining has occurred. See [the preserved-damage pilot](reports/preserved_damage_pilot_2026-12-03.md). The next batch will test generated distractors on both real labels.

## Task
One RGB photograph of one cardboard package -> probability of a visible unintended tear or puncture (0 no visible target defect, 1 visible target defect). This does not assess hidden faces, structural strength or contents.

## Start
1. Install Python 3.11 or 3.12 and create a virtual environment.
2. Install a current CUDA-enabled PyTorch/torchvision build from https://pytorch.org/get-started/locally/ compatible with the RTX 5070 Ti. Verify a CUDA tensor operation before training.
3. Install the remaining packages: `python -m pip install -r requirements.txt`.
4. Obtain the source images separately; images and local paths are not published. Keep source/license/version records.
5. Use `scripts/prepare_pilot_baseline.py --input PATH_TO_PILOT --output outputs/pilot_baseline` to inventory folders named `punctured`, `not_punctured`, and `uncertain` and create review sheets.
6. Review labels and related-image groups. The runner requires a reviewed CSV containing `id,path,sha256,label,decision,physical_group`; only rows with `decision=keep` are used. Inventory alone does not create approved labels or groups. The actual run's reviewed manifest is local.
7. Run `python scripts/run_pilot_baseline.py --manifest outputs/pilot_baseline/reviewed_manifest.csv --output outputs/pilot_baseline/run_01`.

The baseline ran successfully on CUDA with torch 2.14.1+cu130. Model weights download on first use to `outputs/torch_cache`. Package versions are not locked. The historical notebook has been syntax-checked but is not the code used for these pilot results.

## Original scaffold experiments (superseded by the revised protocol)
- Real-only ResNet-18 baseline.
- Same real images with conventional augmentation.
- Same real images plus full-image diffusion generation.
- Same real images plus mask-guided inpainting.
- CLIP zero-shot reference later, subject to schedule.

Match data budgets, class ratios, optimizer updates and tuning rules. The notebook currently implements the first two pilot conditions; generation and CLIP are planned. Real data counts in the proposal are targets, not established facts.

## Evaluation
Damaged-class F1, precision, recall, PR-AUC and confusion matrix. Audit severity subgroups. Group related views before splitting. Generate from training sources only. Tune on validation, freeze all choices, then evaluate once on the held-out real test set. Repeat final comparisons across three seeds when feasible.

## Repository
- `notebooks/`: annotated data audit and baseline starter.
- `docs/`: schedule, protocol and sources.
- `scripts/check_notebook.py`: syntax and notebook structure check; does not train.
- `data/`: local images, excluded from Git.
- `outputs/`: local audit records, models and predictions, excluded from Git.
- `scripts/run_pilot_baseline.py`: current grouped feature-based classifier pilot.
- `scripts/generate_pilot.py`: experimental SDXL inpainting; see [generation review](docs/pilot_generation_review.md). Requires optional `diffusers`, `transformers`, `accelerate`, and `safetensors` packages.
- `reports/`: pilot findings and aggregate metrics; images, local paths and model binaries remain local.

Do not commit credentials, raw images, model weights or identifying shipping labels. Dataset licenses remain separate from project code. No code license has been chosen yet.

See [three-week plan](docs/MIDTERM_PLAN.md), [protocol](docs/EXPERIMENT_PROTOCOL.md), and [data sources](docs/DATA_SOURCES.md).

