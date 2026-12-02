# Package Damage GenAI

Can targeted synthetic examples reduce confusion between visible cardboard tears/punctures and harmless tape, graphics, stickers, straps and manufactured openings?

**Status (2 December 2026):** GPU setup verified by Daniel; initial BoxCondition audit completed; 21 collected lookalike candidates inventoried. Labels and leakage groups remain under review. No trained-model results or generated training dataset yet. The proposed contribution still requires baseline evidence and related-work comparison.

**Current next step:** use [the labeling guide](docs/LABELING_GUIDE.md) and `scripts/prepare_candidate_review.py` to review the collected photographs. The original notebook is a broad-damage scaffold; do not run its training section with old labels for the revised task.

## Task
One RGB photograph of one cardboard package -> probability of a visible unintended tear or puncture (0 no visible target defect, 1 visible target defect). This does not assess hidden faces, structural strength or contents.

## Start
1. Install Python 3.11 or 3.12 and create a virtual environment.
2. Install a current CUDA-enabled PyTorch/torchvision build from https://pytorch.org/get-started/locally/ compatible with the RTX 5070 Ti. Verify a CUDA tensor operation before training.
3. Install the remaining packages: `python -m pip install -r requirements.txt`.
4. From this repository root, launch `python -m jupyterlab` and open `notebooks/01_data_audit_and_baseline.ipynb`.
5. Obtain the original BoxCondition export and place extracted images in `data/raw/boxcondition_v1/`. Keep source/license/version records.
6. Run inventory and review the generated CSV. Complete provenance and physical-box grouping before training.

The notebook resolves paths relative to this repository, including when launched from its notebooks directory. GPU-dependent code has not been tested in this session. Package versions are not locked yet; each actual run records its installed environment.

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
- `reports/`: explicitly reviewed, shareable results; none yet.

Do not commit credentials, raw images, model weights or identifying shipping labels. Dataset licenses remain separate from project code. No code license has been chosen yet.

See [three-week plan](docs/MIDTERM_PLAN.md), [protocol](docs/EXPERIMENT_PROTOCOL.md), and [data sources](docs/DATA_SOURCES.md).

