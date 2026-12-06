# Midterm evidence and completion plan â€” 4 December 2026

Authority: https://www.apartsin.com/teaching/guides/midterm-presentation.html
This replaces our informal six-box readiness summary. It is an evidence map,
not a guarantee of a grade or proof of the presenter's understanding.

## Refined definition

Use case: assist a parcel-inspection operator with visible cardboard punctures
and through-tears. A false alarm creates unnecessary manual inspection; a miss
lets a visible defect pass. This system does not diagnose contents damage or
shipping safety. Input is one RGB photograph; output is a binary label and an
uncalibrated score. Negative means no visible target defect, not undamaged in
every possible sense. Crushing alone is outside the positive class.

The proposal covered broad package damage and diffusion-generated defects.
After label review and failed generation experiments, we narrowed the target
to visible holes/tears and began preserving real defects while generating
surface distractions. The proposed contribution is a controlled comparison of
targeted distractor augmentation versus equal-budget generic augmentation on
real, group-separated photographs. Adding logos or using synthetic parcels is
already established; this narrower comparison is a research hypothesis, not a
verified first-of-its-kind contribution.

Success criteria for the final experiment: compare balanced accuracy, puncture
recall, negative false-positive rate, precision, F1 and average precision on the
same real evaluation images. Report changes and uncertainty even if augmentation
does not help. No synthetic-data benefit has been measured so far.

## Three-paper comparison

| Paper | Task / method | Data | Metrics and reported result | Limitation and effect on this project |
|---|---|---|---|---|
| Kim & Lee, **YOLO-Based Damage Detection with StyleGAN3 Data Augmentation for Parcel Information-Recognition System** (2024) | Parcel appearance/status classification followed by YOLOv5m damage-type detection; StyleGAN3 + ADA augmentation | Simulated conveyor environment; 10,987 original status images + 2,776 generated damaged images; real-only validation | mAP 0.94 without the preceding appearance/status stages versus 0.98 with them; generation FID 58.50 | Private data and narrow environment. Establishes that parcel GAN augmentation is not new. Reuse real-only evaluation and report error types; our binary puncture task and targeted distractor comparison differ. |
| Naumann et al., **Parcel3D: Shape Reconstruction From Single RGB Images for Applications in Transportation Logistics** (CVPR Workshops 2023) | CubeRefine R-CNN combines cuboid estimation and mesh refinement; simulated physical deformation with randomized textures, logos and labels | Over 13,000 synthetic scenes from 66 asset groups; real cuboid parcel data | Box/Mesh AP, Chamfer distance, normal consistency. CubeRefine Mesh AP50: 70.7 on synthetic damaged parcels; 32.3 on real intact parcels (different subsets, not a matched effect) | Real quantitative evaluation lacked damaged-parcel annotations. It already adds logos: that alone is not our novelty. Reuse asset-group separation; avoid a costly 3D pipeline and assess real photographs. |
| Song et al., **DefectFill: Realistic Defect Generation with Inpainting Diffusion Model for Visual Inspection** (CVPR 2025) | SD2 inpainting with LoRA, defect/object/attention losses and low-fidelity filtering | MVTec AD; one-third of defect image-mask pairs for learning; 10 objects quantified; VisA qualitative examples | KID, IC-LPIPS, classification accuracy and localization AUROC/AP/F1/PRO. Bottle localization AP 0.96 versus reproduced AnomalyDiffusion 0.91 | Needs reference defects and masks; weaker on global structural changes. Motivates explicit masks and output rejection. Our off-the-shelf SDXL is not DefectFill; preserving real damage avoids claiming its capabilities. |

Primary sources, consulted 4 December 2026:

1. https://www.techscience.com/cmc/v80n1/57406/html â€” sections 3â€“5, Tables 7â€“10.
2. https://openaccess.thecvf.com/content/CVPR2023W/VISION/papers/Naumann_Parcel3D_Shape_Reconstruction_From_Single_RGB_Images_for_Applications_in_CVPRW_2023_paper.pdf â€” sections 3â€“5, Tables 1â€“2; full PDF inspected locally.
3. https://arxiv.org/html/2503.13985v2 â€” sections 3â€“4, Tables 1â€“3 and limitations.

Industry context (not counted among the three papers): Amazon Science's
2022 article documents damage-like printed graphics as an inspection challenge:
https://www.amazon.science/latest-news/the-surprisingly-subtle-challenge-of-automating-damage-detection
This motivates the question; it does not prove our classifier's errors are
caused by graphics. Cross-paper metrics are not directly comparable to our accuracy.

## Dataset, EDA and provenance

Source: BoxCondition v1, publisher account `ttttt`, via Roboflow:
https://universe.roboflow.com/ttttt-xe3am/boxcondition-sfato/dataset/1
Local export README identifies version 20 April 2025 and export 30 November 2026,
and declares CC BY 4.0. This is publisher metadata, not verification of upstream
ownership of every web/stock photograph. Some images contain watermarks. Keep
raw data local; retain publisher attribution and disclose this limitation.

The local original export contains 3,972 files, 3,970 exact unique hashes, with
broad damaged/undamaged labels. These labels are not valid unchanged for punctures.
Daniel selected and sorted 139 images; all 139 match original export bytes.
All are 640x640, all decode successfully, and none are exact duplicates within
the pilot. Thirty-three uncertain labels are intentionally missing, not guessed.
An additional 24 ambiguous/opened/multi-box examples are held aside. The retained
82 images comprise 29 negatives and 53 positives in 66 conservative source groups.

Interpretation: positives are 64.6% of retained images, so accuracy alone can be
misleading. Use class weighting and balanced accuracy. Rotated/alternate views
require grouped splits. Four rotation/mirror pHash candidate pairs (distance <=8)
are kept within the same group, with zero candidate pairs across evaluation folds.
Manual grouping also joins known scene/box families. These checks do not prove
that every physical box identity is known. All examples have already been used
for development; no untouched final test set exists yet.

Each of three folds serves once as evaluation, with 28/27/27 images; respective
negative/positive counts are 10/18, 9/18, and 10/17. The other two folds train the
model. Original export split names are recorded for provenance but are not used
as the new task's split. Nothing outside these 82 images trained the classifier.
Portable reviewed labels, paths, checksums and fixed folds are published in
`reports/midterm/`; source files must be obtained separately.

## Baselines and initial alternative

1. Majority-class reference: predicts the training-fold majority; 64.6% accuracy,
   50.0% balanced accuracy, and all negatives falsely flagged.
2. Frozen ImageNet ResNet18 -> 512 features -> training-fold StandardScaler ->
   balanced logistic regression, C=1, max_iter=2000, threshold 0.5.
3. ImageNet ResNet18 with last block/head fine-tuned: 8 fixed epochs, AdamW,
   lr=1e-4, weight decay=1e-4, batch 16, class-weighted cross entropy, frozen batch
   normalization statistics, horizontal flip and mild brightness augmentation.

Both learned approaches use the same images/folds and pad-to-square, 224x224
resize, ImageNet normalization. The original images are square, so no extra pad
is needed for this dataset. No validation-based checkpoint selection was used.
The comparison changes model adaptation and augmentation together, so it cannot
isolate which change caused any difference. Scores are uncalibrated.

| Model | Accuracy | Balanced accuracy | Precision | Puncture recall | F1 | FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| Majority | 64.6% | 50.0% | 64.6% | 100.0% | 78.5% | 29 / 0 |
| Frozen features + logistic regression | 78.0% | 72.1% | 77.8% | 92.5% | 84.5% | 14 / 4 |
| Last-block fine-tuning | 79.3% | 75.4% | 81.0% | 88.7% | 84.7% | 11 / 6 |

Fine-tuning gains one correct image overall. It reduces false alarms by three
and increases missed punctures by two. This is a modest development tradeoff,
not convincing evidence of superiority. One small collection and one training
seed per fold do not support deployment or broad generalization claims.

## Error analysis

The baseline's 18 errors were inspected. The following mutually exclusive
primary categories describe visible context; causes are hypotheses, not proven
attention mechanisms. IDs refer to the frozen reviewed manifest.

| Error category | IDs / frequency | Suspected mechanism | User impact / next check |
|---|---|---|---|
| FP: crushed/deformed without a clear through-hole | 0,1,4,9,21,31,33,38 / 8 | Broad damage appearance may dominate the narrow target | Unneeded inspection; retain clearly labeled crushed negatives |
| FP: taped/creased surfaces | 3,5,28,32 / 4 | Edges or dark seams may resemble tears | Unneeded inspection; match surface distractions across both labels |
| FP: small box in cluttered scene | 6 / 1 | Resizing reduces object detail; background may matter | Unneeded inspection; compare a controlled object crop |
| FP: graphic/stock-image appearance | 13 / 1 | Appearance/source cues may matter | Inspect matched printed/unprinted controls; cannot infer causation from one image |
| FN: printed or taped damage | 65,87 / 2 | Target may blend with surface context | Missed defect; protect real damage while varying adjacent appearance |
| FN: corner or side tear | 69,79 / 2 | Localization, edge placement or low-resolution features may matter | Missed defect; preserve whole-image view and compare higher resolution |

The fine-tuned model's per-image predictions and confusion matrix are retained,
including regressions. The error categories above are explicitly for the frozen
baseline, not silently reused as a count of fine-tuned errors.

## Generation evidence

Four traced batches contain 18 candidates: five label-valid intact controls,
nine rejections, two hole prototypes and two preserved-damage graphic variants
that passed provisional visual review. None trained either reported classifier.
Failures include no hole, miniature-box geometry, halos and altered lettering.
The later strategy generates surface designs while preserving real punctures.
All reviewed batches record prompts, seed, model revision, masks, output hashes,
software versions and acceptance reasons. Outside-mask pixels and protected
damage are checked exactly relative to the resized source. The two visually
accepted graphic variants are not two independent boxes.

## Completion plan (internal targets, not official course deadlines)

| Task | Owner | Target date | Expected output | Risk | Fallback |
|---|---|---|---|---|---|
| Expand source/group/attribute audit and reserve untouched real test data | Daniel | 7 Dec 2026 | Locked manifest and provenance notes | Too few independent designs | Report grouped development CV only; no unseen-design claim |
| Generate matched generic/targeted edits on both labels | Daniel | 9 Dec 2026 | 20â€“30 reviewed candidates per method, logs | Artifacts or poor acceptance | Preserve real damage and restrict edit types; report negative feasibility results |
| Compare real-only/generic/targeted under matched budgets | Daniel | 12 Dec 2026 | Same-fold metrics, seeds, error tables | Small or unstable changes | Report uncertainty and no-benefit result honestly |
| Freeze decisions and evaluate untouched real images | Daniel | 15 Dec 2026 | Final test report if a valid test set exists | Group leakage or insufficient test data | Defer claims; keep evaluation explicitly exploratory |
| Prepare final presentation and repository submission | Daniel | 18 Dec 2026 | Aligned PPT, code, figures and reproducibility notes | Date or scope changes | Update these internal targets once the official final date is known |

## Official midterm submission checklist

- [x] Refined definition and proposal changes â€” this report, slides 2â€“3.
- [x] Three scientific papers in a comparison table â€” above, slides 4â€“5.
- [x] Main task-specific dataset prepared - v1 has 219 accepted images and locked 133/43/43 train/validation/test splits. See MAIN_DATASET_STATUS.md.
- [x] EDA performed and interpreted â€” audit figures and interpretation above.
- [x] Credible baseline implemented/evaluated â€” runnable baseline and predictions.
- [x] Measurable initial results in tables and charts â€” metrics and comparison figures.
- [x] Errors grouped with likely causes, frequency and possible remedies â€” table above.
- [x] Trained/fine-tuned model planned or under way â€” both logistic regression and last-block fine-tuning actually trained.
- [x] Concrete data/input-output/error examples â€” PPT and saved example figures.
- [x] Completion plan with owner, dates, scope, risk and fallback â€” above.

The presentation is aligned with main dataset v1 as of 6 December. Numerical sections here remain a historical pilot record; use MAIN_DATASET_V1.md for current results. Oral defense still requires Daniel to understand
and verify the material. Use `docs/MIDTERM_DEFENSE.md`; do not claim rehearsal
or independent understanding has been completed by the assistant.
