# Package GenAI midterm review · 13 December 2026

[Course guide](https://www.apartsin.com/teaching/guides/midterm-presentation.html) · [Presentation](../slides/Package_GenAI_Midterm_preview.pdf) · [Speaker notes](../slides/midterm_speaker_notes.md)

All three training conditions produced identical decisions on 43 real validation images. The targeted edits did not improve detection in this run.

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
| Song et al., **DefectFill: Realistic Defect Generation with Inpainting Diffusion Model for Visual Inspection** (CVPR 2025) | SD2 inpainting with LoRA, defect/object/attention losses and low-fidelity filtering | MVTec AD; one-third of defect image-mask pairs for learning; 10 objects quantified; VisA qualitative examples | KID, IC-LPIPS, classification accuracy and localization AUROC/AP/F1/PRO. Bottle localization AP 0.96 versus reproduced AnomalyDiffusion 0.91 | Needs reference defects and masks; weaker on global structural changes. Motivates explicit masks and output rejection. We used SDXL for early trials and FLUX for the reviewed batch. Both require manual inspection. |

Primary sources, consulted 4 December 2026:

1. https://www.techscience.com/cmc/v80n1/57406/html â€” sections 3â€“5, Tables 7â€“10.
2. https://openaccess.thecvf.com/content/CVPR2023W/VISION/papers/Naumann_Parcel3D_Shape_Reconstruction_From_Single_RGB_Images_for_Applications_in_CVPRW_2023_paper.pdf â€” sections 3â€“5, Tables 1â€“2; full PDF inspected locally.
3. https://arxiv.org/html/2503.13985v2 â€” sections 3â€“4, Tables 1â€“3 and limitations.

Industry context (not counted among the three papers): Amazon Science's
2022 article documents damage-like printed graphics as an inspection challenge:
https://www.amazon.science/latest-news/the-surprisingly-subtle-challenge-of-automating-damage-detection
This motivates the question; it does not prove our classifier's errors are
caused by graphics. Cross-paper metrics are not directly comparable to our accuracy.


## Real data and exploratory analysis

BoxCondition v1 from ttttt on Roboflow supplied the images. The export declares CC BY 4.0. Upstream ownership remains unverified. [Data provenance](DATA_SOURCES.md) and [label rules](LABELING_GUIDE.md) document the scope. We reviewed 419 images, held 117 uncertain cases and excluded 83 more during screening. All 219 retained photos decode at 640 × 640, have a binary label and have distinct file hashes.

| Split | No puncture | Puncture | Images | Related-image groups |
|---|---:|---:|---:|---:|
| Training | 56 | 77 | 133 | 82 |
| Validation | 28 | 15 | 43 | 43 |
| Reserved test | 28 | 15 | 43 | 38 |

The training imbalance motivated class weights and balanced accuracy. We kept likely relatives together using filename, similarity and visual evidence. All retained pilot images stayed in training. No recorded group spans splits, but similarity can merge unrelated boxes or miss relatives. Of 144 images with surface annotations, 57 have graphics, 102 tape and 8 marks. The other 75 lack these tags. Unknown tags cannot serve as negatives. See the [data audit](MAIN_DATASET_V1.md).

## Generation and manual review

Earlier SDXL runs produced missing holes, halos and implausible edits. We changed the task to editing the surface around existing real damage. FLUX.2 klein 4B used 4 steps, guidance 1.0 and 1024-square output. Each of 50 training photos (25 per class) yielded two pairs sharing the source and random seed within each pair. Manual review screened for realistic visible edits and preserved damage. Full-image editing can change other details.

| Edit | Accepted | Rejected | Acceptance |
|---|---:|---:|---:|
| Generic wear | 39 | 61 | 39% |
| Printed graphics | 35 | 5 | 87.5% |
| Tape | 29 | 11 | 72.5% |
| Straps | 6 | 14 | 30% |

Of 109 accepted edits, 45 lacked an accepted partner. The comparison retained 32 complete pairs from 25 original photos. Each arm added 23 negative and 9 positive examples. Selection favors easier edits, especially negatives. Some generic edits barely changed the surface and some straps wrapped incorrectly. Rejection reasons were incomplete, so category totals count all failures regardless of cause. Before scaling up, try more visible generic surface changes and check strap continuity.

## Initial comparison on real validation images

Use the complete RGB frame, resize to 224 × 224 and normalize by ImageNet statistics. Extract 512 frozen ResNet18 features, fit a fresh training-only StandardScaler and train balanced logistic regression for each condition (C = 1, seed 42, maximum 2,000 iterations, threshold 0.5). Same validation rows for all conditions. No test photographs entered feature extraction.

| Training | Images | Accuracy | Balanced accuracy | Puncture recall | Average precision |
|---|---:|---:|---:|---:|---:|
| Real only | 133 | 95.35% | 94.88% | 93.33% | 0.9690 |
| Real + generic | 165 | 95.35% | 94.88% | 93.33% | 0.9645 |
| Real + targeted | 165 | 95.35% | 94.88% | 93.33% | 0.9625 |

Each model had 27 true negatives, 14 true positives, one false alarm and one miss. Puncture precision and F1 both reached 93.33%. Average precision measures ranking over thresholds and fell slightly with augmentation. With only 15 positives, a single changed prediction moves recall by 6.7 percentage points. A single split and selected pairs cannot establish equivalence or a general effect.

![Validation recall](../reports/midterm/validation_recall.png)

[Measured results](../reports/main_dataset/flux_comparison/results.json) · [Individual predictions](../reports/main_dataset/flux_comparison/predictions.csv) · [Comparison script](../scripts/compare_flux.py)

## All validation errors and representative successes

The first two validation records are correct. The baseline scored source_1995 at 0.913 for a puncture and source_3887 at 0.0004 for a negative. Slides 8 and 11 show photos and both failures. Scores are uncalibrated.

| Failure | Frequency and evidence | Possible explanation | Operator impact | Experiment to try |
|---|---|---|---|---|
| Missed tear, source_1999 | 1/15 positives, baseline score 0.124 | Tape and clutter may obscure local detail after resizing | Visible damage passes inspection | Compare local crops with the full frame |
| False alarm, source_0559 | 1/28 negatives, baseline score 0.940 | Print and a folded corner may resemble a hole | Unnecessary inspection | Include more intact printed boxes and track false alarms |

There was one false alarm in 14 graphics-tagged images and one miss in 29 others. These observations do not establish causation. No images were removed based on prediction errors.

## Internal completion schedule for December 2026

| Task | Owner | Due | Output | Risk | Fallback |
|---|---|---|---|---|---|
| Audit group links and edit balance | Daniel | 15 Dec | Source audit | Unclear box identity | Keep suspected relatives together |
| Repeat matched fine-tuning across seeds | Daniel | 18 Dec | Comparison table | Unstable training | Retain frozen features with fitted classifier |
| Review errors and freeze evaluation | Daniel | 20 Dec | Metrics and decision rule | Sparse subgroups | Give counts and avoid subgroup claims |
| Evaluate frozen method once on reserved photos | Daniel | 22 Dec | Test results and uncertainty | Leakage discovered | Defer test claims |
| Prepare final presentation and submit repository | Daniel | 24 Dec | Slides, code, reproducible outputs | Environment issues | Include saved predictions and demonstration |

## Ten-item evidence map

| Course item | Slides |
|---|---|
| Refined task and changes | 1–3 |
| Three scientific papers compared | 4–5 and full table above |
| Main dataset | 6–7 |
| EDA and implications | 6–7, 13 |
| Baseline and configuration | 8–10 |
| Initial metrics and graphs | 10, 13–14 |
| Error categories and mitigations | 11, 13 and error table above |
| Trained model and fine-tuning plan | 9, 14–16 |
| Examples of data, inputs, outputs and errors | 8, 11–13 |
| Completion plan with dates and owner | 15 |
