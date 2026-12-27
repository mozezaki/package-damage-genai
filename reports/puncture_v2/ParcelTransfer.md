# SigLIP 2 | Parcel3D transfer study

**Adding Parcel3D pairs improved balanced accuracy on held-out renders by 24.31 percentage points compared with adding the same number of ordinary FLUX images.** The model caught more tears but also raised more false alarms. On real photos, it missed one additional puncture in every run. The original mixed model remains the preferred choice for real photos.

Each row averages three runs with seeds 42, 43 and 44. Both correct counts pairs where the original and the edited image were classified correctly. Values are percentages except for pair counts.

| Evaluation | Training | Balanced accuracy | Recall | False alarms | Both correct / 72 |
|---|---|---:|---:|---:|---:|
| parcel | baseline | 65.28 | 31.94 | 1.39 | 22.3 |
| parcel | flux | 64.35 | 29.63 | 0.93 | 21 |
| parcel | parcel | 88.66 | 87.04 | 9.72 | 55.7 |
| real | baseline | 93.57 | 89.36 | 2.22 | - |
| real | flux | 93.57 | 89.36 | 2.22 | - |
| real | parcel | 92.85 | 88.30 | 2.59 | - |
| synthetic | baseline | 100.00 | 100.00 | 0.00 | - |
| synthetic | flux | 100.00 | 100.00 | 0.00 | - |
| synthetic | parcel | 100.00 | 100.00 | 0.00 | - |

## Matched differences in balanced accuracy

Percentage points with approximate 95% paired bootstrap intervals. Resample whole Parcel3D base models or original dataset groups 10,000 times, averaging predictions for correctness over the same three seeds. Intervals reflect evaluation sampling only. Shared textures across evaluation models may still correlate errors.

- parcel, parcel minus baseline = +23.38 pp [+19.91, +27.78]
- parcel, parcel minus flux = +24.31 pp [+20.89, +28.91]
- real, parcel minus baseline = -0.72 pp [-2.03, +0.00]
- real, parcel minus flux = -0.72 pp [-2.04, +0.00]
- synthetic, parcel minus baseline = +0.00 pp [+0.00, +0.00]
- synthetic, parcel minus flux = +0.00 pp [+0.00, +0.00]

## Protocol

The baseline uses 300 real photos and 300 FLUX images. Flux adds 260 more balanced FLUX images. Parcel adds 130 original/tear pairs instead. Both additions use 860 images, five epochs, batch size eight and AdamW. The last vision block uses a learning rate of 0.00001 and the head uses 0.001. The decision threshold stays at 0.5.

Of 229 AI-screened pairs, 130 trained the model, 72 tested it and 27 were excluded to prevent shared base models or textures across splits. The 72 pairs include 35 intact and 37 deformed originals. The test also includes the previous 184 real photos and 135 FLUX images. No changes were made to the original test split or checkpoints.

This is exploratory. Prior results were visible before designing this study. Only positive Parcel3D examples underwent editing, so a model might learn editing artifacts. A fresh independent real-photo set is needed to confirm generalization.

## Intact versus deformed originals

Rates are percentages averaged across three seeds. Recall is measured on edits and false alarms on matching originals.

| Condition | Pairs | Training | Recall | False alarms |
|---|---:|---|---:|---:|
| intact | 35 | baseline | 36.19% | 0.00% |
| intact | 35 | flux | 32.38% | 0.00% |
| intact | 35 | parcel | 82.86% | 4.76% |
| deformed | 37 | baseline | 27.93% | 2.70% |
| deformed | 37 | flux | 27.03% | 1.80% |
| deformed | 37 | parcel | 90.99% | 14.41% |
