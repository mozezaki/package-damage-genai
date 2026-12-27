# Package punctures | Validation study

This comparison uses a frozen image encoder and a learned two-class head. All models use their pretrained image processors at 224 × 224, five epochs, AdamW at 0.001, batch size 8, seed 42 and threshold 0.5. The test partition remains reserved.

## Dataset composition

One visually confirmed duplicate was excluded from 2,131 reviewed files. Each row below counts images. The positive class requires a visible through-hole. A crushed box without a hole is negative.

| Source | No hole | Hole | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|
| Apizee | 251 | 462 | 500 | 107 | 106 |
| BoxCondition | 236 | 151 | 270 | 59 | 58 |
| FLUX20 | 10 | 10 | 12 | 4 | 4 |
| FLUX200 | 97 | 98 | 135 | 30 | 30 |
| FLUX300 | 148 | 140 | 202 | 42 | 44 |
| FLUX400 | 193 | 196 | 272 | 60 | 57 |
| PackageV2 | 122 | 16 | 97 | 21 | 20 |
| Total | 1057 | 1073 | 1488 | 323 | 319 |

Apizee has 462 positives in 713 images, while PackageV2 has 16 in 138. Source-specific patterns could influence predictions. The synthetic pool includes 191 punctured and 208 unpunctured crushed boxes. Crush status is missing for 834 real images.

The split preserves historical assignments for retained images. Related filenames, likely capture bursts, within-batch FLUX scenes and perceptual matches stay together. The screen used a 64-bit perceptual hash with quarter turns and Hamming distance up to eight. It found 32 candidate pairs. Grouping is conservative and cannot guarantee distinct physical boxes.

## Validation results

The first three conditions use 600 training images each, evenly split by label. Mixed uses 300 real and 300 synthetic images. Control uses exactly the 300 real images in mixed. The control comparison also changes the number of optimizer steps.

Balanced accuracy averages sensitivity and specificity. Recall measures detected punctures. False alarms count intact or crushed negatives predicted as punctured.

| Encoder | Training | Real balanced accuracy | Real recall | Real F1 | False alarms / 92 | Misses / 95 | Synthetic balanced accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| dino | real | 92.60% | 87.37% | 92.22% | 2 | 12 | 99.26% |
| dino | synthetic | 80.10% | 87.37% | 81.77% | 25 | 12 | 100.00% |
| dino | mixed | 93.12% | 88.42% | 92.82% | 2 | 11 | 100.00% |
| dino | control | 91.04% | 83.16% | 90.29% | 1 | 16 | 100.00% |
| convnext | real | 88.84% | 84.21% | 88.40% | 6 | 15 | 95.59% |
| convnext | synthetic | 72.66% | 76.84% | 74.11% | 29 | 22 | 100.00% |
| convnext | mixed | 85.60% | 83.16% | 85.41% | 11 | 16 | 99.26% |
| convnext | control | 87.18% | 86.32% | 87.23% | 11 | 13 | 94.12% |
| siglip | real | 93.14% | 87.37% | 92.74% | 1 | 12 | 99.26% |
| siglip | synthetic | 81.25% | 83.16% | 81.87% | 19 | 16 | 100.00% |
| siglip | mixed | 94.12% | 93.68% | 94.18% | 5 | 6 | 100.00% |
| siglip | control | 91.56% | 84.21% | 90.91% | 1 | 15 | 99.26% |

## Effect of synthetic training images on real validation

Changes are in percentage points of balanced accuracy. The paired 95% intervals use 5,000 resamples of real validation groups. They reflect validation sampling uncertainty for these fitted models. Training variation requires repeated seeds.

| Model | Comparison | Change | 95% interval |
|---|---|---:|---:|
| dino | mixed minus real | +0.53 | -1.70 to +2.89 |
| dino | mixed minus control | +2.09 | -0.41 to +4.82 |
| convnext | mixed minus real | -3.24 | -7.51 to +0.69 |
| convnext | mixed minus control | -1.58 | -5.06 to +1.95 |
| siglip | mixed minus real | +0.98 | -2.25 to +4.33 |
| siglip | mixed minus control | +2.56 | -1.06 to +6.37 |

## False alarms on confirmed crushed negatives

| Model | Training | Real | Synthetic |
|---|---|---:|---:|
| dino | real | 0 / 5 | 0 / 32 |
| dino | synthetic | 1 / 5 | 0 / 32 |
| dino | mixed | 0 / 5 | 0 / 32 |
| dino | control | 0 / 5 | 0 / 32 |
| convnext | real | 0 / 5 | 1 / 32 |
| convnext | synthetic | 3 / 5 | 0 / 32 |
| convnext | mixed | 1 / 5 | 1 / 32 |
| convnext | control | 1 / 5 | 3 / 32 |
| siglip | real | 1 / 5 | 0 / 32 |
| siglip | synthetic | 0 / 5 | 0 / 32 |
| siglip | mixed | 1 / 5 | 0 / 32 |
| siglip | control | 1 / 5 | 0 / 32 |

Only five real validation negatives have confirmed crushing. Results for that subgroup are exploratory. Unknown status is excluded from these denominators.

## Last-block fine-tuning

SigLIP 2 with mixed training led the frozen comparison on real balanced accuracy. These runs unfreeze its last vision transformer block at a learning rate of 0.00001. The head stays at 0.001. The same 600 images are used each time. The seeds vary initialization and shuffle order.

| Seed | Real balanced accuracy | Real recall | False alarms | Misses | Synthetic balanced accuracy |
|---|---:|---:|---:|---:|---:|
| 42 | 95.79% | 91.58% | 0 | 8 | 99.26% |
| 43 | 95.25% | 91.58% | 1 | 8 | 99.26% |
| 44 | 95.79% | 91.58% | 0 | 8 | 99.26% |

Mean real balanced accuracy was 95.61% with a sample standard deviation of 0.31 percentage points. Only seed 42 has a directly matched frozen run.

## Interpretation

With SigLIP 2, replacing half of the real training examples with synthetic images reduced missed punctures from 12 to 6 and increased false alarms from 1 to 5. All paired intervals include zero. These results do not establish a consistent benefit from synthetic data.

Each synthetic-only model scored 100% on synthetic validation but only 73% to 81% on real photos. Synthetic performance alone would overstate practical performance. The test set should stay reserved until the model and decision threshold are fixed.

## Reproducibility

Manifest SHA-256  54e4a169937b27c7ae2816fab3a2235b151543e7da8fc04cfbaa7fc009b9166f

- facebook/dinov2-base at f9e44c814b77203eaa57a6bdbbd535f21ede1415
- facebook/convnextv2-tiny-1k-224 at f4db009e63145e02b3c075aa64d90ce41bcca4b1
- google/siglip2-base-patch16-224 at 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2
