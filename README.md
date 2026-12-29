# Visible punctures in cardboard parcels

**Does adding generated images to a fixed set of real training photos improve detection of visible holes on new real photos?** The experiment found a small, uncertain gain. A separate adaptation study improved detection on rendered boxes while increasing false alarms.

## Expanded study · 2,642 images

Fine-tuned SigLIP 2 reached **95.18%** balanced accuracy with 1,167 real photos and **95.35%** when we added 833 FLUX images. The paired difference was **+0.17 percentage points** (95% interval −0.41 to +0.82). All six runs missed the same seven punctures. The evidence does not establish a reliable improvement on real photos.

[Expanded results and error analysis](reports/puncture_v2/Expansion.md) · [All 21 runs](reports/puncture_v2/expansion_metrics.csv) · [Verify the comparison](scripts/puncture_v2/verify_expansion.py)

The follow-up reused the 184 real and 135 synthetic test images. The original experiment below remains the pre-specified evaluation. The download covers the original dataset only.

## Original results on 184 real test photos

| SigLIP 2 training | Balanced accuracy | Holes caught / 94 | False alarms / 90 |
|---|---:|---:|---:|
| 300 real, frozen encoder | 88.16% | 78 | 6 |
| 300 real + 300 FLUX, frozen encoder | 89.17% | 82 | 8 |
| 600 real, frozen encoder | 89.24% | 79 | 5 |
| 300 real + 300 FLUX, last block tuned | **93.57%** | **84** | **2** |

Frozen rows use seed 42. Tuned results averaged across seeds 42, 43 and 44 have identical counts. Balanced accuracy averages recall and specificity. The primary difference was **+1.02 percentage points** using unrounded scores (paired 95% interval −1.55 to +3.74). Adding images also increased optimization steps. The original study lacked a tuned real-only control, so the gain cannot be attributed to synthetic content alone.

![Real test confusion matrices](reports/puncture_v2/TestErrors.png)

## Download and rebuild the original dataset

[Download FLUX-892.zip](https://github.com/mozezaki/package-damage-genai/releases/download/dataset-v1/FLUX-892.zip) · [Release notes and checksum](https://github.com/mozezaki/package-damage-genai/releases/tag/dataset-v1)

The ZIP contains 444 punctured and 448 unpunctured synthetic images with labels and split assignments. Real photos may show shipping details, so download them directly from the original publishers.

To rebuild all 2,130 images, clone this repository and put the FLUX ZIP and these three ZIP exports in an `archives` folder at the repository root. Keep all four zipped.

| Source | Export format | Photos used |
| --- | --- | ---: |
| [Apizee DamagedPackages v10](https://universe.roboflow.com/apizedamagedboxes/apizee_damagedpackages/dataset/10) | COCO | 713 |
| [BoxCondition v1](https://universe.roboflow.com/ttttt-xe3am/boxcondition-sfato/dataset/1) | Folder | 387 |
| [Package V2 v4](https://universe.roboflow.com/abc-d9ezq/package-v2/dataset/4) | COCO | 138 |

Run [assemble_dataset.py](scripts/puncture_v2/assemble_dataset.py) from the repository root with Python 3.11 or newer. Use a new output directory.

```bash
python scripts/puncture_v2/assemble_dataset.py archives dataset
```

The script matches images by SHA-256 and restores the original splits of 1,488 training, 323 validation and 319 test images. Re-encoded photos will fail the hash check. The separate Parcel3D experiment is excluded.

## Verify the published results

From the repository root, run the following with Python 3.11 or later. It reads saved scores locally. NumPy enables the optional confidence interval check.

```sh
python scripts/puncture_v2/verify_results.py
```

The script checks the 2,130-image split, 17,864 decisions from 56 configurations, 112 metric rows and the follow-up across three seeds. It runs without a GPU or image downloads. [Reproduction instructions](docs/ReproduceFinal.md) explain the additional inputs for training. Original photos, model weights and private review tools are excluded.

## Original study design

- **Task.** Classify a single RGB photo. A visible through-tear counts as a hole. Crushing alone is negative. [Data and review decisions](docs/Labeling.md)
- **Data.** 1,238 real photos and 892 FLUX images generated from scratch. Grouped split of 1,488 training, 323 validation and 319 test images. [Cohort and validation](reports/puncture_v2/Validation.md)
- **Methods.** ConvNeXt V2, DINOv2 and SigLIP 2 with learned binary heads, last-block fine-tuning, text-only and prototype comparisons. [Evaluation protocol](docs/FinalEvaluation.md)
- **Evidence.** [Full test results](reports/puncture_v2/TestResults.md) · [Per-run metrics](reports/puncture_v2/test_metrics.csv) · [Error observations](reports/puncture_v2/ErrorAudit.csv)
- **Exploratory transfer.** On 72 held-out Parcel3D pairs, adding 130 matched pairs reached 88.66% balanced accuracy versus 64.35% with 260 extra ordinary FLUX images. Real accuracy fell 0.72 points. Only positives were edited, so editing artifacts may contribute. [Transfer study](reports/puncture_v2/ParcelTransfer.md)

## Related work

[Parcel3D](https://ieeexplore.ieee.org/document/10208450) studies shape reconstruction. [Kim and Lee](https://www.techscience.com/cmc/v80n1/57406/html) studied damage categories including holes with YOLO and StyleGAN3. This study tests training composition and transfer for binary puncture classification.

The [midterm snapshot](https://github.com/mozezaki/package-damage-genai/tree/3c24c70f261ffecf5cebfffd9a2737a40e478f7c) documents the earlier scope. Its experiments are separate from the final results.

