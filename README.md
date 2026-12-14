# Package GenAI: punctures versus surface distractions

Can targeted synthetic surface edits improve detection of visible cardboard punctures and through-tears compared with equal-budget generic augmentation?

## Midterm deliverables

**Main dataset v1 is prepared (5 December): 219 accepted images**, with 133 training, 43 validation and 43 reserved test images. The new real-only baseline got **41/43 validation predictions correct (95.35%)**, with one false alarm and one miss. Test images have not been evaluated. See the [main dataset report](docs/MAIN_DATASET_V1.md) and [baseline measurements](reports/main_dataset/v1/baseline_metrics.json).

On 13 December we compared 32 accepted generic edits and 32 targeted edits from the same 25 training photos, in separate runs. The real-only and two augmented models each got 41/43 correct with the same errors. Average precision was 0.9690, 0.9645 and 0.9625 respectively. The 43 test images remain reserved. [Comparison results](reports/main_dataset/flux_comparison/results.json). Earlier pilot results are clearly marked as historical.

Start with the [PDF presentation](slides/Package_GenAI_Midterm_preview.pdf) or download the [PowerPoint](slides/Package_GenAI_Midterm.pptx). There are 15 main slides and three backups.

- [Midterm report and ten-item evidence checklist](docs/MIDTERM_REVIEW.md): research question, three-paper comparison, EDA, results, errors and completion plan.
- [Speaker notes](slides/midterm_speaker_notes.md) and [oral-defense guide](docs/MIDTERM_DEFENSE.md).
- [Reproduction instructions](docs/REPRODUCE_MIDTERM.md).
- [Data provenance](docs/DATA_SOURCES.md), [labeling rules](docs/LABELING_GUIDE.md) and [experiment protocol](docs/EXPERIMENT_PROTOCOL.md).

## Historical pilot results

Same **82 real images, 66 source groups, three development folds** for both models.

| Model | Accuracy | Balanced accuracy | Puncture recall | False alarms / misses |
|---|---:|---:|---:|---:|
| Majority reference | 64.6% | 50.0% | 100.0% | 29 / 0 |
| Frozen ResNet18 + logistic regression | 78.0% | 72.1% | 92.5% | 14 / 4 |
| ResNet18 last-block fine-tuning | 79.3% | 75.4% | 88.7% | 11 / 6 |

Fine-tuning gets one additional image correct overall but misses two more punctures. This is preliminary evidence, not convincing superiority. **No synthetic images trained these models, and the pilot used development folds only.**

Eighteen traced generation trials produced five label-valid controls, nine rejected outputs, two hole prototypes and two provisionally accepted graphic edits preserving a real puncture. Those two edits share one source box. See the [generation evidence index](reports/README.md).

## Run the classifiers

Obtain the original dataset separately and preserve its folders under `data/raw/boxcondition_v1/`. The [reviewed manifest](reports/midterm/reviewed_manifest.csv) supplies revised labels, source hashes and groups. Do not substitute the original broad damage labels.

Install compatible PyTorch/torchvision, then run from the repository root:

```powershell
python -m pip install -r requirements.txt
python scripts/run_pilot_baseline.py --manifest reports/midterm/reviewed_manifest.csv --output outputs/pilot_baseline/run_01
python scripts/train_midterm_alternative.py
python scripts/demo_pilot.py --id 79
```

The demo requires the locally trained checkpoint and runs on CPU. First-time training may download ImageNet weights. See [full instructions](docs/REPRODUCE_MIDTERM.md) for data, generation and slide-building prerequisites.

## Repository map

| Folder | Contents |
|---|---|
| `docs/` | Midterm report, defense, reproduction, data and experiment policies |
| `scripts/` | Data inventory/audit, classifiers, CPU demo, generation/review and slide tools |
| `reports/midterm/` | Reviewed manifest, predictions, metrics, audit and charts |
| `reports/` | Generation recipes and dated experimental evidence |
| `slides/` | PowerPoint, PDF preview and speaker notes |
| `data/`, `outputs/` | Local-only source images, checkpoints, generated images and working files |

The target is a visible unintended hole/through-tear. Printing, dirt and tape alone are negative; crushing alone is not the target defect. This does not assess contents or shipping safety.

Midterm artifacts document progress against the [professor's requirements](https://www.apartsin.com/teaching/guides/midterm-presentation.html). Main dataset preparation and its baseline run are complete for v1. Presentation alignment is complete; oral rehearsal remains. The PDF is a raster preview; open the PowerPoint before presenting. Publisher metadata declares CC BY 4.0, but upstream ownership of individual stock photographs is not independently verified; raw images are not redistributed here.
