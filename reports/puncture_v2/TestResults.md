# Visible punctures | Held-out results

**The data do not establish a consistent augmentation benefit.** Adding 300 FLUX images to the same 300 real photos increased frozen SigLIP 2 balanced accuracy from 88.16% to 89.17%. The paired difference was +1.02 percentage points before rounding. Its 95% interval ranged from −1.55 to +3.74 points. The larger run also used 375 optimizer steps versus 190.

On 94 punctured and 90 unpunctured real photos the mixed model caught four more holes and raised two more false alarms. At equal training size, replacing 300 of 600 real examples with FLUX changed balanced accuracy from 89.24% to 89.17%. Only 250 real photos overlapped between those draws.

**The proposed fine-tuned SigLIP 2 had the highest observed real balanced accuracy, 93.57%.** Its matched seed 42 result exceeded frozen mixed training by 4.40 points. No fine-tuned real-only control was run, so this does not isolate a synthetic-data effect. DINOv2 trained on 600 real photos was the strongest frozen result at 92.48%.

## Test comparison across all methods

Balanced accuracy (BA) is the mean of recall and specificity. Higher is better except for the false-positive rate (FPR). The last three columns use real photos. The real and FLUX sets contain 184 and 135 images, respectively.

| Encoder | Training or support | Runs | Real BA (%) | FLUX BA (%) | Recall (%) | FPR (%) | F1 (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| DINOv2 | 300 real | 1 | 91.93 | 98.46 | 88.30 | 4.44 | 91.71 |
| DINOv2 | 600 real | 1 | 92.48 | 99.23 | 88.30 | 3.33 | 92.22 |
| DINOv2 | 300 real + 300 FLUX | 1 | 91.88 | 100.00 | 90.43 | 6.67 | 91.89 |
| DINOv2 | 600 FLUX | 1 | 86.28 | 100.00 | 92.55 | 20.00 | 87.44 |
| ConvNeXt V2 | 300 real | 1 | 86.47 | 90.55 | 84.04 | 11.11 | 86.34 |
| ConvNeXt V2 | 600 real | 1 | 87.58 | 90.11 | 84.04 | 8.89 | 87.29 |
| ConvNeXt V2 | 300 real + 300 FLUX | 1 | 86.47 | 99.23 | 84.04 | 11.11 | 86.34 |
| ConvNeXt V2 | 600 FLUX | 1 | 72.21 | 100.00 | 75.53 | 31.11 | 73.58 |
| SigLIP 2 | 300 real (baseline) | 1 | 88.16 | 99.23 | 82.98 | 6.67 | 87.64 |
| SigLIP 2 | 600 real | 1 | 89.24 | 99.23 | 84.04 | 5.56 | 88.76 |
| SigLIP 2 | 300 real + 300 FLUX (augmentation) | 1 | 89.17 | 100.00 | 87.23 | 8.89 | 89.13 |
| SigLIP 2 | 600 FLUX | 1 | 82.60 | 100.00 | 82.98 | 17.78 | 82.98 |
| SigLIP 2 | Mixed, last block tuned (proposed, best) | 3 | 93.57 ± 0.00 | 100.00 ± 0.00 | 89.36 | 2.22 | 93.33 |
| SigLIP 2 | 5 real + 5 FLUX per class | 10 | 80.99 ± 2.93 | 98.40 ± 0.99 | 77.87 | 15.89 | 80.66 |
| SigLIP 2 | 10 real per class | 10 | 78.20 ± 2.83 | 91.16 ± 8.01 | 78.51 | 22.11 | 78.54 |
| SigLIP 2 | 5 real per class | 10 | 77.45 ± 5.35 | 86.91 ± 12.32 | 77.23 | 22.33 | 77.92 |
| SigLIP 2 | 10 FLUX per class | 10 | 79.61 ± 2.36 | 98.79 ± 1.09 | 67.66 | 8.44 | 76.86 |
| SigLIP 2 | Text only | 1 | 79.74 | 99.23 | 61.70 | 2.22 | 75.32 |

Each row shows a single run or the mean across all runs. ± gives the sample SD in points across three training seeds or ten support draws. Zero observed seed variation in BA does not imply certainty on new photos. The primary interval separately resampled 146 real image groups 5,000 times, with no draws skipped.

![Real test confusion matrices](TestErrors.png)

Counts use the matched seed 42 runs. Rows give reviewed truth and columns give predictions. A missed hole is in the bottom left.

## Crushed boxes and generalization

In the real test set, the fine-tuned seed 42 model flagged 1 of 10 confirmed crushed negatives and 0 of 17 confirmed intact negatives. The other 63 negatives have unknown crush status. Both frozen control and mixed models flagged 2 of 10 crushed negatives and 1 of 17 intact negatives. The small annotated subgroup limits conclusions about deformation. On FLUX the tuned model flagged 0 of 31 crushed and 0 of 39 intact negatives.

For SigLIP 2, training only on generated images reached 100% on FLUX but 82.60% on real images. This gap is consistent with easier generated examples or source-specific cues. It does not identify a cause.

## Verification

The evaluator reproduced all 56 validation configurations with zero score difference. The initial loader failed before any test inference and was corrected to match the training layer lookup. All 17,864 final scores were checked for roster coverage, labels and decision thresholds. No test results were used to select checkpoints.

[Protocol](../../docs/FinalEvaluation.md) · [Per-run metrics](test_metrics.csv) · [Means and variation](test_summary.csv) · [Audit](test_audit.json)

## Real test errors by source

The seed 42 fine-tuned model missed 7 of 23 BoxCondition punctures, 1 of 69 Apizee punctures and both PackageV2 punctures. Both false alarms came from the 35 BoxCondition negatives. There were no false alarms among 37 Apizee or 18 PackageV2 negatives. Two PackageV2 positives cannot support a stable recall estimate.

Visual inspection of all 12 errors found narrow edge tears, partially covered openings and heavily folded corners. Some examples with raised flaps may conflict with the closed-carton policy. These observations suggest possible failure modes, not established causes. Original labels and all test results were retained.
