# Midterm speaker notes

## 1. Punctures or printed graphics?

Opening, 30 seconds. The goal is to detect visible holes and through-tears even when box appearance is distracting. We have measured real-image baselines and tested generation; synthetic benefit remains unproven.

## 2. A narrow target with a practical cost

40 seconds. Users are parcel-inspection operators. False positives cause extra inspections; false negatives miss visible defects. Neither prediction proves contents safety. A dent without a hole is negative for this task. Explicitly distinguish physical damage from our target label.

## 3. The proposal changed because the evidence changed

40 seconds. We narrowed all package damage to visible holes and tears. Prompted holes often failed, so the current promising route preserves real damage and generates nearby appearance. The contribution is the controlled comparison, not inventing synthetic data or logos.

## 4. Three papers shaped the method

50 seconds. These are scientific papers, not the industry motivation article. Kim and Lee directly address parcels; Parcel3D shows simulation and existing logo randomization; DefectFill shows that domain-specific defect synthesis needs more than a prompt. Full eight-field comparison is in the midterm report.

## 5. Reuse the methods; do not overclaim novelty

50 seconds. The results use different metrics and datasets and cannot be ranked against ours. Parcel3D already adds logos and labels. Our proposed contribution is an empirical targeted-versus-generic experiment on real photographs. Novelty is still a carefully bounded hypothesis.

## 6. The dataset is small, imbalanced and auditable

45 seconds. 139 hand-sorted candidates from the 3972-file BoxCondition export. All 139 match source hashes and decode; 33 uncertain plus 24 additional exclusions leave 82. Every candidate is 640x640. Publisher metadata declares CC BY 4.0; upstream stock-photo ownership is not independently verified. Do not call it 82 independent boxes.

## 7. The model sees pixels, not our folder names

35 seconds. Original broad damage labels were replaced by the reviewed puncture labels. Images are resized to 224 without cropping away edge damage, then normalized. Score values are not calibrated probabilities. All example images shown here are from the published development collection.

## 8. Two trained approaches, the same evaluation folds

45 seconds. The first classifier is genuinely trained logistic regression on frozen pretrained features. The alternative adapts the last residual block and head. Each held-out fold is predicted by a model trained on the other two. No validation-based checkpoint selection; eight fixed epochs. This is development CV with no final test.

## 9. A small gain, with a real tradeoff

50 seconds. Read the counts, not just accuracy. Fine-tuning gains one correct image, reducing false alarms by three but adding two misses. This is not compelling evidence of superiority. No generated image trained either model. Bootstrap interval is descriptive, and no deployment claim is justified.

## 10. Errors point to experiments, not proven causes

45 seconds. These are baseline errors; the category counts total 18. Crushed negatives dominate false alarms. Printed/taped and edge damage appear among misses. These are visible contexts and suspected mechanisms, not proof of model attention or evidence that graphics caused the mistake.

## 11. Generate the distraction; preserve the real defect

45 seconds. Eighteen candidates across four traced batches. The hole-generation route failed in several ways. The promising alternative adds printed graphics to a real punctured source. The edit mask is above the protected tear; pixel equality is checked. Two variants share one source and are not training evidence.

## 12. Rejected outputs are part of the result

35 seconds. Four early positives had no hole. Some outputs looked like a miniature box; sharper source images still caused halos and changed lettering. We preserve failed trials and do not trust a prompt as a label. Counts cover the four reviewed batches only, not every historical attempt.

## 13. A completion plan based on the current evidence

45 seconds. These are internal dates, not an official final deadline. Daniel owns each task. First strengthen the data and reserve untouched real evaluation data. Then generate matched edits on both classes and compare equal budgets. Negative results are valid. The final task is the presentation and repository submission.

## 14. Detailed metrics and uncertainty

Appendix. Do not interpret confidence intervals as full training uncertainty. This bootstrap resamples known groups from fixed out-of-fold predictions. The interval includes the uncertainty of sampling this collection, not new seeds or domain shift.

## 15. Scope, reproducibility and remaining limits

Appendix. Main results are reproducible with the original source files, reviewed manifest, fixed folds and scripts. Exact package versions are recorded. Remaining issues include source ownership, subjective labels, unknown physical identities, small sample size and lack of untouched test data. Do not imply synthetic improvement has been established.

## 16. Sources and artifact map

Appendix. All paper results are attributed and not directly compared to our metrics. The midterm report contains the full comparison, error counts and dated plan. Slide images are illustrative excerpts from the attributed development dataset; source files are not packaged separately.