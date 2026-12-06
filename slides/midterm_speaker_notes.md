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

## 6. Main dataset v1: 219 accepted real images

45 seconds. 419 images were reviewed across the pilot and two new batches. 117 were held or uncertain; 83 of the remaining 302 were excluded during screening. This leaves 219 accepted images, 107 positives and 112 negatives. All decode and match source hashes; all are 640 by 640. The 300-image target was aspirational, not a course requirement.

## 7. Reserve real test data; keep related images together

40 seconds. Splits were fixed before model results. Conservative filename, perceptual and visual links approximate related boxes. They do not prove physical independence. All 75 retained pilot images and identified relatives stay in training. No recorded group crosses splits. Test images were labeled and screened but never evaluated by the model.

## 8. A reproducible real-only baseline

45 seconds. The feature extractor is pretrained and frozen. Only logistic regression is fitted, after fitting the scaler on training images. No synthetic examples or parameter search were used. Padding retains the whole photograph. Test rows are excluded before feature extraction.

## 9. 41 of 43 validation images classified correctly

50 seconds. Accuracy is 95.35 percent and balanced accuracy 94.88 percent. There is one false alarm and one missed puncture. A constant negative rule would get 65.12 percent. This is one small validation set, not final-test performance. It cannot be compared as a controlled improvement over the old 82-image pilot. No synthetic benefit has been measured.

## 10. Two errors suggest hypotheses, not causes

45 seconds. The miss shows a tear with tape and a complex scene. The false alarm shows printing and a folded or crushed corner. These contexts do not reveal where the model looked. Fourteen validation images have graphics, with one false alarm; the other 29 have one miss. Graphics are not established as the dominant problem. Do not change labels or discard errors after observing predictions.

## 11. Generate the distraction; preserve the real defect

45 seconds. Eighteen candidates across four traced batches. The hole-generation route failed in several ways. The promising alternative adds printed graphics to a real punctured source. The edit mask is above the protected tear; pixel equality is checked. Two variants share one source and are not training evidence.

## 12. Rejected outputs are part of the result

35 seconds. Four early positives had no hole. Some outputs looked like a miniature box; sharper source images still caused halos and changed lettering. We preserve failed trials and do not trust a prompt as a label. Counts cover the four reviewed batches only, not every historical attempt.

## 13. A completion plan based on the current evidence

45 seconds. These are internal dates, not an official final deadline. Daniel owns each task. The first main dataset and reserved test are now fixed. Then generate matched edits on both classes and compare equal budgets. Negative results are valid. The final task is the presentation and repository submission.

## 14. Historical pilot: a different dataset and protocol

Appendix. These results are historical: 82 images in three grouped folds, before main v1. They are not a second model on the new split. Do not interpret confidence intervals as full training uncertainty. This bootstrap resamples known groups from fixed out-of-fold predictions. The interval includes the uncertainty of sampling this collection, not new seeds or domain shift.

## 15. Scope, reproducibility and remaining limits

Appendix. Main results are reproducible with the original source files, reviewed manifest, fixed folds and scripts. Exact package versions are recorded. Remaining issues include source ownership, subjective labels, unknown physical identities, small sample size and only 43 reserved test images. Do not imply synthetic improvement has been established.

## 16. Sources and artifact map

Appendix. All paper results are attributed and not directly compared to our metrics. The midterm report contains the full comparison, error counts and dated plan. Slide images are illustrative excerpts from the attributed development dataset; source files are not packaged separately.