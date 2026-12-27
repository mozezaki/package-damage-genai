# Final evaluation protocol | Package puncture classification

December 26, 2026. Decisions made after validation and before final test inference. This is an internal protocol, not an independent preregistration.

## R04 | Decisions

**Primary question.** Does adding 300 generated photos to 300 real training photos improve recognition of visible through-holes on held-out real photos?

**Primary comparison.** Use the frozen SigLIP 2 vision encoder with its trained binary head. Subtract the real control balanced accuracy from the mixed balanced accuracy on the same 184 real test photos. Both use seed 42 and five epochs. The control has 150 real photos per label. Mixed retains every one and adds 150 FLUX photos per label. With batch size eight this gives 190 versus 375 optimizer steps. This estimates the benefit of the whole augmentation recipe, including extra optimization. Do not claim that synthetic content alone caused a change.

**Decision rule.** Report mixed minus control in percentage points with a paired 95% percentile interval. Resample the real test groups with replacement 5,000 times using NumPy default_rng(42), keeping all images and both predictions together within each sampled group. Compute image-level balanced accuracy for each draw. Skip single-class draws and report how many. An interval spanning zero leaves direction uncertain. Interpret the size alongside actual missed punctures and false alarms. The interval covers sampling uncertainty for these checkpoints, not training variability.

**Proposed classifier.** Report mixed SigLIP 2 with its final vision block and binary head fine-tuned. Use all three saved seeds 42, 43 and 44. Report mean and sample SD of each metric, individual results and the seed 42 confusion matrix. Do not select the highest test seed. Compare seed 42 with the matched frozen mixed model to describe fine-tuning. There is no fine-tuned real-only control, so this comparison cannot isolate augmentation.

## Secondary comparisons

- For each of ConvNeXt V2 Tiny, DINOv2 Base and SigLIP 2 Base, evaluate all four frozen-encoder heads. Compare 600 real, 600 synthetic and the 300 plus 300 mix at a fixed total. Use the 300 real control for augmentation. Each arm has equal label counts and identical membership across encoders. The 600 real draw overlaps the mixed draw by 250 photos and the 600 synthetic draw by 287. These comparisons change membership.
- Use the original SigLIP 2 text-only prompts from the locked protocol in label order. Compare normalized image and text vectors with cosine similarity. Use the same tokenizer and 64-token padding.
- For each seed 42 through 51, use the saved training IDs for 5 real, 10 real, 5 real plus 5 synthetic and 10 synthetic examples per class. Normalize each image embedding, average by class and normalize each mean. Compare by cosine similarity. Report the mean and sample SD across support choices. Do not select favorable draws.
- Score every method separately on both domains. The synthetic domain is a transfer diagnostic. Never pool it with the real primary outcome. Compare confirmed crushed negatives with confirmed intact negatives descriptively. Exclude unknown crush status from those denominators only. Keep Parcel3D outside this evaluation.

## R05 | Shared evaluation contract

Each of 56 configurations must predict every ID in the private roster exactly once. That means 15 trained checkpoints, one zero-shot rule and 40 prototype draws. Require 17,864 predictions. Preserve image ID, method, seed or draw, domain, truth, prediction and raw score. Block reporting on missing or duplicated predictions, changed artifacts or mismatched labels.

| Test domain | No hole | Hole | Total |
|---|---:|---:|---:|
| Real | 90 | 94 | 184 |
| FLUX | 70 | 65 | 135 |

- A visible accidental through-hole is positive. A dent or crush without a through-hole is negative. Use labels from the fixed manifest. Apply no test-time edits, augmentation or filtering.
- Decode RGB at native size. Use each saved processor at 224 by 224. ConvNeXt V2 and DINOv2 resize and center-crop. SigLIP 2 resizes directly. Keep model-specific normalization. Different pretraining, crops, model capacity, supervision and training budgets limit causal comparisons.
- Use saved final epoch weights in evaluation mode. For learned heads, positive means class-one softmax at least 0.5. For text and prototype methods, positive means positive cosine minus negative cosine strictly above zero. Do not compare these raw scores as calibrated probabilities.
- For every method and domain report TN, FP, FN, TP, puncture recall, false-positive rate, positive-class F1 and balanced accuracy. Recall = TP/(TP+FN). False-positive rate = FP/(FP+TN). F1 = 2TP/(2TP+FP+FN). Balanced accuracy = (recall + 1 - false-positive rate)/2. Use unrounded values for differences.
- No prompt, support, threshold, checkpoint, seed or model selection from test results. Use one complete scoring pass. For technical interruptions resume missing predictions with the same artifacts. Log deviations. Never remove difficult examples after seeing outcomes.

## Verification boundary

From outputs/puncture_v2 run python ../../scripts/puncture_v2/lock_evaluation.py to verify the local lock. Its creation mode is for the initial lock only. The lock covers file identities, decisions and the shared roster. Validation predictions can be checked before R06. Actual test prediction coverage must be verified again during R06.
