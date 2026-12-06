# Current main dataset: explain these first

- 219 accepted real images: 107 punctured, 112 negative.
- Train 133, validation 43, reserved test 43. All retained pilot relatives are training-only.
- Frozen ResNet18 features with trained balanced logistic regression: 41/43 correct, 95.35% accuracy, 94.88% balanced accuracy. One false alarm and one miss.
- This is validation, not final-test performance. Synthetic improvement has not been tested.
- 163 conservative groups are not 163 verified independent boxes.
- Graphics are a research hypothesis, not an established dominant error cause.
- Next: equal-budget generic versus targeted synthesis, using training sources only.

The following questions describe the earlier 82-image pilot. Do not mix its cross-validation results with main v1.

# Midterm explanation and rehearsal

Use slides 1–13 for a roughly ten-minute presentation. Slides 14–16 are backup.
The slide notes contain a short explanation for each slide. Read this guide,
then explain the project without reading it word for word. Understanding has not
been checked merely because these notes exist.

## A 45-second opening

I am studying whether targeted synthetic surface distractions can improve the
detection of visible holes and tears in cardboard packages. I narrowed the
original all-damage proposal because crushing, tape and punctures require
different labels. I reviewed 139 images and retained 82 in 66 groups. A frozen
ResNet18 feature classifier achieved 78.0% accuracy, while partial fine-tuning
achieved 79.3%, with fewer false alarms but more misses. Generating realistic
holes was difficult, so I tested generating graphics while preserving real
holes. That looks feasible, but synthetic-data improvement remains untested.

## Explain the pipeline in order

1. **Labels:** 1 means a visible unintended hole or through-tear. A crushed box
   can still be label 0 if no target defect is visible. Uncertain cases are held.
2. **Groups:** alternate views/rotations of a box stay together. Otherwise the
   evaluation can reward recognizing a familiar box instead of detecting damage.
3. **Preprocessing:** resize the full image to 224x224; normalize RGB channels
   using ImageNet statistics. Cropping might remove an edge defect.
4. **Frozen model:** ImageNet ResNet18 creates a vector of 512 features. The CNN
   weights do not change. A scaler and logistic regression are fitted to training
   folds only. Logistic regression learns weights mapping features to the label.
5. **Fine-tuned alternative:** begin with ImageNet weights, update the last
   residual block and the two-class head using weighted cross-entropy. Earlier
   layers stay fixed. Batch-normalization running statistics stay fixed because
   the training batches are small. Eight epochs were chosen before evaluation.
6. **Evaluation:** three group folds; train on two and predict the third, then
   rotate. Pool one held-out prediction per image. This is development CV, not
   a final untouched test. Future synthesis choices must not be judged as final
   evidence on the same errors that inspired them.
7. **Generation:** SDXL inpainting edits a chosen region using text plus a mask.
   The model generates latent image content. We composite the result within the
   edit mask and explicitly preserve the rest, including a protected real tear.
   A prompt's intended label still needs visual validation.

## Questions you should be able to answer

| Question | Short answer |
|---|---|
| What is new? | The proposed controlled comparison of targeted distractions versus generic edits; neither logos nor synthetic parcels are new. Novelty is bounded and not established by our current results. |
| Why not just use original damaged/undamaged labels? | They include dents/crushing that are negative for our narrower puncture task. |
| Is ResNet trained? | The baseline CNN is frozen, but logistic regression is trained. The alternative also fine-tunes the CNN's last block and head. |
| What does balanced accuracy mean? | Average of positive recall and negative recall. It prevents the larger positive class from dominating the score. |
| What is a false positive here? | A box without a visible hole/tear is flagged as punctured, creating unnecessary inspection. |
| Is 79.3% clearly better than 78.0%? | No. It is one extra correct image, three fewer false alarms and two extra misses; uncertainty is wide. |
| Why is precision not recall? | Precision asks how many flagged boxes truly have the target defect. Recall asks how many true target defects were flagged. |
| Is the displayed score a confidence guarantee? | No, probabilities were not calibrated. |
| Did synthetic data improve the classifier? | We have not trained on accepted synthetic data yet. Current generation results demonstrate feasibility only. |
| Why generate distractions rather than holes? | Hole synthesis failed realism/label checks; preserving an observed hole keeps the target evidence intact while changing appearance. |
| How do you prevent synthetic leakage? | Every derivative inherits its source group and may only enter folds where that group is in training. |
| Do the errors prove graphics caused confusion? | No. They identify hypotheses. Matched controls and subgroup evaluation are needed. |
| Why isn't this deployment-ready? | Small biased development collection, uncertain upstream provenance, limited group verification, no untouched test and no calibration. |
| How do the three papers affect your work? | Kim/Lee motivates real-only validation; Parcel3D shows logos and asset splits are established; DefectFill motivates mask control and rejecting failed outputs. |

## Short rehearsal (15–20 minutes)

1. Explain the opening without notes (one minute).
2. Explain frozen features versus fine-tuning (two minutes).
3. Calculate recall from 49 true positives and 4 misses: 49/53 = 92.5%.
4. Explain why 14 false positives means 48.3% false-positive rate: 14/29,
   not 14/82. Explain the user cost.
5. Explain why a synthetic copy of a validation box cannot go into training.
6. Present slides 1–13 once, timing yourself. Use backup slides only for questions.

## Demonstration without GPU

The slides already contain measured inputs, outputs and error cases; a live demo
is optional. For a local CPU demonstration, from the repository root:

```powershell
python scripts/demo_pilot.py --id 79
```

The command uses that image's held-out fine-tuned checkpoint. It requires the
local source image and saved checkpoint (kept outside Git). It does not download
model weights or need CUDA. For another computer, bring the checkpoint, source
image and installed environment or use the exported PDF as a reliable fallback.

Do not upload the deck to an external review bot or submit to the professor until
you personally inspect it. No submission, email or external bot review has been
performed by the assistant.
