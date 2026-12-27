# Parcel3D paired transfer experiment

Can a classifier distinguish a visible through-tear from deformation alone on the same rendered carton?

Use 125 intact and 125 deformed Parcel3D originals. Each gets one FLUX edit using one of two pilot tear styles. Exclude the two prompt-development boxes. Keep every pair outside training, model selection and the locked test. This exploratory test uses saved models without fitting any weights.

## Before inspecting predictions

Review each original and edit together. Accept only an original without a visible hole paired with a plausible opening through the same carton. Reject absent changes, repeated cutout shapes, implausible tears and significant scene changes. Mark uncertain cases unclear. Exclude the entire pair when either image fails. Report the full generation counts, provisional metrics using intended labels and separate results for accepted pairs.

## Scoring

The primary model is siglip_tune_42 at a threshold of 0.5. The primary outcome is the fraction of pairs where the model correctly classifies both images. Report recall on edits, false alarms on originals and balanced accuracy overall and separately by original condition. The other fourteen saved configurations are descriptive comparisons.

All originals are synthetic renders. All intended positives are edited. Edit artifacts may predict the label, and some renders share textures or base geometry. This study cannot establish improved real-world accuracy or an effect of adding these images to training.

## Reproduce locally

Run from outputs/puncture_v2 with the project Python environment and local ComfyUI installation. Keep the inputs, plan.json, extra.yaml and saved checkpoints available. Run python ../../scripts/puncture_v2/run_parcel250.py to resume and score. Open parcel250/Review.html and export decisions. Run python ../../scripts/puncture_v2/score_parcel250.py PATH_TO_DECISIONS.csv to calculate reviewed.csv from scores.csv.
