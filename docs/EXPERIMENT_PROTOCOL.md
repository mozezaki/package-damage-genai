# Experimental protocol — provisional

## Labels
0: structurally intact visible package. Tape, print and ordinary folds alone are not damage.
1: visible dent, crushing, tear, puncture, deformation or clear damage-related stain.
Exclude ambiguous cases and images without one clearly visible box. Predict external condition only.

## Data gate
Confirm real photographic provenance rather than assuming it from appearance. Group repeated views, near-duplicates and derivatives. Review source/background correlation with class. If provenance cannot be established, do not claim a real-world test result.

## Hypothesis
Target subtle visible damage only if the audit documents inadequate representation or a reproducible validation failure. Controlled low-data subsampling is an experimental condition, not proof of natural scarcity. Inpainting itself is existing technology; novelty must be established by comparison with related work.

## Frozen experiment
After the audit, record real-data budget, sample IDs, class ratios, split seed, physical groups, synthetic counts and training updates before running comparisons. The starter's group split and ten-epoch runs are pilots, not the final protocol.

## Fair comparison
Keep real sample IDs, backbone, initial weights, optimizer, update count, validation rules and paired seeds fixed. Compare conventional augmentation with text-to-image and inpainting. Use equal synthetic budgets and label ratios when comparing generators.

## Generation
Use training-only sources. Choose defect type, severity, mask, angle/lighting attributes and intended label explicitly. Inspect whole-image labels. Preserve rejected examples. Generate intact controls so generation artifacts do not uniquely indicate damage.
Log source and output hashes, physical group, masks, prompt, negative prompt, checkpoint/revision, scheduler, seed, steps, guidance, strength, dimensions and environment.

## Evaluation
Select checkpoints/thresholds on validation. Report F1, precision, recall, PR-AUC, confusion matrix and severity-specific recall. Preserve test data for frozen final evaluation. Use paired seeds and group-aware uncertainty estimates when enough independent groups exist. Negative results are valid; unsupported claims are not.

