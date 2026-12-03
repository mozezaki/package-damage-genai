# Local inpainting pilot review — 2026-12-02

These are development experiments on one reserved source image, not a validated training dataset.

## Findings

- Full-image generation with the stronger puncture prompt failed to produce a hole for seeds 43, 44 and 45.
- Mask crop with 64 pixels of context, seed 43, produced a visible puncture. Its smooth edges and interior still look synthetic.
- Inward feathering (12 pixels at 1024 resolution) reduced the rectangular compositing boundary. It does not fix the generated object's texture.
- Verified pixel-for-pixel preservation outside the binary mask for the first feathered puncture and tape outputs.

| Output folder under outputs/ | Review |
| --- | --- |
| pilot_pair_v1_puncture | Prototype only; not approved for training |
| pilot_pair_v1_tape | Rejected: miniature raised box instead of tape |
| pilot_pair_v2_tape | Rejected: polygonal frame and thin strips instead of flat tape |
| pilot_pair_v3_tape | Rejected: no visible tape |

## Reproduce the feathered puncture

Run from the repository root using the GPU Python environment:

```powershell
python scripts/generate_pilot.py --config outputs/pilot_puncture_001/metadata.json --output outputs/puncture_new_trial --kind puncture --seed 43 --crop-padding 64 --feather 12
```

Use a fresh output directory for every run. The config references a local source file and verifies its SHA-256 hash. Output metadata records prompts, seed, model, package versions, crop padding and feather width. `mask.png` is the generation region; `blend_mask.png` is the inward feathered compositing mask. Neither is a ground-truth damage segmentation mask.

## Next experiment

Use a narrow rectangular generation mask for tape rather than the square puncture mask, keeping the source reserved for development. Test a small fixed seed set before scaling. Assess visible tape, intact surrounding cardboard, perspective, sharpness and boundary artifacts. No current tape output qualifies as a successful pair.

Any eventual training/validation/test split must keep the source and all derivatives together. Evaluate on independent real images. Success on this single source would demonstrate generation feasibility only, not a classifier improvement.
