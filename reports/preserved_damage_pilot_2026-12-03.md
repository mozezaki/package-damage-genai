# Preserving real damage while generating distractors

## Result

Two new SDXL candidates add black printed symbols above an existing real
puncture/tear. Both pass provisional visual feasibility review. The source
puncture and all pixels outside the edit mask are unchanged relative to the
1024-pixel resized source. Neither candidate has entered classifier training.

This is a more promising implementation of the research question: generate
potentially distracting surface designs while retaining the observed damage
label. This does not establish novelty, increased difficulty or model improvement.

## Trials completed in this session

1. Four attempts on a 4032x3024 MYTV carton photograph (v3): the two intended
   punctures failed label/realism review, one negative had a visible halo, and
   one altered-lettering negative remained label-valid. Higher input resolution
   did not by itself solve the generation problem.
2. Two attempts preserving real damage (v4): seeds 43 and 44, guidance 7.5,
   crop padding 64, 30 requested steps, strength 0.99. Both generated plausible
   black stencil-like symbols. The ink is sharper than the source photograph;
   broader realism and transfer remain untested.

The v4 source is reviewed pilot ID 79. The edit mask sits above the damage;
a separately specified rectangle encloses the real tear/puncture. The generator
rejects overlapping edit/protection regions and verifies the protected pixels
after compositing. Both derivatives inherit the original box group. The current
external-config route conservatively blocks all training folds until source
matching is explicitly resolved; visual acceptance is not training eligibility.

## Reproduce

Place the separately obtained source image at the path in the portable config,
or change only that path. SHA256 verification prevents accidental source swaps.

```powershell
python scripts/generate_synthetic_batch.py --source-config reports/preserve_damage_generation_config.json --output outputs/synthetic_feasibility_v4 --labels 1 --seeds 43 44 --crop-padding 64 --guidance 7.5
python scripts/review_synthetic_batch.py outputs/synthetic_feasibility_v4
```

The intended label 1 describes the whole image, which already contains a real
puncture. The edit operation generates a printed symbol, not a new puncture.
`mytv_generation_config.json` records the earlier high-resolution trial.
JSON review reports preserve prompts, model revision, package versions, masks,
source/output hashes and rejection reasons. Images and model binaries stay local.

## Next controlled batch

Generate similar graphic distractors on both positive and negative training
sources, together with matched generic edits and unedited real controls. Protect
existing damage on positives and verify that negatives remain intact. Resolve
each source's group/fold before training; never introduce derivatives into a fold
where their source is evaluated. Match accepted counts and class ratios across
synthetic conditions. Do not infer any performance gain from these two examples.
