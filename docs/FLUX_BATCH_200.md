# Local FLUX batch: 200 review candidates

On Windows with the pinned model already cached under ../work/hf-cache, run `python scripts/generate_flux_dataset.py --dataset PATH_TO_BOXCONDITION_V1` in PowerShell to generate or resume the fixed batch. Do not start a second run while generation is active. The script prevents concurrent generation using a Windows file lock.

The reviewed run yielded 32 matched pairs used in the [validation comparison](MIDTERM_REVIEW.md). The instructions below describe a fresh generation run.

The plan uses 50 distinct conservative groups from the existing training split, with 25 source photographs per class. Each source produces two matched generic/targeted pairs: 200 candidates total. Each arm contains 50 punctured and 50 non-punctured candidates. Targeted candidates contain 40 graphics, 40 tape, and 20 strap edits. Generic candidates contain mild texture/wear edits. The two arms are for separate experiments, not one pooled training set.

Model: FLUX.2-klein-4B, revision e7b7dc27f91deacad38e78976d1f2b499d76a294, 1024 square output, four steps, guidance 1.0. The model loads from the previously downloaded local cache; no hosted image service is called. Original source hashes and training split are checked before generation. Seeds, prompts, source groups, package versions and output hashes are logged. Validation and test images are not used.

Outputs: `outputs/flux_main_200_v1/`. Review original/generic/targeted images in `review.html`, which updates after each completed pair. Refresh the page to see progress. Choose Accept, Reject or Unsure and download the review CSV and backup JSON before closing. Browser saves are only a convenience; exported files are the durable review record. Each candidate also has a 224-pixel preview in its pair folder.

Reject implausible straps, hidden/changed/new damage, unrealistic surfaces, or targeted edits that did not appear. Prompt instructions do not guarantee label preservation. Nothing is automatically approved or used for training. This batch targets 200 attempts, not 200 accepted samples; rejected candidates may need replacement. For matched experiments, only pairs with both arms accepted should enter the comparison, with final class balance checked.

The initial six-image pilot averaged 11.8 seconds per image on the RTX 5070 Ti. A 200-image batch is estimated at about 40 minutes plus loading and disk overhead; actual runtime can vary. Keep the PC awake. Interruptions preserve completed image metadata, and rerunning skips verified completed outputs.
