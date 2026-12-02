# Three-week midterm plan

Working deadline: approximately 21 December 2026, based on "in three weeks" on 30 November. Confirm the exact class date. The schedule is a work plan, not an automated reminder.

## Week 1 — data and baseline (days 1–7)
- Create GitHub repository and establish local GPU environment.
- Acquire original public data and record source, version and permissions.
- Inspect an initial 50-image sample before committing to a source.
- Audit labels, image quality, provenance, duplicates and physical-box groups.
- Test the proposed confusion between harmless markings/openings and actual cardboard tears/punctures using a development collection. Establish errors before scaling generation.
- Freeze a valid real split and run real-only / conventional-augmentation pilots.
Deliverable: data audit figures, frozen manifest, baseline validation metrics.

## Week 2 — controlled generation (days 8–14)
- Read closest prior work and specify the actual experimental contribution.
- Produce 20–30 pilot images with both methods; inspect accepted and rejected cases.
- Save prompts, masks, seeds, checkpoint revisions, settings and acceptance rates.
- Include generated intact examples as controls against generation-artifact shortcuts.
- Scale only the viable method/settings; compare under matched budgets.
Deliverable: traceable generation examples and preliminary validation comparison.

## Week 3 — evidence and defense (days 15–21)
- Repeat feasible comparisons, inspect errors and document uncertainty.
- Freeze experiment choices before any final test evaluation.
- Align notebook, README, result tables and slides.
- Prepare concise slides and rehearse explanations of every technical choice.
- Reserve the last two days for fixes and practice.
Deliverable: progress presentation with actual evidence and explicit unfinished work.

## Scope cuts if behind
Prioritize valid data, two trained baselines and an audited generation pilot. Defer synthetic-only ablations, elaborate interfaces and additional architectures. Do not trade data integrity for more experiments.

## Ready for review when
- [ ] Data provenance and labeling policy are explainable.
- [ ] Split does not leak physical packages or derivatives.
- [ ] At least one actual trained-model result exists.
- [ ] Generated examples and rejections are traceable.
- [ ] Claims distinguish measurements, hypotheses and limitations.
- [ ] Daniel can explain the pipeline without reading generated text.

