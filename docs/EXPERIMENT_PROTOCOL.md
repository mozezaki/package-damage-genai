# Current midterm comparison

On 13 December we compared 32 accepted generic edits and 32 targeted edits from the same 25 training photos, in separate runs. The real-only and two augmented models each got 41/43 correct with the same errors. Average precision was 0.9690, 0.9645 and 0.9625 respectively. The 43 test images remain reserved. [Comparison results](../reports/main_dataset/flux_comparison/results.json).

The broader design below is a proposal for follow-up work. The midterm used a fixed split and frozen features without conventional augmentation.

# Experimental protocol - revised 2 December 2026

## Planned controlled experiment
Question: does targeted synthetic training reduce false alarms on benign features
while retaining recall of visible cardboard punctures and tears, including on
unseen artwork and documented lighting conditions?

Use LABELING_GUIDE.md. The old broad damage labels must be reviewed and cannot be
used unchanged. This is a hypothesis, not a demonstrated model failure or novelty.

Compare A: real data with conventional augmentation; B: the same real data plus
ordinary synthetic examples of both labels; C: the same real data plus targeted
lookalikes and damage. Match B/C accepted synthetic counts and class ratios;
match real samples, backbone, initialization, optimizer updates, validation rules
and paired seeds across comparisons.

Generate from training sources only. Compare similarly located/size-matched tape
or print with actual tears/holes. Manually validate outputs; include both labels
in both synthetic conditions. Log settings and rejected attempts.

Group physical boxes, source scenes and derivatives before splitting. Reserve
artwork families for unseen-design evaluation. Different environments alone do
not establish a lighting effect. Avoid source/design/class confounding. Do not
select final test images by model errors; use a separate development collection.

Report false-positive rate by harmless-feature subgroup, damage recall, precision,
F1, PR-AUC and confusion matrices. Select thresholds on validation only. Report
group counts and uncertainty, with repeated seeds where feasible.


## Status and generation records

This is the planned final comparison, not a completed midterm experiment. The current classifiers use real images only. See MIDTERM_REVIEW.md for measured results.

Prefer generating surface distractions while preserving real punctures. Record source/output hashes, physical group, mask, protected region, prompt, checkpoint revision, seed, steps, guidance, dimensions, software versions and acceptance reasons. Retain rejected attempts. A valid process exit is not a label-quality approval.
