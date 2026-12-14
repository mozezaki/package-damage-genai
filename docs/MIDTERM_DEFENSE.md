# Midterm rehearsal

Use slides 1–15 for the talk and 16–18 for questions. Start with the research question, then explain why generating surface edits became more practical than generating convincing holes.

On 13 December we compared 32 accepted generic edits and 32 targeted edits from the same 25 training photos, in separate runs. The real-only and two augmented models each got 41/43 correct with the same errors. Average precision was 0.9690, 0.9645 and 0.9625 respectively. The 43 test images remain reserved. [Comparison results](../reports/main_dataset/flux_comparison/results.json).

- Why only 32 pairs? We accepted 109 edits but only 64 had an accepted counterpart, controlling for source and label.
- Why does average precision change? The ranking changed even though every decision stayed on the same side of 0.5.
- Why keep the test split locked? Using it to choose edits or settings would bias the final evaluation.
- Why is the question still open? Only nine matched pairs contained punctures. One validation miss changes recall by 6.7 points. The observed errors do not establish that graphics caused them.
