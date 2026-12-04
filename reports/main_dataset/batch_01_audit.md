# Batch 1 audit and next review batch - 5 December 2026

All 120 human answers match the queued IDs and exact source hashes. Labels:
33 positive, 63 negative and 24 uncertain. No exact overlap with the original
pilot. Combining decisive answers with the pilot gives 178 provisional labels
(86 positive, 92 negative), **not 178 finalized real-data examples**.

All 96 newly decisive examples were visually screened using 16-image contact
sheets. Thirty-three are held for closer adjudication: multi-box scenes,
illustrations or uncertain photographic provenance, opened packages, and unclear
through-tears. `batch_01_visual_flags.csv` records each reason. The other 63
passed this initial screen; this is not full-resolution or independent review.
Original human labels and answers remain unchanged. No held image is deleted.

The cached grouping links put the 178 images in 140 provisional components.
Three components contain both labels, all involving old pilot images. One has
34 pilot images and can reflect transitive similarity/filename over-grouping;
it must not be presented as one verified physical box. Mixed labels alone do
not establish annotation error: different views may expose different surfaces.

Visual review additionally found source_0041 and source_1215 to show the same
turquoise/cream box on the same black/yellow-grid table. Their separate automatic
components missed this relationship. `manual_group_links.csv` records that they
must stay together. The component count is not a final independent-box count.
Further grouping review is required before test assignment. Existing pilot
metrics remain historical development evidence, not newly certified leakage-free
performance under the expanded audit.

Batch 2 contains 160 candidates, one per unused automatic component, balanced
80/80 across original source classes. All components queued in batch 1, including
uncertain or held answers, and all detected pilot relatives are excluded. No
model score influenced selection. Automatic exclusion cannot guarantee all
physical relatives are known. The offline page now explicitly marks drawings
and renders as uncertain alongside ambiguous/opened/multi-box scenes.

No new model training or final test allocation was performed. The next actions
are new human labels, adjudication of held examples, final physical-group review,
and then locking the real-data splits. The roughly 300-image target is provisional.
