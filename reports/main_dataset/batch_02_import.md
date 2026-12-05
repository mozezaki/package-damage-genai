# Batch 2 human review imported - 5 December 2026

All 160 queued images were reviewed: 41 positive, 83 negative, 36 uncertain.
IDs, source hashes, permitted labels and feature values were validated. No exact
source overlap with the previously included images was found. Source-group
exclusion passed against the cached automatic candidate groups; this is not a
proof that all physical relatives are known.

The combined decisive-label inventory contains 302 records: 127 positive and
175 negative. This is **not a final accepted dataset count**. Thirty-three prior
visual-audit holds remain unchanged; the 124 new decisive labels still require
visual and grouping audit. After excluding the existing holds, 269 records remain
unflagged or not yet screened. Uncertain answers remain stored separately.

No final test split was assigned and no model was trained on the new labels.
Pause additional labeling while auditing this collection. Preserve prior pilot
results as historical development measurements. The next steps are adjudication,
physical-group review, split locking, EDA and baseline rerun.

The import script rejects unknown/duplicate IDs, source-hash mismatches, invalid
labels/tags and overlaps. A corrupted-hash input was tested and rejected before
any output snapshot or saved human answers were changed.
