# Pilot labeling: damage versus lookalikes

Target: visible unintended punctures and tears in cardboard. We do not predict
contents damage, shipping suitability or structural strength. A negative label
does not guarantee that hidden faces or areas under tape are intact.

## Review columns
- decision: review (default), keep, exclude, uncertain, or crop_needed.
- label: 0 = no visible target defect; 1 = visible unintended puncture/tear.
  Leave uncertain labels blank. Labels are visual assessments, not physical tests.
- features: semicolon-separated graphics;tape;sticker;strap;designed_opening;marks.
- physical_group: shared identifier for the same box and all its derivatives.
- design_group: shared identifier for the same artwork/template.
- source_url and license: record actual source and permission, never guess.
- notes: visible evidence and remaining uncertainty.

Printing, tape and straps alone are not damage. Manufactured handles are negative
features only when intended design is supported; smooth edges alone do not prove
intent. Additional tearing beyond a handle is positive. Torn paper labels alone
do not establish a cardboard tear. Set opened packages, severe crushing without
a visible tear, obscured areas and ambiguous cuts aside for this first pilot.
For the reviewed December pilot, a crushed box can be retained as negative when
the visible surface is sufficiently clear and no through-hole/tear is present;
deeply obscured or ambiguous crushed regions remain held. This refines the
earlier blanket exclusion of severe crushing above.
Exclude flat packaging layouts. Crop multi-box scenes only where one box is
sufficiently visible; keep every crop from the same source scene in one split.

## Tool
Run `python scripts/prepare_candidate_review.py --input PATH --output outputs/candidate_review`.
Open gallery.html and edit review.csv. The gallery is read-only. The tool preserves
originals and refuses to overwrite an existing review CSV. Metadata and previews
remain local and are excluded from Git. Changes in the CSV do not update the gallery.

Treat this collection as development data. Do not select final test images based
on baseline errors. Include both labels across feature categories. More photos
of the same artwork do not establish generalization to unseen designs.

Do not feed this CSV directly into the original notebook: its training workflow
was written for broader damage labels. Relabel the original data, resolve grouping
and adapt the manifest before training under the revised task.
