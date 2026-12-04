# Labeling policy: visible punctures and through-tears

Input: one RGB photograph of one cardboard box. Labels describe only visible evidence; they do not certify hidden surfaces, contents or shipping safety.

| Label / decision | Rule |
|---|---|
| 1 / keep | Clear unintended through-hole or through-tear in cardboard |
| 0 / keep | Visible surface sufficiently clear, with no target defect |
| uncertain / hold | Obscured damage, ambiguous cuts, open flaps or insufficient evidence |
| exclude / hold | Flat packaging layouts or unresolved multi-box scenes |

Printing, tape, dirt, stickers, straps, creases and crushing alone are not positive. A crushed box may be negative when the relevant surface is clear. Deeply obscured crushed regions remain held. Torn labels do not establish a cardboard tear. Intended handles are negative only when their design is supported; smooth edges alone do not establish intent. Extra tearing around a handle is positive.

## Manifest and grouping

The authoritative midterm labels are in [reviewed_manifest.csv](../reports/midterm/reviewed_manifest.csv). It records image ID, relative path, SHA256, label, decision, physical group, fold and review notes. Training uses only `decision=keep`.

Keep repeated views, source-scene crops and generated derivatives in the same physical group. Keep artwork-family annotations separately when testing unseen designs. Do not select a final test set based on classifier errors.

For future collection, `scripts/prepare_pilot_baseline.py` inventories folders named `punctured`, `not_punctured` and `uncertain` and creates review sheets. An inventory is not approval: resolve labels and groups before training. The current midterm collection is already reviewed; no additional sorting is required to reproduce its results.

The original dataset's damaged/undamaged labels cover a broader task and must not replace these reviewed labels.
