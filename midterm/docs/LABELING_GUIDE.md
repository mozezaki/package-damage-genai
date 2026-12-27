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

The [main manifest](../reports/main_dataset/v1/manifest.csv) records the binary label, source path, hash, split, surface annotations and related-image group. Blank surface annotations mean unknown. The original broad damaged/undamaged labels do not define the puncture task.

Repeated views and related crops are grouped before splitting. All generated variants inherit their source training group. Validation and test photographs remain real.
