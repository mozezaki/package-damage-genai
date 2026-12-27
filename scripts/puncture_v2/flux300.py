"""New text-to-image batch. Keep earlier FLUX plans unchanged."""
import sys
import re
from collections import Counter
import flux400 as runner
from flux_plan import build_plan

def plan():
    rows = build_plan(300, 20261225, "D")
    shapes = [
        "a roughly round impact hole with short frayed paper fibers",
        "an uneven oval puncture with curled inward edges",
        "a compact rounded hole with a ragged rim of flattened corrugation",
        "a blunt impact leaving a vertically elongated oval hole with a rough edge",
        "a short wide oval breach with uneven tufts of torn paper around the rim",
    ]
    backgrounds = [
        "on a brushed metal postal scale in a busy mailroom",
        "on a charcoal gray loading platform beside a truck",
        "on a scratched green workbench beside warehouse bins",
        "on a pale laminate desk in a small office",
        "on a gray doormat at a residential front door",
        "on a red warehouse cart beside storage shelves",
        "on a concrete garage floor by a roller door",
        "on a pine counter at a parcel collection point",
        "on a low brick porch step in open shade",
        "on a wooden sorting bench in a stockroom",
    ]
    for r in rows:
        if r["scene"] > 5:
            setting = backgrounds[(r["scene"] - 1) % len(backgrounds)]
            r["prompt"] = re.sub("shipping box .*?, photographed", f"shipping box {setting}, photographed", r["prompt"])
        if r["hole"]:
            shape = shapes[(r["scene"] - 1) % len(shapes)]
            r["prompt"] = re.sub(r"One visible puncture through the front panel, .*? (left of center|near the lower right|near the upper left|near the middle|on the lower third|just to the right of center|near the upper right|on the left half)\.",
                rf"One visible puncture through the front panel, {shape} \1. The opening has a continuous rounded outline.", r["prompt"])
            assert shape in r["prompt"]
            if r["scene"] > 5:
                r["prompt"] = r["prompt"].replace("continuous rounded outline", "lopsided rounded outline with uneven torn edges in a single thin cardboard wall, a few millimeters thick, with empty space beyond")
                r["negative"] += ", deep tunnel, drilled bore, cylindrical tube"
        r["negative"] += ", V-shaped tear, chevron, triangle, check mark, arrowhead, pointed slit, star cut, geometric cutout, regular punched circle"
    assert Counter((r["hole"],r["crushed"]) for r in rows)=={(0,0):75,(1,0):75,(0,1):75,(1,1):75}
    assert len({r["prompt"] for r in rows})==300
    first=[next(r for r in rows if r["hole"] and (r["scene"]-1)%5==k and r["crushed"]==k%2) for k in range(3)]
    return first+[r for r in rows if r not in first]

if __name__=="__main__":
    sample="--sample" in sys.argv
    if sample:
        sys.argv.remove("--sample")
        if "--shutdown" in sys.argv:
            raise SystemExit("Shutdown disabled for samples")
    runner.FOLDER="ParcelPilot/Batch300"
    runner.SOURCE=runner.BASE/runner.FOLDER
    root=runner.PROJECT/"outputs/puncture_v2/flux300"
    runner.DEST=root/"pending"
    runner.STATE=root/"sample" if sample else root
    runner.PLAN=plan()[:3] if sample else plan()
    runner.main()
