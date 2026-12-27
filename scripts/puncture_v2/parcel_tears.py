"""Local FLUX 3 Klein trials. Use the dedicated pilot ComfyUI instance only."""
from parcel_pilot import graph, p
import json, sys, urllib.request as u, time
from pathlib import Path

DEST=p/'tear_trials'
DEST.mkdir(exist_ok=True)
op=u.build_opener(u.ProxyHandler({}))
base='http://127.0.0.1:18287/'
def api(path,data=None):
    r=u.Request(base+path,None if data is None else json.dumps(data).encode(),{'Content-Type':'application/json'})
    with op.open(r,timeout=8) as resp:
        return json.load(resp)

details={
'A1': 'On the lower left part of the broad top panel, add a short diagonal rip through the cardboard where the corner of another parcel snagged and dragged across it. A narrow split runs obliquely uphill toward the right for about one fifth of the panel width. One torn lip curls slightly upward while the other is pushed inward. The gap is narrow and uneven, tapering to fine cracks at both ends.',
'A2': 'On the existing compressed bend on the right of the box, add one ragged split through the cardboard along the crease where the top panel bends down the right side. The tear is about one fifth of the box width. The edge is buckled and the upper kraft paper layer lifts slightly to reveal a narrow, uneven shadowed gap underneath. The split tapers into the existing folds.',
}
details['B1']='In the lower half of the broad flat surface of the box, well inside the panel and away from its edges, the cardboard has been snagged by a blunt object. Make one small, elongated, slightly gaping horizontal tear in the panel. A short tongue of kraft cardboard has been pressed inward under the lifted top lip leaving a dark slit about four times as wide as it is high. The ripped patch is just a sixth of the panel width, with an irregular underside, soft papery edges and a subtle pressure dent.'
details['B2']='The dent in the cardboard at the right of the parcel has caused a short split along the crease itself. Make a small sloping linear tear just above the dent on the broad upper surface near the right edge. It follows the fold from bottom left to upper right. A strip of brown cardboard lifts just a few millimeters, revealing a sliver of dark interior. The torn area is about a sixth of the panel width, wider in its middle, with an uneven compressed edge tapering at both ends. Preserve the intact outline of the carton.'
details['C2']='At the LOWER RIGHT corner of the box, immediately above its lowest point, the already existing compressed ridge between the upper face and right side has split open lengthwise for a short distance. Show a small jagged rip running ALONG that ridge, following the existing diagonal wrinkle like a seam. The damaged area has a pinched and slightly crumpled appearance. Its middle gaps open to expose a narrow strip of brown shadow behind rough separated kraft layers. The split closes at both ends. All corners remain attached.'
def submit(name):
    idx=int(name[-1])
    g=graph(idx,True)
    g['4']['inputs']['text']='In <ref_image_0>, make a single localized change. '+details[name]+' A little brown fibrous torn material remains attached along the edge, with natural shadows inside the opening. Keep the box position, perspective, lighting, material texture, denting and entire background unchanged. Match the existing image softness and color cast.'
    g['5']['inputs']['text']='round puncture, bullet hole, drilled hole, black circle, oval hole, tunnel, starburst, V shape, check mark, clean knife cut, triangular cutout, handle, exposed contents, white outline, multiple tears, change of background, added text'
    g['7']['inputs']['seed']=27120+idx+1000*(ord(name[0])-65)
    g['9']['inputs']['filename_prefix']='tear_trials/'+name
    f=DEST/(name+'.json')
    if f.exists():raise FileExistsError(f)
    r=api('prompt',dict(prompt=g))
    f.write_text(json.dumps(dict(graph=g,result=r),indent=2))
    print(name,r,flush=True)
if __name__=='__main__':
    for _ in range(40):
        try:
            api('queue')
            break
        except OSError:time.sleep(1)
    for name in sys.argv[1:]:
        submit(name)



