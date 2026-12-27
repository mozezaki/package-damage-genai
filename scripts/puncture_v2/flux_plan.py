"""Shared deterministic FLUX scene plan and ComfyUI payload."""
import json
import random
import uuid


def build_plan(count, seed, prefix):
    if count <= 0 or count % 20:
        raise ValueError("Use full 20-image blocks")
    rng=random.Random(seed)
    def choices(s):
        return s.split('|')
    places=choices('on a gray steel packing bench|on a concrete loading dock|on a dark rubber conveyor|on a wooden packing table|inside a delivery van on the ribbed floor|on a plywood warehouse shelf|on a tiled mailroom floor|on a worn pallet|on a covered apartment doorstep|on a scuffed blue sorting table')
    angles=choices('mostly frontal, a little above the parcel|at a three quarter angle showing the front and right panels|at box height angled slightly from the left|looking down from 35 degrees, the front wall clearly visible|slightly above and to the right')
    styles=choices('square medium brown|wide shallow tan|tall kraft brown|small light brown|large rectangular recycled brown|medium ochre|pale kraft rectangular|deep brown cube-shaped')
    lights=choices('diffused daylight|overhead fluorescent lighting|soft light from the left|warm late afternoon light|uneven mixed lighting|bright indirect sunlight')
    tapes=choices('clear glossy tape|brown packing tape|matte kraft paper tape|transparent reinforced tape')
    holes=choices('a short jagged slit|an irregular triangular breach|a small ragged round puncture|a torn V-shaped opening|an oblique rip through the wall|a vertical puncture with an inward flap|a short horizontal puncture|an uneven angular hole')
    points=choices('left of center|near the lower right|near the upper left|near the middle|on the lower third|just to the right of center|near the upper right|on the left half')
    crush=choices('upper right corner is flattened inward with branching buckling lines|lower left corner has a deep angular dent and short wrinkles|top edge is buckled down with layered creases|right side is compressed and visibly bows inward|upper left corner has collapsed inward with irregular diagonal folds|bottom edge is crumpled and the box leans slightly|lower right corner has a sharp inward dent with several stress lines|top left edge is deeply indented with uneven ridges')
    seeds=rng.sample(range(900000,90000000),count)
    groups=[]
    for i in range(count//4):
        scene=f'a {rng.choice(styles)} corrugated cardboard shipping box {places[i%10]}, photographed {angles[(i//10+i)%5]}, {rng.choice(lights)}. The top seam is sealed with {rng.choice(tapes)}.'
        pos=rng.choice(points)
        size=rng.choice(['six','eight','ten','twelve','fifteen'])
        hole=f'One visible puncture through the front panel, {rng.choice(holes)} {pos}. The opening spans about {size} percent of the panel width. Torn kraft fibers and exposed corrugation around a dark gap reveal the interior.'
        dent=f'The {rng.choice(crush)}. Compression visibly deforms the silhouette. Stiff corrugated board retains sharp creases.'
        frame=rng.choice(['two thirds','three quarters','eighty percent','almost the full width'])
        group=[]
        for h,c in [(0,0),(1,0),(0,1),(1,1)]:
            shape=dent if c else 'The walls are flat and the corners are square with straight edges.'
            surface=hole if h else 'All panels remain continuous with unbroken outer paper and fully closed seams.'
            prompt=f'One sealed shipping parcel. {surface} {shape} A routine smartphone inspection photo of {scene} The entire box fills {frame} of the frame. Natural shadows, fine paper texture, minor handling scuffs, sharp realistic detail.'
            neg='open flaps, handle cutout, missing panel, multiple boxes, collage, fabric, plastic bag, CGI, illustration, people, watermark'+('' if h else ', hole, puncture, tear, opening')+('' if c else ', crushed corner, dented wall')
            group.append(dict(scene=i+1,hole=h,crushed=c,seed=seeds.pop(),prompt=prompt,negative=neg))
        groups.append(group)
    rows=[]
    for i in range(0,count//4,5):
        block=sum(groups[i:i+5],[])
        rng.shuffle(block)
        rows.extend(block)
    for i,r in enumerate(rows): r['id']=f'{prefix}{i+1:03}'
    assert len({r['prompt'] for r in rows})==len({r['seed'] for r in rows})==count
    return rows


def payload(orig, folder, r):
    name = r['id']
    a=json.loads(orig.info['prompt'])
    w=json.loads(orig.info['workflow'])
    w['id']=str(uuid.uuid4())
    for key,field,val,idx in [('18:17','value',r['prompt'],0),('18:5','text',r['negative'],2),('18:7','seed',r['seed'],5),('9','filename_prefix',folder+'/'+name,0)]:
        a[key]['inputs'][field]=val
        n=next(x for x in w['nodes'] if x['id']==(9 if key=='9' else 18))
        n['widgets_values'][idx]=val
        n['widgets_values_named'][field]=val
    for sub in w['definitions']['subgraphs']:
        for n in sub['nodes']:
            if n['id'] in (4,5,17):
                val=r['negative'] if n['id']==5 else r['prompt']
                n['widgets_values'][0]=val
                n['widgets_values_named']['value' if n['id']==17 else 'text']=val
    assert a['18:6']['inputs']['batch_size']==1 and a['18:7']['inputs']['steps']==50
    return dict(prompt=a, extra_data={'extra_pnginfo': {'workflow': w}})
