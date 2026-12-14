"""Generate/resume 200 pending-review edits from 50 training photographs."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/flux_main_200_v1'
MODEL = 'black-forest-labs/FLUX.2-klein-4B'
REVISION = 'e7b7dc27f91deacad38e78976d1f2b499d76a294'
PRESERVE = (' Preserve the original box geometry, camera angle, scene, lighting, labels and all existing punctures and tears. '
            'Do not repair, enlarge, cover or create damage. Place additions only on intact cardboard away from every hole. '
            'The result must remain an ordinary realistic photograph, not an illustration.')
TARGETS = [
    ('graphics', 'Add a large worn {color} mountain brand graphic printed directly onto an intact box panel. Make the graphic clearly visible. Matte ink follows the cardboard folds and perspective, with paper grain visible through it.'),
    ('tape', 'Add a clearly visible broad strip of translucent {color} packing tape along an intact box panel and around its edge. Show realistic adhesive contact, small wrinkles and subtle highlights. Do not merely reproduce existing tape.'),
    ('graphics', 'Add a large {color} geometric shipping brand print with bold handling arrows on an intact panel. Flat slightly worn ink, realistic perspective and cardboard texture; clearly distinct from existing graphics.'),
    ('tape', 'Add a clearly visible {color} reinforced packing tape band across an intact part of the carton. It adheres flush to the surface and folds around visible edges, with realistic fine fibers and creases.'),
    ('straps', 'Add one continuous narrow black polypropylene shipping strap tightly encircling the carton. It must follow the visible top and side faces and bend naturally around box edges, with contact shadows. No floating ends, gaps, holes or disconnected sections in the strap. Route it well away from every existing puncture or tear.'),
]
GENERICS = [
    'Add subtle realistic variation to the cardboard paper grain and faded surface color on intact panels, without adding graphics, tape, straps, dark stains or damage.',
    'Add mild realistic superficial rubbing and faded cardboard texture on intact panels. Keep all changes cosmetic and light. Do not add graphics, tape, straps, dark marks, holes or tears.',
]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)

def prepare(dataset):
    manifest = ROOT / 'reports/main_dataset/v1/manifest.csv'
    rows = list(csv.DictReader(manifest.open(encoding='utf-8')))
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'plan.json').exists():
        plan = json.loads((OUT / 'plan.json').read_text())
        assert plan['manifest_sha256'] == sha(manifest), 'Manifest changed; do not mix datasets'
    else:
        rng = random.Random(20261210)
        selected, used = [], set()
        for label in ('0', '1'):
            candidates = [r for r in rows if r['split'] == 'train' and r['label'] == label]
            rng.shuffle(candidates)
            chosen = []
            for row in candidates:
                if row['physical_group'] not in used:
                    chosen.append(row)
                    used.add(row['physical_group'])
                if len(chosen) == 25:
                    break
            assert len(chosen) == 25, 'Need 25 separate training groups per class'
            selected.extend(chosen)
        trials = []
        for i, row in enumerate(selected):
            for variant in range(2):
                n = (i % 25)*2+variant
                kind, instruction = TARGETS[n % 5]
                color = (['navy blue', 'dark green', 'burgundy', 'charcoal'][n % 4]
                         if kind == 'graphics' else ['amber', 'tan', 'brown'][n % 3])
                pair = f'pair_{i*2+variant+1:03d}'
                for arm, prompt in [('generic', GENERICS[variant]), ('targeted', instruction.format(color=color))]:
                    trials.append(dict(pair_id=pair, arm=arm, source=row,
                        kind=kind if arm == 'targeted' else 'mild_texture',
                        prompt=prompt+PRESERVE, seed=2026121000+i*2+variant))
        plan = dict(model=MODEL, revision=REVISION, manifest_sha256=sha(manifest),
                    source_count=50, candidate_count=200, steps=4, guidance_scale=1.0,
                    resolution=1024, trials=trials)
        write_json(OUT / 'plan.json', plan)
    current = {r['id']:r for r in rows}
    for trial in plan['trials']:
        row = trial['source']
        assert current[row['id']]['split'] == row['split'] == 'train'
        assert current[row['id']]['sha256'] == row['sha256'] == sha(dataset / row['path'])
    assert len(plan['trials']) == 200
    return plan

def review(plan, records):
    template = (ROOT / 'scripts/synthetic_review_template.html').read_text(encoding='utf-8')
    template = template.replace('60 synthetic candidates', '200 FLUX candidates').replace('30 pairs / 60 generated candidates', '100 pairs / 200 planned FLUX candidates')
    template = template.replace('}/60', '}/${records.length}')
    template = template.replace('Targeted = dark printed graphic.', 'Targeted = graphics, tape or straps. Reject unrealistic wrapping, changed damage and edits that did not appear. Refresh to see newly completed pairs.')
    template = template.replace('Targeted printed graphic', 'Targeted edit: ${x.kind}')
    # The original template uses a quoted string here; use a template literal.
    template = template.replace("'Targeted edit: ${x.kind}'", '`Targeted edit: ${x.kind}`')
    template = template.replace('synthetic_main_v1_review_', 'flux_main_200_v1_review_')
    key = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]
    template = template.replace('__KEY__', key).replace('__RECORDS__', json.dumps(records).replace('<','\\u003c'))
    (OUT / 'review.html').write_text(template, encoding='utf-8')
    write_json(OUT / 'progress.json', dict(completed=len(records), planned=200,
        review_page=str(OUT / 'review.html'), training_eligible=0))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=Path.home() / 'Projects/package-damage-genai/data/raw/boxcondition_v1')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    plan = prepare(args.dataset)
    print('Verified 50 distinct training groups; 100 generic + 100 targeted candidates.', flush=True)
    if args.prepare_only:
        return
    import msvcrt
    lock = (OUT / 'generation.lock').open('a+b')
    lock.write(b'0'); lock.flush(); lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    import torch
    from PIL import Image, ImageOps
    from diffusers import Flux2KleinPipeline
    packages = {p:importlib.metadata.version(p) for p in ['torch','diffusers','transformers','accelerate','Pillow']}
    pipe = Flux2KleinPipeline.from_pretrained(MODEL, revision=REVISION,
        torch_dtype=torch.bfloat16, cache_dir=str(ROOT.parent / 'work/hf-cache'), local_files_only=True)
    pipe.enable_model_cpu_offload(); pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    records = []
    for index, trial in enumerate(plan['trials']):
        row = trial['source']
        folder = OUT / trial['pair_id']
        folder.mkdir(exist_ok=True)
        image_path = folder / (trial['arm']+'.png')
        metadata_path = folder / (trial['arm']+'.json')
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            assert metadata['output_sha256'] == sha(image_path), 'Existing output changed'
            assert metadata['prompt'] == trial['prompt'] and metadata['seed'] == trial['seed']
        else:
            with Image.open(args.dataset / row['path']) as im:
                source = ImageOps.pad(ImageOps.exif_transpose(im).convert('RGB'), (1024,1024))
            if not (folder / 'source.png').exists(): source.save(folder / 'source.png')
            torch.cuda.synchronize(); start = time.perf_counter()
            result = pipe(image=source, prompt=trial['prompt'], width=1024, height=1024,
                num_inference_steps=4, guidance_scale=1.0,
                generator=torch.Generator('cpu').manual_seed(trial['seed'])).images[0]
            torch.cuda.synchronize(); elapsed = time.perf_counter()-start
            result.save(image_path)
            result.resize((224,224), Image.Resampling.LANCZOS).save(folder / (trial['arm']+'_224.png'))
            metadata = dict(pair_id=trial['pair_id'], arm=trial['arm'], kind=trial['kind'],
                source_id=row['id'], source_sha256=row['sha256'], physical_group=row['physical_group'],
                source_split='train', intended_label=int(row['label']), prompt=trial['prompt'], seed=trial['seed'],
                output_sha256=sha(image_path), model=MODEL, revision=REVISION, packages=packages,
                steps=4, guidance_scale=1.0, resolution=1024, manifest_sha256=plan['manifest_sha256'],
                seconds=elapsed, status='pending_review', training_eligible=False,
                label_preservation='Not guaranteed; human review required',
                source=f'{trial["pair_id"]}/source.png', image=f'{trial["pair_id"]}/{trial["arm"]}.png')
            write_json(metadata_path, metadata)
        records.append(metadata)
        print(f'{index+1}/200 {trial["pair_id"]} {trial["arm"]}: {metadata["seconds"]:.1f}s', flush=True)
        if len(records) % 2 == 0:
            review(plan, records)
    write_json(OUT / 'completed.json', dict(candidates=200, training_eligible=0, packages=packages))
    print('FINISHED: 200 candidates ready for human review. None used for training.', flush=True)

if __name__ == '__main__':
    main()
