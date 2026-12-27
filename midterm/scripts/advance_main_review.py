"""Validate completed review batches, retain provenance, and select unseen groups.

Uses the cached full-source inventory. Human labels are never auto-corrected.
Outputs remain provisional until visual/group review and final split locking.
"""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps, ImageDraw
from prepare_main_dataset import write_csv


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inventory', type=Path, required=True)
    ap.add_argument('--completed', type=Path, nargs='+', required=True,
                    help='Batch folders containing batch_manifest.csv and human_labels.csv')
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--pilot', type=Path, default=Path('reports/midterm/reviewed_manifest.csv'))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=160)
    ap.add_argument('--seed', type=int, default=20261206)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError('Existing review folder must not be overwritten.')
    if args.batch_size < 1:
        ap.error('Batch size must be positive.')
    inventory = read(args.inventory)
    by_sha = {r['sha256']: r for r in inventory}
    by_id = {r['id']: r for r in inventory}
    pilot = read(args.pilot)
    excluded = {r['candidate_group'] for r in inventory if r['group_touches_pilot']=='True'}
    labeled, reviewed, seen = [], [], set()
    for r in pilot:
        item = by_sha[r['sha256']]
        if r['decision'] == 'keep':
            labeled.append(dict(id='pilot_'+r['id'], path='data/raw/boxcondition_v1/'+item['path'],
                sha256=r['sha256'], label=r['label'], candidate_group=item['candidate_group'],
                previous_physical_group=r['physical_group'], origin='pilot', graphics='', tape='', marks='',
                notes=r['review_note'], split='development_only', status='pending_final_group_audit'))
    for folder in args.completed:
        manifest = {r['id']: r for r in read(folder/'batch_manifest.csv')}
        answers = read(folder/'human_labels.csv')
        if len(answers) != len({r['id'] for r in answers}):
            raise ValueError('Duplicate answer IDs')
        # Exclude all queued items, including unanswered and uncertain cases.
        for item in manifest.values():
            assert by_id[item['id']]['sha256'] == item['sha256']
            excluded.add(by_id[item['id']]['candidate_group'])
        for r in answers:
            assert r['id'] in manifest and r['sha256']==manifest[r['id']]['sha256']
            assert r['label'] in {'0','1','uncertain'}
            assert all(r[k] in {'0','1'} for k in ('graphics','tape','marks'))
            assert r['sha256'] not in seen, 'Repeated answer across batches'
            seen.add(r['sha256'])
            item = by_id[r['id']]
            assert hashlib.sha256((args.dataset/item['path']).read_bytes()).hexdigest()==r['sha256']
            reviewed.append({**r, 'source_batch':folder.name})
            if r['label'] != 'uncertain':
                labeled.append(dict(id=r['id'], path='data/raw/boxcondition_v1/'+item['path'],
                    sha256=r['sha256'], label=r['label'], candidate_group=item['candidate_group'],
                    previous_physical_group='', origin=folder.name, graphics=r['graphics'], tape=r['tape'],
                    marks=r['marks'], notes=r['notes'], split='unassigned', status='pending_final_group_audit'))
    assert len({r['sha256'] for r in labeled})==len(labeled), 'Duplicate labeled images'
    groups = defaultdict(list)
    for r in labeled:
        groups[r['candidate_group']].append(r)
    mixed = [dict(group=g, ids=[r['id'] for r in rr], labels=[r['label'] for r in rr])
             for g,rr in groups.items() if len({r['label'] for r in rr})>1]
    rng = random.Random(args.seed)
    shuffled = list(inventory)
    rng.shuffle(shuffled)
    reps = {}
    for r in shuffled:
        if r['candidate_group'] not in excluded:
            reps.setdefault(r['candidate_group'], r)
    pools = defaultdict(list)
    for r in reps.values():
        pools[r['original_class']].append(r)
    selected = []
    while len(selected)<args.batch_size and any(pools.values()):
        for key in sorted(pools):
            if pools[key] and len(selected)<args.batch_size:
                selected.append(pools[key].pop())
    rng.shuffle(selected)
    assert selected and len({r['candidate_group'] for r in selected})==len(selected)
    assert not {r['candidate_group'] for r in selected}&excluded
    args.output.mkdir(parents=True)
    (args.output/'images').mkdir()
    write_csv(args.output/'batch_manifest.csv', selected)
    write_csv(args.output/'combined_provisional_manifest.csv', labeled)
    write_csv(args.output/'completed_answers.csv', reviewed)
    for r in selected:
        with Image.open(args.dataset/r['path']) as src:
            im=ImageOps.exif_transpose(src).convert('RGB')
            im.thumbnail((900,900));im.save(args.output/'images'/f"{r['id']}.jpg",quality=95)
    public=[dict(id=r['id'],sha256=r['sha256']) for r in selected]
    batch_key=hashlib.sha256(json.dumps(public).encode()).hexdigest()[:16]
    template=Path(__file__).with_name('dataset_review_template.html').read_text(encoding='utf-8')
    (args.output/'review.html').write_text(template.replace('__ITEMS__',json.dumps(public)).replace('__BATCH_KEY__',batch_key),encoding='utf-8')
    # Label-review contact sheets are local-only, never used to tune test predictions.
    audit=args.output/'audit';audit.mkdir()
    new=[r for r in labeled if r['origin']!='pilot']
    for start in range(0,len(new),16):
        sheet=Image.new('RGB',(1280,1360),'white');draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(new[start:start+16]):
            x,y=(j%4)*320,(j//4)*340
            item=by_sha[r['sha256']]
            with Image.open(args.dataset/item['path']) as src:
                im=ImageOps.exif_transpose(src).convert('RGB');im.thumbnail((315,305));sheet.paste(im,(x,y))
            draw.text((x+4,y+308),f"{r['id']} label={r['label']}",fill='black')
        sheet.save(audit/f'labels_{start//16:02d}.jpg')
    summary=dict(labeled_images=len(labeled),labels=dict(Counter(r['label'] for r in labeled)),
        candidate_groups=len(groups),mixed_label_candidate_groups=mixed,
        held_uncertain=sum(r['label']=='uncertain' for r in reviewed),
        new_batch_size=len(selected),new_batch_original_class_counts=dict(Counter(r['original_class'] for r in selected)),
        new_batch_key=batch_key,remaining_available_groups=len(reps)-len(selected),
        no_prior_candidate_group_overlap=True,seed=args.seed,
        status='Structural checks passed. Visual audit and candidate group review must be recorded separately. No final split or new model run.')
    (args.output/'audit_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
