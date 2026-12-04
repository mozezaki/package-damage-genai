"""Inventory source images and prepare a blind, offline human-labeling batch.

Grouping is conservative candidate screening, not verified physical identity.
No source image is modified; no train/test split or automatic label is assigned.
"""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import imagehash
from PIL import Image, ImageOps


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class HashIndex:
    """BK tree over 64-bit perceptual hashes; query by Hamming distance."""
    def __init__(self):
        self.root = None

    def add(self, value, index):
        node = self.root
        if node is None:
            self.root = [value, [index], {}]
            return
        while True:
            distance = (value ^ node[0]).bit_count()
            if distance == 0:
                node[1].append(index)
                return
            if distance not in node[2]:
                node[2][distance] = [value, [index], {}]
                return
            node = node[2][distance]

    def query(self, value, radius=8):
        stack = [self.root] if self.root else []
        while stack:
            node = stack.pop()
            distance = (value ^ node[0]).bit_count()
            if distance <= radius:
                for index in node[1]:
                    yield index, distance
            stack.extend(child for edge, child in node[2].items()
                         if distance-radius <= edge <= distance+radius)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--pilot', type=Path, default=Path('reports/midterm/reviewed_manifest.csv'))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=120)
    ap.add_argument('--seed', type=int, default=20261205)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a fresh output folder to preserve existing reviews.')
    if args.batch_size < 1:
        ap.error('Batch size must be positive.')
    args.output.mkdir(parents=True)
    pilot = list(csv.DictReader(args.pilot.open(encoding='utf-8-sig')))
    pilot_sha = {r['sha256'] for r in pilot}
    rows, parents, links, errors = [], [], [], []
    seen_sha, seen_name = {}, {}
    tree = HashIndex()

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i, j, reason, distance=''):
        parents[find(i)] = find(j)
        links.append(dict(a=rows[i]['id'], b=rows[j]['id'], reason=reason, distance=distance))

    paths = sorted(p for p in args.dataset.rglob('*')
                   if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'})
    for n, path in enumerate(paths):
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            with Image.open(path) as src:
                im = ImageOps.exif_transpose(src).convert('RGB')
                size = im.size
                variants = [im.rotate(a, expand=True) for a in (0, 90, 180, 270)]
                variants += [ImageOps.mirror(v) for v in variants[:]]
                hashes = [int(str(imagehash.phash(v)), 16) for v in variants]
        except Exception as exc:
            errors.append(dict(path=path.relative_to(args.dataset).as_posix(), error=str(exc)))
            continue
        i = len(rows)
        relative = path.relative_to(args.dataset).as_posix()
        rows.append(dict(id=f'source_{i:04d}', path=relative, sha256=sha,
                         original_class=path.parent.name, width=size[0], height=size[1],
                         candidate_group='', prior_review=sha in pilot_sha, group_touches_pilot=False))
        parents.append(i)
        if sha in seen_sha:
            join(i, seen_sha[sha], 'exact_sha256')
        seen_sha[sha] = i
        family = path.name.split('.rf.')[0].lower()
        if family in seen_name:
            join(i, seen_name[family], 'same_export_stem')
        seen_name[family] = i
        hits = {}
        for h in hashes:
            for j, distance in tree.query(h):
                hits[j] = min(hits.get(j, 65), distance)
        for j, distance in hits.items():
            join(i, j, 'rotation_mirror_phash_candidate', distance)
        tree.add(hashes[0], i)
        if (n+1) % 250 == 0:
            print(f'Inspected {n+1}/{len(paths)} files', flush=True)
    # Preserve already reviewed physical grouping, in addition to image matching.
    prior_groups = {}
    for r in pilot:
        i = seen_sha.get(r['sha256'])
        if i is not None and r['physical_group']:
            if r['physical_group'] in prior_groups:
                join(i, prior_groups[r['physical_group']], 'existing_pilot_group')
            prior_groups[r['physical_group']] = i
    roots = sorted({find(i) for i in range(len(rows))})
    names = {root: f'candidate_{k:04d}' for k, root in enumerate(roots)}
    touched = {find(i) for i, r in enumerate(rows) if r['prior_review']}
    for i, r in enumerate(rows):
        r['candidate_group'] = names[find(i)]
        r['group_touches_pilot'] = find(i) in touched
    rng = random.Random(args.seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    representatives = {}
    for r in shuffled:
        if not r['group_touches_pilot']:
            representatives.setdefault(r['candidate_group'], r)
    pools = {}
    for r in representatives.values():
        pools.setdefault(r['original_class'], []).append(r)
    selected = []
    # Balance original source strata only for coverage; original labels stay hidden.
    while len(selected) < args.batch_size and any(pools.values()):
        for key in sorted(pools):
            if pools[key] and len(selected) < args.batch_size:
                selected.append(pools[key].pop())
    rng.shuffle(selected)
    assert len({r['candidate_group'] for r in selected}) == len(selected)
    assert not any(r['sha256'] in pilot_sha or r['group_touches_pilot'] for r in selected)
    write_csv(args.output/'inventory.csv', rows)
    if links:
        write_csv(args.output/'group_candidates.csv', links)
    write_csv(args.output/'pilot_labels_preserved.csv', pilot)
    if not selected:
        raise ValueError('No new candidate groups available.')
    write_csv(args.output/'batch_manifest.csv', selected)
    (args.output/'images').mkdir()
    for r in selected:
        with Image.open(args.dataset/r['path']) as src:
            im = ImageOps.exif_transpose(src).convert('RGB')
            im.thumbnail((900, 900))
            im.save(args.output/'images'/f"{r['id']}.jpg", quality=95)
    summary = dict(source_files=len(paths), decoded=len(rows), unique_sha256=len(seen_sha),
                   decode_errors=errors, prior_reviewed=len(pilot), prior_retained=sum(r['decision']=='keep' for r in pilot),
                   heuristic_candidate_groups=len(roots), groups_touching_pilot=len(touched),
                   available_new_candidate_groups=len(representatives), batch_size=len(selected),
                   original_class_sampling=dict(Counter(r['original_class'] for r in selected)),
                   seed=args.seed, label_status='New batch is unlabeled; no final split assigned.',
                   limitation='Filename and pHash links are provisional; collisions and missed related views require review. Existing pilot remains development-only.')
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2))
    template = Path(__file__).with_name('dataset_review_template.html').read_text(encoding='utf-8')
    public = [dict(id=r['id'], sha256=r['sha256']) for r in selected]
    batch_key = hashlib.sha256(json.dumps(public).encode()).hexdigest()[:16]
    (args.output/'review.html').write_text(template.replace('__ITEMS__', json.dumps(public)).replace('__BATCH_KEY__', batch_key), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
