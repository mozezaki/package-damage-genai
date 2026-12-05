"""Validate a returned labeling CSV and extend a provisional main-data manifest.

Preserves existing holds and human labels. Does not assign test splits or train.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from prepare_main_dataset import write_csv


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--answers', type=Path, required=True)
    ap.add_argument('--batch', type=Path, required=True)
    ap.add_argument('--previous', type=Path, required=True)
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new output folder to preserve audit snapshots.')
    answers = read(args.answers)
    manifest = {r['id']: r for r in read(args.batch/'batch_manifest.csv')}
    previous = read(args.previous)
    if not answers or len(answers) != len({r['id'] for r in answers}):
        raise ValueError('Empty answers or duplicate IDs')
    old_sha = {r['sha256'] for r in previous}
    old_groups = {r['candidate_group'] for r in previous}
    records = []
    for r in answers:
        if r['id'] not in manifest:
            raise ValueError('Unknown ID: '+r['id'])
        item = manifest[r['id']]
        assert r['sha256']==item['sha256'], 'Source hash mismatch'
        assert r['label'] in {'0','1','uncertain'}, 'Invalid label'
        assert all(r[k] in {'0','1'} for k in ('graphics','tape','marks')), 'Invalid feature tag'
        assert r['sha256'] not in old_sha, 'Previously included source'
        assert item['candidate_group'] not in old_groups, 'Previously included candidate group'
        assert item['group_touches_pilot']=='False', 'Pilot-relative source'
        assert hashlib.sha256((args.dataset/item['path']).read_bytes()).hexdigest()==r['sha256'], 'Source changed'
        records.append(dict(id=r['id'], path='data/raw/boxcondition_v1/'+item['path'],
            sha256=r['sha256'], label=r['label'], candidate_group=item['candidate_group'],
            previous_physical_group='', origin=args.batch.name, graphics=r['graphics'],
            tape=r['tape'], marks=r['marks'], notes=r['notes'], split='unassigned',
            status='hold_uncertain' if r['label']=='uncertain' else 'pending_visual_and_group_audit'))
    merged = previous + [r for r in records if r['label']!='uncertain']
    assert len({r['sha256'] for r in merged})==len(merged)
    assert len({r['id'] for r in merged})==len(merged)
    counts = Counter(r['label'] for r in answers)
    summary = dict(batch=args.batch.name, reviewed=len(answers), queued=len(manifest),
        unanswered=len(manifest)-len(answers), labels=dict(counts),
        all_ids_and_source_hashes_verified=True, duplicate_ids=0, overlap_with_previous_labeled=0,
        features_among_decisive={k:sum(r[k]=='1' for r in answers if r['label']!='uncertain') for k in ('graphics','tape','marks')},
        combined_provisional_labeled=len(merged),combined_labels=dict(Counter(r['label'] for r in merged)),
        previous_audit_holds_preserved=sum(r['status']=='hold_for_adjudication' for r in previous),
        unflagged_or_not_yet_screened=len(merged)-sum(r['status']=='hold_for_adjudication' for r in merged),
        answers_sha256=hashlib.sha256(args.answers.read_bytes()).hexdigest(),
        status='Imported human answers; old audit holds preserved. New images need visual/group audit. No final accepted count, split or new model result.')
    target=args.batch/'human_labels.csv'
    if target.exists() and target.read_bytes()!=args.answers.read_bytes():
        raise FileExistsError('An existing different human review must not be overwritten.')
    args.output.mkdir(parents=True)
    target.write_bytes(args.answers.read_bytes())
    write_csv(args.output/'reviewed_candidates.csv',records)
    write_csv(args.output/'combined_provisional_manifest.csv',merged)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
