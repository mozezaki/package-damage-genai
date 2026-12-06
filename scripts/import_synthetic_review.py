"""Validate human review and export equally matched accepted pairs, without training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--batch', type=Path, required=True)
    ap.add_argument('--review', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    assert not args.output.exists(), 'Use a new output folder to preserve review history'
    real = {r['id']: r for r in csv.DictReader(args.manifest.open(encoding='utf-8-sig'))}
    fingerprint = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    expected = {}
    for p in sorted((args.batch/'candidates').glob('pair_*/*.json')):
        m = json.loads(p.read_text(encoding='utf-8'))
        if m.get('arm') not in ['generic', 'targeted']:
            continue
        source = real[m['source_id']]
        assert source['split']=='train' and source['sha256']==m['source_sha256']
        assert m['manifest_sha256']==fingerprint
        assert str(m['intended_label'])==source['label']
        assert hashlib.sha256(p.with_suffix('.png').read_bytes()).hexdigest()==m['output_sha256']
        expected[(m['pair_id'],m['arm'])] = m
    reviewed = {}
    for r in csv.DictReader(args.review.open(encoding='utf-8-sig')):
        key = (r['pair_id'], r['arm'])
        assert key in expected and key not in reviewed, 'Unknown or duplicate review row'
        m = expected[key]
        assert all(str(m[k])==r[k] for k in ['source_id','source_sha256','output_sha256','intended_label'])
        assert r['decision'] in ['', 'accept', 'reject', 'unsure']
        reviewed[key] = r
    assert set(reviewed)==set(expected), 'Missing review rows'
    accepted = []
    for pair in sorted({k[0] for k in expected}):
        if all(reviewed[(pair,arm)]['decision']=='accept' for arm in ['generic','targeted']):
            for arm in ['generic','targeted']:
                m=expected[(pair,arm)]
                accepted.append(dict(pair_id=pair, arm=arm, source_id=m['source_id'],
                                     path=f'candidates/{pair}/{arm}.png', sha256=m['output_sha256'],
                                     label=m['intended_label'], physical_group=m['physical_group'], split='train',
                                     review_notes=reviewed[(pair,arm)]['notes']))
    args.output.mkdir(parents=True)
    (args.output/'human_review.csv').write_bytes(args.review.read_bytes())
    with (args.output/'matched_accepted.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['pair_id','arm','source_id','path','sha256','label','physical_group','split','review_notes']);w.writeheader();w.writerows(accepted)
    summary=dict(reviewed=sum(bool(r['decision']) for r in reviewed.values()),candidates=len(expected),
                 accepted_candidates=sum(r['decision']=='accept' for r in reviewed.values()),matched_pairs=len(accepted)//2,
                 matched_per_arm=len(accepted)//2,positive_per_arm=sum(r['label']==1 and r['arm']=='generic' for r in accepted),
                 negative_per_arm=sum(r['label']==0 and r['arm']=='generic' for r in accepted),
                 rule='Use a source pair only when both arms are human-accepted. Keep original source group and train split.',
                 note='Matching arm class counts does not guarantee 50/50 classes. Review selection may bias retained sources. No training run performed.')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
