"""Validate exported human review against saved FLUX artifacts; never train."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('review', type=Path)
    args = ap.parse_args()
    batch = ROOT / 'outputs/flux_main_200_v1'
    plan = json.loads((batch / 'plan.json').read_text())
    manifest = ROOT / 'reports/main_dataset/v1/manifest.csv'
    assert sha(manifest) == plan['manifest_sha256']
    current = {r['id']:r for r in csv.DictReader(manifest.open(encoding='utf-8'))}
    expected = {(t['pair_id'],t['arm']):t for t in plan['trials']}
    rows = list(csv.DictReader(args.review.open(encoding='utf-8-sig')))
    assert len(rows) == len(expected) == 200
    seen, enriched = set(), []
    for row in rows:
        key = row['pair_id'],row['arm']
        assert key not in seen and key in expected
        seen.add(key)
        trial = expected[key]
        meta = json.loads((batch / key[0] / (key[1]+'.json')).read_text())
        for field in ['source_id','source_sha256','output_sha256','intended_label']:
            assert str(meta[field]) == row[field], (key,field)
        source = current[row['source_id']]
        assert source['split'] == 'train' and source['sha256'] == row['source_sha256']
        assert sha(batch / key[0] / (key[1]+'.png')) == row['output_sha256']
        assert row['decision'] in ('accept','reject','unsure','')
        hold = ('missing_decision' if not row['decision'] else
                'accepted_but_note_says_no_visible_difference' if row['decision']=='accept' and 'no visible difference' in row['notes'].lower() else
                'unsure' if row['decision']=='unsure' else '')
        enriched.append(dict(**row,kind=trial['kind'],physical_group=source['physical_group'],
                             effective_status='hold' if hold else row['decision'],hold_reason=hold))
    assert seen == set(expected)
    pairs = collections.defaultdict(list)
    for r in enriched: pairs[r['pair_id']].append(r)
    matched = [r for pair in pairs.values() if all(x['effective_status']=='accept' for x in pair) for r in pair]
    summary = dict(total=200, review_sha256=sha(args.review),
        raw_decisions={arm:dict(collections.Counter(r['decision'] or 'blank' for r in enriched if r['arm']==arm)) for arm in ('generic','targeted')},
        effective_status={arm:dict(collections.Counter(r['effective_status'] for r in enriched if r['arm']==arm)) for arm in ('generic','targeted')},
        targeted_by_kind={kind:dict(collections.Counter(r['effective_status'] for r in enriched if r['arm']=='targeted' and r['kind']==kind)) for kind in ('graphics','tape','straps')},
        accepted_by_class={arm:dict(collections.Counter(r['intended_label'] for r in enriched if r['arm']==arm and r['effective_status']=='accept')) for arm in ('generic','targeted')},
        matched_pairs=len(matched)//2,
        matched_pairs_by_class=dict(collections.Counter(r['intended_label'] for r in matched if r['arm']=='targeted')),
        holds=[{k:r[k] for k in ('pair_id','arm','decision','notes','hold_reason')} for r in enriched if r['effective_status']=='hold'],
        output_hashes_verified=200, all_sources_in_train=True, training_performed=False)
    out = batch / ('review_audit_'+sha(args.review)[:12])
    out.mkdir(exist_ok=True)
    (out/'submitted_review.csv').write_bytes(args.review.read_bytes())
    for name, data in [('review_status.csv',enriched),('accepted_candidates.csv',[r for r in enriched if r['effective_status']=='accept']),('matched_candidates.csv',matched)]:
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            writer = csv.DictWriter(f,fieldnames=list(enriched[0]));writer.writeheader();writer.writerows(data)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    print('Saved audit to '+str(out))

if __name__ == '__main__': main()
