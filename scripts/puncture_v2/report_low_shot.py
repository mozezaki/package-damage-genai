"""Independently check support and prediction records and publish aggregate scores only."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

root = Path('cohort_v1/low_shot')
out = Path('../../reports/puncture_v2')
out.mkdir(exist_ok=True, parents=True)
def read(p):
    with p.open(encoding='utf8') as f:
        return list(csv.DictReader(f))

data = {r['sha256']:r for r in read(root.parent/'manifest.csv')}
val = {i for i,r in data.items() if r['split']=='validation'}
protocol = json.loads((root/'protocol.json').read_text())
supports = defaultdict(list)
for r in read(root/'supports.csv'):
    i = r['sha256']
    assert data[i]['split']=='train' and data[i]['label']==r['label']
    supports[r['arm'],r['seed']].append(i)
assert len(supports)==40
for (arm,seed),ids in list(supports.items()):
    assert len(ids)==len({data[i]['group'] for i in ids})
    counts = Counter((data[i]['domain'],data[i]['label']) for i in ids)
    for y in ('0','1'):
        assert [counts[d,y] for d in ('real','synthetic')]==protocol['arms'][arm]
    assert set(supports['real5',seed])==set(supports['mixed10',seed]) & set(supports['real10',seed])
    assert set(supports['mixed10',seed]) <= set(supports['real5',seed]+supports['synthetic10',seed])
evaluated = defaultdict(set)
conf = defaultdict(Counter)
for r in read(root/'predictions.csv'):
    key = (r['arm'],r['seed'])
    i = r['sha256']
    assert i in val and i not in evaluated[key]
    assert data[i]['label']==r['label'] and data[i]['domain']==r['domain']
    assert int(r['pred'])==int(float(r['cosine_margin'])>0)
    evaluated[key].add(i)
    conf[key+(r['domain'],)][r['label']+r['pred']]+=1
assert set(evaluated)==set(supports)|{('zero','')}
assert all(s==val for s in evaluated.values())
rows=read(root/'metrics.csv')
assert len(rows)==len(conf)==82
for r in rows:
    c=conf.pop((r['arm'],r['seed'],r['domain']))
    assert [c[k] for k in ('00','01','10','11')]==[int(r[k]) for k in ('tn','fp','fn','tp')]
labels={'zero':'Text only','real5':'5 real','real10':'10 real','mixed10':'5 real + 5 synthetic','synthetic10':'10 synthetic'}
lines=['# SigLIP 2 | Zero-shot and few-shot validation','',
'Each method saw the same 187 real and 136 synthetic validation images. No test image was used. Counts below are examples **per class**. The model weights stayed frozen.','',
'| Examples per class | Real balanced accuracy | Synthetic balanced accuracy | Real recall | Real false-alarm rate | Real F1 |',
'|---|---:|---:|---:|---:|---:|']
def scores(arm,d,k):
    return [float(r[k]) for r in rows if r['arm']==arm and r['domain']==d]
def display(arm,d,k='balanced_accuracy'):
    v=scores(arm,d,k)
    return f'{mean(v):.2%}' + (f' (+/- {100*stdev(v):.2f} pp)' if len(v)>1 and k=='balanced_accuracy' else '')
for a,name in labels.items():
    lines.append(f"| {name} | {display(a,'real')} | {display(a,'synthetic')} | {display(a,'real','recall')} | {display(a,'real','fpr')} | {display(a,'real','f1')} |")
lines+=['','Values average ten selections of training examples, except for the single fixed text comparison. Spread is sample SD in percentage points across selections. It does not measure uncertainty across new validation datasets.','',
'## Comparison on real photos','']
for baseline in ('real5','real10'):
    pairs=[100*(m-b) for m,b in zip(scores('mixed10','real','balanced_accuracy'),scores(baseline,'real','balanced_accuracy'))]
    lines.append(f"- Mixed minus {labels[baseline]} per class averaged {mean(pairs):+.2f} points. Mixed scored higher in {sum(x>0 for x in pairs)} of 10 paired draws.")
lines+=['','## Fixed procedure','',
'Zero-shot compares a normalized image vector with two normalized text vectors. The class descriptions in label order are','',
*['- '+p for p in protocol['prompts']],'',
'Few-shot uses one prototype per class. Average normalized support image vectors, normalize the mean and choose the higher cosine similarity. Ties select no hole. Score margins are not calibrated probabilities. No gradient updates or validation threshold search were used.','',
'Seeds 42 through 51 sample training examples from distinct groups. Each mixed draw retains the five real examples per class from the smaller control and adds five synthetic ones from the synthetic draw. The larger real control retains those same five real examples and adds five real examples per class.','',
'The support pool, model and validation split are fixed across draws. The choice of SigLIP 2 follows earlier validation comparisons. Zero-shot here means no labeled support images in the prediction rule. This is exploratory validation.','',
'Run low_shot.py then report_low_shot.py from outputs/puncture_v2 with the local SigLIP 2 checkpoint and tokenizer. The private low_shot directory under cohort_v1 retains protocol.json, supports.csv, predictions.csv and metrics.csv.','',
'Checkpoint revision '+protocol['revision'],'','Manifest SHA-256 '+protocol['manifest']]
(out/'LowShot.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
(out/'low_shot_metrics.csv').write_bytes((root/'metrics.csv').read_bytes())
print(*lines[:16],sep='\n')
