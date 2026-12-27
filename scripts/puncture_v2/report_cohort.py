"""Audit paired comparisons and generate the validation report. Never score test data."""
from collections import Counter,defaultdict
import json,hashlib
import numpy as np
from collect_cohort import read, write, root
from classify import MODELS
from pathlib import Path

rows=read(root/'manifest.csv')
data={r['sha256']:r for r in rows}
val={k for k,r in data.items() if r['split']=='validation'}
assert len(data)==len(rows)==2130 and len(val)==323
for field in ['group','pixels']:
    assert len({(r[field],r['split']) for r in rows})==len({r[field] for r in rows})
prior=defaultdict(set)
for r in read('real_v1_preserved.csv'):
    if r['sha256'] in data:
        assert data[r['sha256']]['split']==r['split']
        prior[r['group']].add(r['split'])
assert all(len(g)==1 for g in prior.values())
lines=['# Package punctures | Validation study','',
       'This comparison uses a frozen image encoder and a learned two-class head. All models use their pretrained image processors at 224 × 224, five epochs, AdamW at 0.001, batch size 8, seed 42 and threshold 0.5. The test partition remains reserved.','',
       '## Dataset composition','',
       'One visually confirmed duplicate was excluded from 2,131 reviewed files. Each row below counts images. The positive class requires a visible through-hole. A crushed box without a hole is negative.','',
       '| Source | No hole | Hole | Train | Validation | Test |','|---|---:|---:|---:|---:|---:|']
for source in sorted({r['source'] for r in rows})+['Total']:
    part=[r for r in rows if source in ('Total',r['source'])]
    c=Counter(r['label'] for r in part)
    s=Counter(r['split'] for r in part)
    lines.append(f"| {source} | {c['0']} | {c['1']} | {s['train']} | {s['validation']} | {s['test']} |")
lines+=['','Apizee has 462 positives in 713 images, while PackageV2 has 16 in 138. Source-specific patterns could influence predictions. The synthetic pool includes 191 punctured and 208 unpunctured crushed boxes. Crush status is missing for 834 real images.','',
'The split preserves historical assignments for retained images. Related filenames, likely capture bursts, within-batch FLUX scenes and perceptual matches stay together. The screen used a 64-bit perceptual hash with quarter turns and Hamming distance up to eight. It found 32 candidate pairs. Grouping is conservative and cannot guarantee distinct physical boxes.','',
'## Validation results','',
'The first three conditions use 600 training images each, evenly split by label. Mixed uses 300 real and 300 synthetic images. Control uses exactly the 300 real images in mixed. The control comparison also changes the number of optimizer steps.','',
'Balanced accuracy averages sensitivity and specificity. Recall measures detected punctures. False alarms count intact or crushed negatives predicted as punctured.','',
'| Encoder | Training | Real balanced accuracy | Real recall | Real F1 | False alarms / 92 | Misses / 95 | Synthetic balanced accuracy |','|---|---|---:|---:|---:|---:|---:|---:|']
trains={}
errors=[]
metrics=[]
comparisons=[]
for model in MODELS:
    predictions={}
    for arm in ['real','synthetic','mixed','control']:
        result=json.loads((root/f'{model}_{arm}/results.json').read_text())
        assert result['model']==MODELS[model]
        train=set(result['training'])
        assert train==trains.setdefault(arm,train)
        assert len(train)==(300 if arm=='control' else 600)
        assert all(data[k]['split']=='train' for k in train)
        ps=result['predictions']
        assert {p['sha256'] for p in ps}==val and len(ps)==len(val)
        predictions[arm]={p['sha256']:p['pred'] for p in ps}
        for p in ps:
            r=data[p['sha256']]
            assert int(r['label'])==p['label'] and r['domain']==p['domain']
            if p['label']!=p['pred']:
                errors.append(dict(model=model,arm=arm,source=r['source'],path=r['path'],crushed=r['crushed'],**p))
        for dom,stats in result['stats'].items():
            neg=[p for p in ps if p['domain']==dom and not p['label'] and data[p['sha256']]['crushed']=='1']
            metrics.append(dict(model=model,arm=arm,domain=dom,**stats,crushed_fp=sum(p['pred'] for p in neg),crushed_negatives=len(neg)))
        a,b=result['stats']['real'],result['stats']['synthetic']
        lines.append(f"| {model} | {arm} | {a['balanced_accuracy']:.2%} | {a['recall']:.2%} | {a['f1']:.2%} | {a['fp']} | {a['fn']} | {b['balanced_accuracy']:.2%} |")
    for baseline in ['real','control']:
        groups=defaultdict(lambda:np.zeros(4))
        for k in sorted(val):
            r=data[k]
            if r['domain']!='real':continue
            y=int(r['label'])
            v=groups[r['group']]
            v[y]+=1
            v[2+y]+=int(predictions['mixed'][k]==y)-int(predictions[baseline][k]==y)
        x=np.array(list(groups.values()))
        draws=np.random.default_rng(42).multinomial(len(x),[1/len(x)]*len(x),size=5000)@x
        delta=(draws[:,2:]/draws[:,:2]).mean(axis=1)*100
        lo,hi=np.percentile(delta,[2.5,97.5])
        diff=(x.sum(0)[2:]/x.sum(0)[:2]).mean()*100
        comparisons.append(f'| {model} | mixed minus {baseline} | {diff:+.2f} | {lo:+.2f} to {hi:+.2f} |')
assert trains['control']=={k for k in trains['mixed'] if data[k]['domain']=='real'}
lines+=['','## Effect of synthetic training images on real validation','',
'Changes are in percentage points of balanced accuracy. The paired 95% intervals use 5,000 resamples of real validation groups. They reflect validation sampling uncertainty for these fitted models. Training variation requires repeated seeds.','',
'| Model | Comparison | Change | 95% interval |','|---|---|---:|---:|',*comparisons,'','## False alarms on confirmed crushed negatives','',
'| Model | Training | Real | Synthetic |','|---|---|---:|---:|']
for a,b in zip(metrics[::2],metrics[1::2]):
    lines.append(f"| {a['model']} | {a['arm']} | {a['crushed_fp']} / {a['crushed_negatives']} | {b['crushed_fp']} / {b['crushed_negatives']} |")
lines+=['','Only five real validation negatives have confirmed crushing. Results for that subgroup are exploratory. Unknown status is excluded from these denominators.','',
'## Last-block fine-tuning','',
'SigLIP 2 with mixed training led the frozen comparison on real balanced accuracy. These runs unfreeze its last vision transformer block at a learning rate of 0.00001. The head stays at 0.001. The same 600 images are used each time. The seeds vary initialization and shuffle order.','',
'| Seed | Real balanced accuracy | Real recall | False alarms | Misses | Synthetic balanced accuracy |','|---|---:|---:|---:|---:|---:|']
scores=[]
for seed in (42,43,44):
    job=root/f'siglip_tune_{seed}'/'results.json'
    if not job.exists():
        continue
    run=json.loads(job.read_text())
    assert run['args']['seed']==seed and run['args']['tune']
    assert set(run['training'])==trains['mixed']
    assert {p['sha256'] for p in run['predictions']}==val
    a,b=run['stats']['real'],run['stats']['synthetic']
    scores.append(a['balanced_accuracy'])
    lines.append(f"| {seed} | {scores[-1]:.2%} | {a['recall']:.2%} | {a['fp']} | {a['fn']} | {b['balanced_accuracy']:.2%} |")
    for dom,stats in run['stats'].items():
        neg=[p for p in run['predictions'] if p['domain']==dom and not p['label'] and data[p['sha256']]['crushed']=='1']
        metrics.append(dict(model='siglip',arm=f'tune_{seed}',domain=dom,**stats,crushed_fp=sum(p['pred'] for p in neg),crushed_negatives=len(neg)))
    for p in run['predictions']:
        r=data[p['sha256']]
        if p['label']!=p['pred']:
            errors.append(dict(model='siglip',arm=f'tune_{seed}',source=r['source'],path=r['path'],crushed=r['crushed'],**p))
if len(scores)==3:
    lines+=['',f'Mean real balanced accuracy was {np.mean(scores):.2%} with a sample standard deviation of {np.std(scores,ddof=1)*100:.2f} percentage points. Only seed 42 has a directly matched frozen run.']
else:
    lines+=['','Fine-tuning results are incomplete.']
lines+=['','## Interpretation','',
'With SigLIP 2, replacing half of the real training examples with synthetic images reduced missed punctures from 12 to 6 and increased false alarms from 1 to 5. All paired intervals include zero. These results do not establish a consistent benefit from synthetic data.','',
'Each synthetic-only model scored 100% on synthetic validation but only 73% to 81% on real photos. Synthetic performance alone would overstate practical performance. The test set should stay reserved until the model and decision threshold are fixed.']
lines+=['','## Reproducibility','', 'Manifest SHA-256  '+hashlib.sha256((root/'manifest.csv').read_bytes()).hexdigest(),'']
for key,name in MODELS.items():
    lines.append(f"- {name} at {(Path('weights')/key/'revision.txt').read_text().strip()}")
write(root/'errors.csv',errors)
write(root/'metrics.csv',metrics)
(root/'Validation.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if len(scores)==3:
    target=Path('../../reports/puncture_v2')
    target.mkdir(exist_ok=True)
    (target/'Validation.md').write_bytes((root/'Validation.md').read_bytes())
    write(target/'metrics.csv',metrics)
print(*comparisons,sep='\n')
