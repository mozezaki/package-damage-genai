"""Verify published scores without data downloads, weights or a GPU."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2] / "reports/puncture_v2"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def metrics(labels, predictions):
    check(labels.keys() == predictions.keys(), "Mismatched image roster")
    counts = Counter((y, predictions[key]) for key, y in labels.items())
    tn, fp, fn, tp = [counts[k] for k in [(0,0), (0,1), (1,0), (1,1)]]
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, recall=tp/(tp+fn), fpr=fp/(tn+fp),
                f1=2*tp/(2*tp+fp+fn), ba=(tp/(tp+fn)+tn/(tn+fp))/2)


def compare(row, actual):
    for key, value in actual.items():
        if key in row:
            check(math.isclose(value, float(row[key])), f"Metric mismatch {key}: {row}")


def main():
    audit=json.loads((ROOT/'test_audit.json').read_text())
    raw=(ROOT/'predictions.csv').read_bytes()
    check(audit['predictions'] in {hashlib.sha256(b).hexdigest() for b in
          [raw,raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')]},'Prediction digest mismatch')
    cohort=read('cohort')
    groups={}
    for r in cohort:
        check(groups.setdefault(r['group'],r['split'])==r['split'],'Group crosses split')
    check(len(cohort)==len({r['sha256'] for r in cohort})==2130,'Duplicate or missing images')
    check(Counter(r['split'] for r in cohort)==dict(train=1488,validation=323,test=319),'Split counts')
    check(sum(int(r['retained']) for r in read('generation'))==892,'Generation count')
    roster=read('roster')
    check({r['sha256'] for r in roster}=={r['sha256'] for r in cohort if r['split']=='test'},'Wrong test IDs')
    truth={d:{r['sha256']:int(r['label']) for r in roster if r['domain']==d} for d in ['real','synthetic']}
    out=defaultdict(dict)
    for r in read('predictions'):
        d,m,i=r['domain'],r['method'],r['sha256']
        score=float(r['score'])
        check(math.isfinite(score) and r['score_type'] in ('softmax','cosine_margin'),'Bad score')
        pred=int(score>=.5 if r['score_type']=='softmax' else score>0)
        check(i not in out[d,m] and truth[d][i]==int(r['label']) and pred==int(r['pred']),'Bad decision')
        out[d,m][i]=pred
    expected=read('test_metrics')
    check(len(out)==len(expected)==112 and sum(map(len,out.values()))==17864,'Run coverage')
    for r in expected:
        d=r['domain']
        compare(r,metrics(truth[d],out[d,r['method']]))
    print('Verified 2,130 images, 56 configurations, 17,864 decisions and 112 metric rows.')
    delta=defaultdict(lambda:[0,0,0,0])
    for r in roster:
        if r['domain']=='real':
            i,y=r['sha256'],int(r['label'])
            v=delta[r['group']]
            v[y]+=1
            v[y+2]+=int(out['real','siglip_mixed'][i]==y)-int(out['real','siglip_control'][i]==y)
    change=50*sum(sum(v[k+2] for v in delta.values())/sum(v[k] for v in delta.values()) for k in (0,1))
    check(math.isclose(change,audit['primary']['change_pp']),'Primary difference')
    print(f'Real test augmentation effect: {change:+.2f} percentage points')
    try:
        import numpy as np
    except ImportError:
        print('Install NumPy to also replay the bootstrap interval.')
    else:
        n=len(delta)
        draws=np.random.default_rng(42).multinomial(n,[1/n]*n,size=5000)@np.array(list(delta.values()))
        lo,hi=np.percentile((draws[:,2:]/draws[:,:2]).mean(axis=1)*100,[2.5,97.5])
        compare(audit['primary'],dict(lower=lo,upper=hi))
        print(f'Paired 95% interval: [{lo:+.2f}, {hi:+.2f}]')
    split=read('transfer_split')
    check({r['id'] for r in split}=={r['id'] for r in read('pair_review') if r['decision']=='accept'},'Review mismatch')
    check(Counter(r['split'] for r in split)==dict(train=130,test=72,excluded=27),'Pair counts')
    for key in ['id','base_model','texture']:
        a,b=({r[key] for r in split if r['split']==s} for s in ['train','test'])
        check(a.isdisjoint(b),'Shared '+key)
    ids={r['id'] for r in split if r['split']=='test'}
    truth['parcel']={(i,y):y for i in ids for y in [0,1]}
    runs=defaultdict(dict)
    for seed in ['42','43','44']:
        method='siglip_tune_'+seed
        for d in ['real','synthetic']:
            runs[d,'baseline',seed]=out[d,method]
        for r in read('pair_scores'):
            if r['id'] in ids and r['method']==method:
                for y,k in enumerate(['original','edited']):
                    runs['parcel','baseline',seed][r['id'],y]=int(float(r[k])>=.5)
    for r in read('transfer_scores'):
        d,y=r['domain'],int(r['label'])
        i=(r['id'],y) if d=='parcel' else r['sha256']
        run=runs[d,r['arm'],r['seed']]
        check(i not in run and truth[d][i]==y and (float(r['score'])>=.5)==int(r['pred']),'Transfer mismatch')
        run[i]=int(r['pred'])
    results=defaultdict(list)
    for r in read('transfer_metrics'):
        d=r['domain']
        run=runs[d,r['arm'],r['seed']]
        actual=metrics(truth[d],run)
        if d=='parcel':
            actual['both']=sum(run[i,0]==0 and run[i,1]==1 for i in ids)
        compare(r,actual)
        results[d,r['arm']].append(actual['ba'])
    check(len(results)==9 and all(len(x)==3 for x in results.values()),'Incomplete transfer study')
    for k,v in sorted(results.items()):
        print(*k,f'{mean(v):.2%}')


if __name__=='__main__':
    main()
