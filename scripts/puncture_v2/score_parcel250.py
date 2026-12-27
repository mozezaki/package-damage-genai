"""Exploratory transfer study. Uses frozen decisions, never trains or changes R06."""
import json, csv, sys
from pathlib import Path
from collections import defaultdict
from collect_cohort import write, read

P=Path('parcel250')
def summarize(records, target, keep):
    groups=defaultdict(list)
    for r in records:
        if r['id'] in keep:
            for condition in [r['condition'],'all']:
                groups[r['method'],condition].append(r)
    result=[]
    for (name,cond),rs in groups.items():
        n=len(rs)
        a=[float(r['original']) for r in rs]
        b=[float(r['edited']) for r in rs]
        fp=sum(x>=.5 for x in a)
        tp=sum(x>=.5 for x in b)
        paired=sum(x<.5<=y for x,y in zip(a,b))
        result.append(dict(method=name,condition=cond,n_pairs=n,tn=n-fp,fp=fp,fn=n-tp,tp=tp,
            recall=tp/n,false_alarm_rate=fp/n,balanced_accuracy=(tp+n-fp)/(2*n),
            both_correct=paired,pair_accuracy=paired/n,score_increased=sum(y>x for x,y in zip(a,b))/n))
    if not result:
        raise ValueError('No eligible pairs')
    write(target,result)

def score():
    from evaluate_locked import heads,digest,audit,torch
    audit.main(False)
    plan=json.loads((P/'plan.json').read_text())
    inputs=[]
    for r in plan:
        a=P/'input'/(r['id']+'.png')
        b=P/'output'/(r['id']+'_00001_.png')
        assert r['sha256']==digest(a)
        for path in (a,b):
            inputs.append(dict(path=str(path.resolve()),sha256=digest(path)))
    assert len(inputs)==len(set(r['sha256'] for r in inputs))==500
    records=[]
    with torch.inference_mode():
        for k in ['siglip','dino','convnext']:
            names=[k+'_'+arm for arm in ('control','real','mixed','synthetic')]
            if k=='siglip':names+=['siglip_tune_'+str(i) for i in (42,43,44)]
            for name,scores in heads(k,inputs,names):
                assert len(scores)==500
                for j,r in enumerate(plan):
                    records.append(dict(id=r['id'],pair_id=r['pair_id'],condition=r['condition'],style=r['style'],
                        method=name,original=scores[j*2],edited=scores[j*2+1],source_sha256=r['sha256'],
                        edit_sha256=inputs[j*2+1]['sha256']))
                print('Scored',name,flush=True)
    assert len(records)==3750
    write(P/'scores.csv',records)
    summarize(records,P/'provisional.csv',{r['id'] for r in plan})

if __name__=='__main__':
    if len(sys.argv)==1:
        score()
    else:
        d=read(sys.argv[1])
        assert len(d)==250 and {r['id'] for r in d}=={r['id'] for r in json.loads((P/'plan.json').read_text())}
        assert all(r['decision'] in ('accept','reject','unclear') for r in d)
        summarize(read(P/'scores.csv'),P/'reviewed.csv',{r['id'] for r in d if r['decision']=='accept'})
