"""Independent coverage check and paired analysis. Uses saved scores only."""
from collections import defaultdict, Counter
from pathlib import Path
import json, math
import numpy as np
from lock_evaluation import ROOT, LOCK, read, check, main as verify, digest
from collect_cohort import write

base=ROOT/'final_test'
dest=Path('../../reports/puncture_v2')
def compute():
    verify(False)
    plan=json.loads(LOCK.read_text())
    roster={r['sha256']:r for r in plan['roster']}
    replay=read(base/'replay.csv')
    check({r['method'] for r in replay}==set(plan['methods']) and len(replay)==56,'Replay coverage')
    stats=[]
    errors=[]
    records=[]
    prediction={}
    for method in plan['methods']:
        part=read(base/(method+'.csv'))
        check(len(part)==len(roster) and {p['sha256'] for p in part}==set(roster),method)
        prediction[method]={}
        cosine=method=='siglip_zero' or method.startswith(('siglip_real5_','siglip_real10_','siglip_mixed10_','siglip_synthetic10_'))
        for p in part:
            i=p['sha256']
            r=roster[i]
            check(p['method']==method and p['domain']==r['domain'] and p['label']==r['label'],'Label mismatch')
            s=float(p['score'])
            check(math.isfinite(s) and (cosine or 0<=s<=1),'Bad score')
            check(int(p['pred'])==int(s>0 if cosine else s>=.5),'Wrong threshold')
            prediction[method][i]=int(p['pred'])
            if p['pred']!=p['label']:
                errors.append(dict(**p,crushed=r['crushed']))
        records.extend(part)
        for dom in ('real','synthetic'):
            ps=[p for p in part if p['domain']==dom]
            c=Counter(p['label']+p['pred'] for p in ps)
            tn,fp,fn,tp=[c[k] for k in ('00','01','10','11')]
            sub=Counter((roster[p['sha256']]['crushed'],p['pred']) for p in ps if p['label']=='0')
            stats.append(dict(method=method,domain=dom,tn=tn,fp=fp,fn=fn,tp=tp,recall=tp/(tp+fn),
                fpr=fp/(fp+tn),f1=2*tp/(2*tp+fp+fn),ba=(tp/(tp+fn)+tn/(tn+fp))/2,
                crushed_fp=sub['1','1'],crushed_n=sub['1','1']+sub['1','0'],
                intact_fp=sub['0','1'],intact_n=sub['0','1']+sub['0','0']))
    check(len(records)==plan['expected_predictions'],'Missing predictions')
    groups=defaultdict(lambda:np.zeros(4))
    for i,r in roster.items():
        if r['domain']!='real':continue
        y=int(r['label'])
        v=groups[r['group']]
        v[y]+=1
        v[2+y]+=int(prediction['siglip_mixed'][i]==y)-int(prediction['siglip_control'][i]==y)
    x=np.array(list(groups.values()))
    draws=np.random.default_rng(42).multinomial(len(x),[1/len(x)]*len(x),size=5000)@x
    draws=draws[(draws[:,:2]>0).all(axis=1)]
    delta=(draws[:,2:]/draws[:,:2]).mean(axis=1)*100
    lo,hi=np.percentile(delta,[2.5,97.5])
    diff=(x.sum(0)[2:]/x.sum(0)[:2]).mean()*100
    primary=dict(change_pp=diff,lower=lo,upper=hi,groups=len(x),skipped=5000-len(draws))
    print(primary)
    write(base/'predictions.csv',records)
    write(base/'errors.csv',errors)
    write(dest/'test_metrics.csv',stats)
    (dest/'test_audit.json').write_text(json.dumps(dict(primary=primary,methods=len(prediction),
        rows=len(records),lock=digest(LOCK),predictions=digest(base/'predictions.csv'),
        replay_max_delta=max(float(r['max_delta']) for r in replay)),indent=2))
    summary=[]
    for dom in ['real','synthetic']:
        by=defaultdict(list)
        for s in stats:
            if s['domain']!=dom:continue
            m=s['method']
            by[m.rsplit('_',1)[0] if m[-1].isdigit() else m].append(s)
        for k,values in by.items():
            row=dict(method=k,domain=dom,runs=len(values))
            for field in ('ba','recall','fpr','f1','tn','fp','fn','tp','crushed_fp','intact_fp'):
                a=[r[field] for r in values]
                row[field]=float(np.mean(a))
                row[field+'_sd']=float(np.std(a,ddof=1)) if len(a)>1 else ''
            summary.append(row)
            print(dom,k,round(row['ba']*100,2),row['fp'],row['fn'])
    write(dest/'test_summary.csv',summary)

if __name__=='__main__':
    compute()
