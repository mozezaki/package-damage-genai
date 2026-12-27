"""Compare paired predictions for the prespecified transfer split."""
from pathlib import Path
from collections import defaultdict
from statistics import mean
from collect_cohort import read,write
import numpy as np
P=Path('parcel250')
O=P/'transfer'
C=Path('cohort_v1')
groups={r['sha256']:r['group'] for r in read(C/'manifest.csv')}
pairs={r['id']:r for r in read(O/'split.csv') if r['split']=='test'}
pred={}
metrics=[]
arms=['baseline','flux','parcel']
seeds=[42,43,44]
domains=['parcel','real','synthetic']
for seed in seeds:
    m='siglip_tune_'+str(seed)
    baseline=read(C/'final_test'/(m+'.csv'))
    for r in read(P/'scores.csv'):
        if r['method']==m and r['id'] in pairs:
            for i,k in enumerate(['original','edited']):
                baseline.append(dict(domain='parcel',id=r['id'],label=i,sha256=r[['source_sha256','edit_sha256'][i]],pred=int(float(r[k])>=.5)))
    for arm in arms:
        rows=baseline if arm=='baseline' else read(O/f'{arm}_{seed}.csv')
        for domain,n in zip(domains,[144,184,135]):
            rr={r['sha256']:r for r in rows if r['domain']==domain}
            assert len(rr)==n
            pred[domain,arm,seed]=rr
            assert {k:int(v['label']) for k,v in rr.items()}=={k:int(v['label']) for k,v in pred[domain,'baseline',42].items()}
            outcomes=defaultdict(list)
            for r in rr.values():outcomes[int(r['label'])].append(int(r['pred']))
            tn=outcomes[0].count(0);tp=sum(outcomes[1])
            recall=mean(outcomes[1]);fpr=mean(outcomes[0])
            both=''
            if domain=='parcel':
                errors={r['id'] for r in rr.values() if int(r['label'])!=int(r['pred'])}
                both=len(pairs)-len(errors)
            metrics.append(dict(domain=domain,arm=arm,seed=seed,tn=tn,fp=sum(outcomes[0]),fn=outcomes[1].count(0),tp=tp,ba=(1+recall-fpr)/2,recall=recall,fpr=fpr,both=both))
write(O/'metrics.csv',metrics)
lines=['# SigLIP 2 | Parcel3D transfer study','','Each row averages three runs with seeds 42, 43 and 44. Both correct counts pairs where the original and the edited image were classified correctly. Values are percentages except for pair counts.','','| Evaluation | Training | Balanced accuracy | Recall | False alarms | Both correct / 72 |','|---|---|---:|---:|---:|---:|']
for domain in domains:
    for arm in arms:
        g=[r for r in metrics if r['domain']==domain and r['arm']==arm]
        vals=[mean(r[k] for r in g)*100 for k in ['ba','recall','fpr']]
        both=round(mean(r['both'] for r in g),1) if domain=='parcel' else '-'
        lines.append(f'| {domain} | {arm} | '+ ' | '.join(f'{v:.2f}' for v in vals)+f' | {both} |')
lines+=['','## Matched differences in balanced accuracy','','Percentage points with approximate 95% paired bootstrap intervals. Resample whole Parcel3D base models or original dataset groups 10,000 times, averaging predictions for correctness over the same three seeds. Intervals reflect evaluation sampling only. Shared textures across evaluation models may still correlate errors.','']
rng=np.random.default_rng(42)
for domain in domains:
    for ref in ['baseline','flux']:
        clusters=defaultdict(lambda:np.zeros(4))
        for k,r in pred[domain,'baseline',42].items():
            z=clusters[pairs[r['id']]['base_model'] if domain=='parcel' else groups[k]]
            y=int(r['label'])
            def correct(arm):return mean(int(pred[domain,arm,s][k]['pred'])==y for s in seeds)
            z[y]+=correct('parcel')-correct(ref)
            z[y+2]+=1
        a=np.array(list(clusters.values()))
        b=rng.multinomial(len(a),np.full(len(a),1/len(a)),size=10000)@a
        def delta(t):return 50*(t[...,0]/t[...,2]+t[...,1]/t[...,3])
        lo,hi=np.percentile(delta(b[(b[:,2:]>0).all(1)]),[2.5,97.5])
        lines.append(f'- {domain}, parcel minus {ref} = {delta(a.sum(0)):+.2f} pp [{lo:+.2f}, {hi:+.2f}]')
lines+=['','## Protocol','','The baseline uses 300 real photos and 300 FLUX images. Flux adds 260 more balanced FLUX images. Parcel adds 130 original/tear pairs instead. Both additions use 860 images, five epochs, batch size eight and AdamW. The last vision block uses a learning rate of 0.00001 and the head uses 0.001. The decision threshold stays at 0.5.','','Of 229 AI-screened pairs, 130 trained the model, 72 tested it and 27 were excluded to prevent shared base models or textures across splits. The 72 pairs include 35 intact and 37 deformed originals. The test also includes the previous 184 real photos and 135 FLUX images. No changes were made to the original test split or checkpoints.','','This is exploratory. Prior results were visible before designing this study. Only positive Parcel3D examples underwent editing, so a model might learn editing artifacts. A fresh independent real-photo set is needed to confirm generalization.']
(O/'Transfer.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines[:24]))

lines+=['','## Intact versus deformed originals','','Rates are percentages averaged across three seeds. Recall is measured on edits and false alarms on matching originals.','','| Condition | Pairs | Training | Recall | False alarms |','|---|---:|---|---:|---:|']
for cond in ('intact','deformed'):
    for arm in arms:
        v=[r for seed in seeds for r in pred['parcel',arm,seed].values() if pairs[r['id']]['condition']==cond]
        rec,fp=[mean(int(r['pred']) for r in v if int(r['label'])==y) for y in (1,0)]
        lines.append(f'| {cond} | {len(v)//6} | {arm} | {rec:.2%} | {fp:.2%} |')
lines[1:1]=['','**Adding Parcel3D pairs improved balanced accuracy on held-out renders by 24.31 percentage points compared with adding the same number of ordinary FLUX images.** The model caught more tears but also raised more false alarms. On real photos, it missed one additional puncture in every run. The original mixed model remains the preferred choice for real photos.']
for path in [O/'Transfer.md',Path('../../reports/puncture_v2/ParcelTransfer.md')]:
    path.write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines[-6:]))
