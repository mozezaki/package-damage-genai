"""Create once with --create, otherwise verify. No image content is read."""
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from classify import MODELS, select

ROOT = Path('cohort_v1')
LOW = ROOT / 'low_shot'
LOCK = ROOT / 'evaluation_lock.json'
DOC = Path('../../docs/FinalEvaluation.md')
ANCHOR = Path('../../reports/puncture_v2/EvaluationLock.sha256')
SCRIPTS = Path('../../scripts/puncture_v2')

def check(condition, message):
    if not condition:
        raise ValueError(message)

def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def main(create):
    if create:
        check(not LOCK.exists() and not ANCHOR.exists(), 'Existing lock cannot be replaced')
    else:
        check(digest(LOCK) == ANCHOR.read_text().strip(), 'Lock fingerprint mismatch')
    manifest = ROOT/'manifest.csv'
    rows = read(manifest)
    data = {r['sha256']:r for r in rows}
    check(len(data)==len(rows)==2130, 'Cohort size')
    files = [DOC, manifest, LOW/'protocol.json', LOW/'supports.csv', LOW/'predictions.csv',
             SCRIPTS/'classify.py', SCRIPTS/'low_shot.py', SCRIPTS/'lock_evaluation.py']
    for key in MODELS:
        base = Path('weights')/key
        files += [base/f for f in ('config.json','preprocessor_config.json','revision.txt','model.safetensors')]
    files += [Path('weights/siglip')/f for f in ('tokenizer_config.json','tokenizer.json','special_tokens_map.json')]
    proto = json.loads((LOW/'protocol.json').read_text())
    check(proto['manifest']==digest(manifest) and proto['revision']==Path('weights/siglip/revision.txt').read_text().strip(), 'Wrong low-shot inputs')
    test = [{k:r[k] for k in ('sha256','domain','label','group','crushed')} for r in rows if r['split']=='test']
    check(Counter((r['domain'],r['label']) for r in test)=={('real','0'):90,('real','1'):94,('synthetic','0'):70,('synthetic','1'):65},'Test roster')
    check(all((ROOT/data[r['sha256']]['path']).is_file() for r in test),'Missing test file')
    val = {r['sha256'] for r in rows if r['split']=='validation'}
    def audit(preds, cosine):
        check(len(preds)==len(val)==323 and {p['sha256'] for p in preds}==val,'Validation IDs')
        for p in preds:
            r=data[p['sha256']]
            s=float(p['cosine_margin' if cosine else 'score'])
            check(math.isfinite(s) and int(p['pred'])==int(s>0 if cosine else s>=.5),'Decision mismatch')
            check(r['domain']==p['domain'] and r['label']==str(p['label']),'Target mismatch')
    methods=[]
    arms={}
    for model in MODELS:
        runs=['control','real','mixed','synthetic']
        if model=='siglip':
            runs+=['tune_42','tune_43','tune_44']
        for run in runs:
            name=model+'_'+run
            folder=ROOT/name
            files += [folder/'results.json',folder/'weights.pt']
            obj=json.loads((folder/'results.json').read_text())
            a=obj['args']
            tune=run.startswith('tune_')
            arm='mixed' if tune else ('real' if run=='control' else run)
            n=150 if run=='control' else 300
            seed=int(run[-2:]) if tune else 42
            check(obj['model']==MODELS[model] and (a['arm'],a['per_class'],a['seed'],a['epochs'],a['tune'])==(arm,n,seed,5,tune),name)
            selected,_=select(rows,arm,n,42)
            ids={r['sha256'] for r in selected}
            check(sorted(ids)==obj['training'] and ids==arms.setdefault('mixed' if tune else run,ids),'Training mismatch')
            audit(obj['predictions'],False)
            methods.append(name)
    check(arms['control']=={i for i in arms['mixed'] if data[i]['domain']=='real'},'Control mismatch')
    check([len(arms['mixed'] & arms[k]) for k in ('real','synthetic')]==[250,287],'Overlap')
    support=defaultdict(list)
    for r in read(LOW/'supports.csv'):
        i=r['sha256']
        check(data[i]['split']=='train' and data[i]['label']==r['label'],'Support leakage')
        support[r['arm'],r['seed']].append(i)
    preds=defaultdict(list)
    for r in read(LOW/'predictions.csv'):
        preds[r['arm'],r['seed']].append(r)
    expected={(arm,str(s)) for arm in proto['arms'] for s in range(42,52)}
    check(set(support)==expected and set(preds)==expected|{('zero','')},'Draw mismatch')
    for (arm,seed),ids in support.items():
        check(len({data[i]['group'] for i in ids})==len(ids),'Support group repeated')
        counts=Counter((data[i]['domain'],data[i]['label']) for i in ids)
        for y in '01':
            check([counts[d,y] for d in ('real','synthetic')]==proto['arms'][arm],'Support balance')
        check(set(support['real5',seed])==set(support['mixed10',seed]) & set(support['real10',seed]),'Nested support')
    for (arm,seed),ps in sorted(preds.items()):
        audit(ps,True)
        methods.append('siglip_'+arm+'_'+seed if seed else 'siglip_zero')
    check(len(set(methods))==len(methods)==56,'Method count')
    record=dict(methods=methods,roster=test,expected_predictions=len(test)*len(methods),
                hashes={p.as_posix():digest(p) for p in files})
    if create:
        with LOCK.open('x',encoding='utf8') as f:
            json.dump(record,f,sort_keys=True,indent=2)
        with ANCHOR.open('x',encoding='ascii') as f:
            f.write(digest(LOCK)+'\n')
    check(json.loads(LOCK.read_text())==record,'Locked artifacts changed')
    print('Verified',len(methods),'configurations,',len(test),'test IDs,',len(files),'artifacts')
    print(digest(LOCK))

if __name__=='__main__':
    check(sys.argv[1:] in ([],['--create']),'Expected no arguments or --create')
    main(bool(sys.argv[1:]))
