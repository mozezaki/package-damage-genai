"""Check expansion training rosters, replay validation, then score the same test photos."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
import evaluate_locked as ev
from evaluate_locked import torch,Path,read,write,digest,json,device,AutoImageProcessor,SiglipVisionModel,AutoModel
from collections import Counter
from classify import select
ROOT=ev.ROOT=Path('cohort_v2')
batches=ev.batches
OUT=ROOT/'evaluation'
def check(condition,message):
    if not condition:raise ValueError(message)
def heads(key, items, names):
    path=Path('weights')/key
    encoder=SiglipVisionModel if key=='siglip' else AutoModel
    model=encoder.from_pretrained(path,local_files_only=True).eval().to(device)
    processor=AutoImageProcessor.from_pretrained(path,local_files_only=True)
    inputs=list(batches(items,processor,8))
    def features():
        return [model(pixel_values=x).pooler_output.flatten(1) for x in inputs]
    base=features()
    for name in names:
        state=torch.load(ROOT/name/'weights.pt',map_location=device,weights_only=True)
        dim=base[0].shape[1]
        head=torch.nn.Sequential(torch.nn.LayerNorm(dim),torch.nn.Linear(dim,2)).to(device).eval()
        head.load_state_dict(state['head'])
        vectors=base
        if state['block'] is not None:
            check(name.startswith(('siglip_allreal_', 'siglip_full_')),'Unexpected tuned model')
            [m for k,m in model.named_modules() if k.endswith('encoder.layers') or k=='layers'][-1][-1].load_state_dict(state['block'])
            vectors=features()
        yield name,torch.cat([head(v).softmax(1)[:,1] for v in vectors]).tolist()


@torch.inference_mode()
def score():
    proto=json.loads((ROOT/'protocol.json').read_text())
    assert digest(ROOT/'manifest.csv')==proto['manifest']
    rows=read(ROOT/'manifest.csv')
    old=read(Path('cohort_v1/manifest.csv'))
    configs={}
    for model,arm,seed,tune in proto['runs']:
        name=f'{model}_{arm}_{seed}' + ('_tuned' if tune and arm=='full' and seed==42 else '')
        data=json.loads((ROOT/name/'results.json').read_text())
        args=data['args']
        assert args['tune']==tune and args['seed']==seed and args['epochs']==5 and args['model']==model
        train,val=select(rows,args['arm'],args['per_class'],42)
        if arm in ('full','allreal'):
            train=[r for r in rows if r['split']=='train' and (arm=='full' or r['domain']=='real')]
        assert sorted(r['sha256'] for r in train)==data['training']
        configs[name]=data
    OUT.mkdir(exist_ok=True)
    for split in ['validation','test']:
        items=[r for r in rows if r['split']==split]
        assert [(r['sha256'],r['domain'],r['label']) for r in items]==[(r['sha256'],r['domain'],r['label']) for r in old if r['split']==split]
        scoresheet=[];metrics=[]
        for key in ['convnext','dino','siglip']:
            names=[n for n in configs if n.startswith(key+'_')]
            for name,scores in heads(key,items,names):
                preds=[int(s>=.5) for s in scores]
                if split=='validation':
                    ref=configs[name]['predictions']
                    assert [p['sha256'] for p in ref]==[r['sha256'] for r in items]
                    assert [p['pred'] for p in ref]==preds and max(abs(p['score']-s) for p,s in zip(ref,scores,strict=True))<1e-4
                for r,s,p in zip(items,scores,preds,strict=True):
                    scoresheet.append(dict(method=name,sha256=r['sha256'],domain=r['domain'],label=r['label'],score=s,pred=p))
                for dom in ('real','synthetic'):
                    c=Counter((int(r['label']),p) for r,p in zip(items,preds) if r['domain']==dom)
                    tn,fp,fn,tp=[c[k] for k in [(0,0),(0,1),(1,0),(1,1)]]
                    metrics.append(dict(method=name,domain=dom,n_train=len(configs[name]['training']),tn=tn,fp=fp,fn=fn,tp=tp,ba=(tn/(tn+fp)+tp/(tp+fn))/2,recall=tp/(tp+fn),fpr=fp/(fp+tn),f1=2*tp/(2*tp+fp+fn)))
        assert len(metrics)==42
        write(OUT/(split+'_metrics.csv'),metrics)
        write(OUT/(split+'_scores.csv'),scoresheet)
        print(split,'verified',len(scoresheet))
if __name__=='__main__':score()

