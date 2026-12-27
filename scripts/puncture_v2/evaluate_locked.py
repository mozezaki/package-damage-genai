"""Replay validation before a single locked test evaluation. Run from outputs/puncture_v2."""
from collections import defaultdict
import json
from pathlib import Path
import torch
from torch.nn.functional import normalize
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, SiglipModel, SiglipVisionModel
import lock_evaluation as audit
from lock_evaluation import ROOT, LOW, LOCK, read, digest, check
from collect_cohort import write

OUT=ROOT/'final_test'
device='cuda' if torch.cuda.is_available() else 'cpu'

def batches(items, processor, size):
    for i in range(0,len(items),size):
        images=[]
        for r in items[i:i+size]:
            path=ROOT/r['path']
            check(digest(path)==r['sha256'],'Image hash mismatch')
            with Image.open(path) as im:
                images.append(im.convert('RGB'))
        yield processor(images=images,return_tensors='pt').pixel_values.to(device)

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
            check(name.startswith('siglip_tune_'),'Unexpected tuned model')
            [m for k,m in model.named_modules() if k.endswith('encoder.layers') or k=='layers'][-1][-1].load_state_dict(state['block'])
            vectors=features()
        yield name,torch.cat([head(v).softmax(1)[:,1] for v in vectors]).tolist()

def low(items,rows,names):
    path=Path('weights/siglip')
    model=SiglipModel.from_pretrained(path,local_files_only=True).eval().to(device)
    proc=AutoImageProcessor.from_pretrained(path,local_files_only=True)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    proto=json.loads((LOW/'protocol.json').read_text())
    tokens=tok(proto['prompts'],padding='max_length',max_length=64,truncation=True,return_tensors='pt').to(device)
    text=normalize(model.get_text_features(input_ids=tokens.input_ids,attention_mask=tokens.get('attention_mask')).pooler_output)
    support=defaultdict(lambda:[[],[]])
    ids=set()
    for r in read(LOW/'supports.csv'):
        support['siglip_'+r['arm']+'_'+r['seed']][int(r['label'])].append(r['sha256'])
        ids.add(r['sha256'])
    chosen=items+[r for r in rows if r['sha256'] in ids]
    vec=torch.cat([normalize(model.get_image_features(pixel_values=x).pooler_output) for x in batches(chosen,proc,16)])
    lookup={r['sha256']:v for r,v in zip(chosen,vec,strict=True)}
    for name in names:
        centers=text if name=='siglip_zero' else normalize(torch.stack([
            torch.stack([lookup[i] for i in group]).mean(0) for group in support[name]]))
        scores=vec[:len(items)]@centers.T
        yield name,(scores[:,1]-scores[:,0]).tolist()

@torch.inference_mode()
def run():
    audit.main(False)
    lock=json.loads(LOCK.read_text())
    rows=read(ROOT/'manifest.csv')
    OUT.mkdir(exist_ok=True)
    low_refs=defaultdict(dict)
    for r in read(LOW/'predictions.csv'):
        name='siglip_zero' if not r['seed'] else 'siglip_'+r['arm']+'_'+r['seed']
        low_refs[name][r['sha256']]=(int(r['pred']),float(r['cosine_margin']))
    replay=[]
    for split in ['validation','test']:
        items=[r for r in rows if r['split']==split]
        if split=='test':
            check([r['sha256'] for r in items]==[r['sha256'] for r in lock['roster']],'Roster order')
        for key in ['convnext','dino','siglip','low']:
            names=[n for n in lock['methods'] if ('low' if n in low_refs else n.split('_')[0])==key]
            if split=='test':
                names=[n for n in names if not (OUT/(n+'.csv')).exists()]
            if not names:
                continue
            print(split,key,len(names),flush=True)
            stream=low(items,rows,names) if key=='low' else heads(key,items,names)
            for name,scores in stream:
                preds=[int(s>0 if key=='low' else s>=.5) for s in scores]
                if split=='validation':
                    ref=low_refs[name] if key=='low' else {p['sha256']:(p['pred'],p['score']) for p in json.loads((ROOT/name/'results.json').read_text())['predictions']}
                    truth=[ref[r['sha256']] for r in items]
                    diff=max(abs(s-t[1]) for s,t in zip(scores,truth,strict=True))
                    check([p[0] for p in truth]==preds and diff<1e-4,f'Replay mismatch {name} {diff}')
                    replay.append(dict(method=name,verified=len(preds),max_delta=diff))
                else:
                    seed='' if name=='siglip_zero' else name.split('_')[-1] if key=='low' or 'tune' in name else '42'
                    records=[dict(method=name,seed=seed,sha256=r['sha256'],domain=r['domain'],label=r['label'],
                                  score_type='cosine_margin' if key=='low' else 'softmax',score=s,pred=p)
                             for r,s,p in zip(items,scores,preds,strict=True)]
                    tmp=OUT/(name+'.tmp')
                    write(tmp,records)
                    tmp.rename(OUT/(name+'.csv'))
        if split=='validation':
            check(len(replay)==56,'Incomplete validation')
            write(OUT/'replay.csv',replay)
            print('All replay checks passed',flush=True)
    print('Scoring complete',flush=True)

if __name__=='__main__':
    run()

