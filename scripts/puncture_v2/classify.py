"""Compare image encoders on an approved CSV. Validation only. Never load test pixels."""
import argparse,csv,random,json,hashlib
from pathlib import Path
from collections import Counter
MODELS={'dino':'facebook/dinov2-base','convnext':'facebook/convnextv2-tiny-1k-224','siglip':'google/siglip2-base-patch16-224'}
def select(rows,arm,n,seed):
    seen={};by={}
    for r in rows:
        if r['label'] not in ('0','1') or r['domain'] not in ('real','synthetic') or r['split'] not in ('train','validation','test') or not r['group'] or not r['sha256'] or r['review']!='approved':raise ValueError('Check manifest fields and review status')
        if r['sha256'] in seen:raise ValueError('duplicate file')
        seen[r['sha256']]=True
        if by.setdefault(r['group'],r['split'])!=r['split']:raise ValueError('group crosses splits')
    if n<2 or n%2:raise ValueError('Use an even positive count per class')
    train=[];rng=random.Random(seed)
    for dom in (['real','synthetic'] if arm=='mixed' else [arm]):
        for label in ['0','1']:
            pool=[r for r in rows if r['split']=='train' and r['domain']==dom and r['label']==label]
            train+=rng.sample(pool,n//2 if arm=='mixed' else n)
    val=[r for r in rows if r['split']=='validation']
    if len({(r['label'],r['domain']) for r in val})!=4:raise ValueError('Need both labels in real and synthetic validation')
    return train,val

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--model',choices=MODELS,required=True)
    ap.add_argument('--arm',choices=['real','synthetic','mixed'],required=True)
    ap.add_argument('--per-class',type=int,required=True)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--epochs',type=int,default=5)
    ap.add_argument('--tune',action='store_true')
    ap.add_argument('--local-model',type=Path,help='Local copy of the chosen pretrained checkpoint')
    ap.add_argument('--dry-run',action='store_true')
    a=ap.parse_args()
    rows=list(csv.DictReader(a.manifest.open(encoding='utf-8-sig')))
    train,val=select(rows,a.arm,a.per_class,42)
    print('Train',len(train),'validation',len(val))
    if a.dry_run:return
    import torch
    from PIL import Image
    from transformers import AutoModel,AutoImageProcessor,SiglipVisionModel
    if a.epochs<1:raise ValueError('epochs must be positive')
    torch.manual_seed(a.seed);rng=random.Random(a.seed)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    name=MODELS[a.model]
    checkpoint=a.local_model or name
    prep=AutoImageProcessor.from_pretrained(checkpoint)
    net=(SiglipVisionModel if a.model=='siglip' else AutoModel).from_pretrained(checkpoint).to(dev)
    net.requires_grad_(False);net.eval()
    blocks={'convnext':'encoder.stages','dino':'encoder.layer','siglip':'encoder.layers'}
    layers=[m for k,m in net.named_modules() if k.endswith(blocks[a.model]) or k=='layers']
    block=None
    if a.tune:
        if not layers:raise RuntimeError('Check encoder block names before fine-tuning')
        block=layers[-1][-1]
        if a.model=='convnext':block=block.layers[-1]
        block.requires_grad_(True)
    cache={}
    def inputs(part):
        if a.tune and all(r['sha256'] in cache for r in part):
            return torch.stack([cache[r['sha256']] for r in part]).to(dev)
        imgs=[]
        for r in part:
            path=a.manifest.parent/r['path']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('File hash mismatch')
            with Image.open(path) as im:imgs.append(im.convert('RGB'))
        x=prep(images=imgs,return_tensors='pt')['pixel_values']
        if a.tune:
            cache.update((r['sha256'],v) for r,v in zip(part,x))
        return x.to(dev)
    def batch(part):
        y=torch.tensor([int(r['label']) for r in part],device=dev)
        if not a.tune and all(r['sha256'] in cache for r in part):
            return torch.stack([cache[r['sha256']] for r in part]),y
        f=net(pixel_values=inputs(part)).pooler_output
        if not a.tune:
            cache.update((r['sha256'],v.detach()) for r,v in zip(part,f.flatten(1)))
        return f.flatten(1),y
    with torch.no_grad():dim=batch(train[:1])[0].shape[1]
    head=torch.nn.Sequential(torch.nn.LayerNorm(dim),torch.nn.Linear(dim,2)).to(dev)
    groups=[dict(params=head.parameters(),lr=1e-3)]
    if block is not None:groups.append(dict(params=block.parameters(),lr=1e-5))
    optimizer=torch.optim.AdamW(groups)
    a.out.mkdir(parents=True,exist_ok=False)
    for epoch in range(a.epochs):
        rng.shuffle(train)
        if block is not None:block.train()
        for j in range(0,len(train),8):
            optimizer.zero_grad();f,y=batch(train[j:j+8]);loss=torch.nn.functional.cross_entropy(head(f),y)
            loss.backward();optimizer.step()
    head.eval();net.eval();results=[]
    with torch.no_grad():
        for j in range(0,len(val),8):
            part=val[j:j+8];f,y=batch(part)
            for r,score in zip(part,head(f).softmax(1)[:,1].tolist()):
                results.append(dict(sha256=r['sha256'],domain=r['domain'],label=int(r['label']),score=score,pred=int(score>=.5)))
    stats={}
    for dom in ['real','synthetic']:
        c=Counter((r['label'],r['pred']) for r in results if r['domain']==dom)
        tn,fp,fn,tp=(c[k] for k in ((0,0),(0,1),(1,0),(1,1)))
        stats[dom]=dict(tn=tn,fp=fp,fn=fn,tp=tp,recall=tp/(tp+fn),fpr=fp/(fp+tn),balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,f1=2*tp/(2*tp+fn+fp))
    torch.save(dict(head=head.state_dict(),block=block.state_dict() if block is not None else None),a.out/'weights.pt')
    (a.out/'results.json').write_text(json.dumps(dict(args=vars(a),model=name,stats=stats,predictions=results,training=sorted(r['sha256'] for r in train)),default=str,indent=2))
    print(stats)
if __name__=='__main__':main()
