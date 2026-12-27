"""Exploratory matched augmentation study. Run from outputs/puncture_v2."""
import csv,json,random,hashlib
from pathlib import Path
from classify import select
from collect_cohort import write,read
C=Path('cohort_v1')
P=Path('parcel250')
O=P/'transfer'
O.mkdir(exist_ok=True)
rows=read(C/'manifest.csv')
base,_=select(rows,'mixed',300,42)
used={r['sha256'] for r in base}
for seed in (42,43,44):
    assert sorted(used)==json.loads((C/f'siglip_tune_{seed}/results.json').read_text())['training']
for r in rows:r['path']=str(C/r['path'])
ok={r['id'] for r in read(P/'ai_review.csv') if r['decision']=='accept'}
pairs=[r for r in json.loads((P/'plan.json').read_text()) if r['id'] in ok]
assert len(pairs)==229
rng=random.Random(42)
models=sorted({r['base_model'] for r in pairs})
def split():
    chosen=set(rng.sample(models,25))
    test=[r for r in pairs if r['base_model'] in chosen]
    textures={r['texture'] for r in test}
    train=[r for r in pairs if r['base_model'] not in chosen and r['texture'] not in textures]
    def cost(g,n):
        return abs(len(g)-n)*3+sum(abs(sum(r[k]==v for r in g)-len(g)/2) for k,v in [('style','B1'),('condition','intact')])
    return cost(test,72)+cost(train,130),train,test
_,train,test=min((split() for _ in range(12000)),key=lambda z:z[0])
for k in ['id','base_model','texture','pair_id']:
    assert not {r[k] for r in train}&{r[k] for r in test}
print('training pairs',len(train),'evaluation pairs',len(test),'excluded',229-len(train)-len(test))
write(O/'split.csv',[dict(id=r['id'],condition=r['condition'],style=r['style'],base_model=r['base_model'],texture=r['texture'],split='train' if r in train else 'test' if r in test else 'excluded') for r in pairs])
def parcel(g):
    out=[]
    for r in g:
        for y,folder in enumerate(['original','edited']):
            path=P/'sorted/accept'/folder/(r['id']+'.png')
            out.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),domain='parcel',label=str(y),id=r['id']))
    return out
extra=parcel(train)
evaluation=parcel(test)+[r for r in rows if r['split']=='test']
assert len({r['sha256'] for r in rows+extra+evaluation[:2*len(test)]})==len(rows)+len(extra)+2*len(test)
more=[]
for y in '01':
    more+=rng.sample([r for r in rows if r['split']=='train' and r['domain']=='synthetic' and r['label']==y and r['sha256'] not in used],len(train))
arms={'parcel':base+extra,'flux':base+more}
for arm,data in arms.items():
    write(O/(arm+'_train.csv'),[dict(sha256=r['sha256'],label=r['label'],domain=r['domain']) for r in data])
import torch
from PIL import Image
from transformers import AutoImageProcessor,SiglipVisionModel
prep=AutoImageProcessor.from_pretrained('weights/siglip',local_files_only=True)
cache={}
def batch(part):
    missing=[r for r in part if r['sha256'] not in cache]
    if missing:
        images=[]
        for r in missing:
            path=Path(r['path'])
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
            with Image.open(path) as im:images.append(im.convert('RGB'))
        cache.update((r['sha256'],x) for r,x in zip(missing,prep(images=images,return_tensors='pt').pixel_values))
    return torch.stack([cache[r['sha256']] for r in part]).cuda()
def run(arm,seed):
    name=f'{arm}_{seed}'
    dest=O/(name+'.csv')
    if dest.exists() and len(read(dest))==len(evaluation):return
    print('Starting',name)
    torch.manual_seed(seed)
    net=SiglipVisionModel.from_pretrained('weights/siglip',local_files_only=True).cuda().eval().requires_grad_(False)
    block=[m for k,m in net.named_modules() if k.endswith('encoder.layers') or k=='layers'][-1][-1]
    block.requires_grad_(True)
    head=torch.nn.Sequential(torch.nn.LayerNorm(768),torch.nn.Linear(768,2)).cuda()
    opt=torch.optim.AdamW([dict(params=head.parameters(),lr=1e-3),dict(params=block.parameters(),lr=1e-5)])
    data=arms[arm].copy()
    sh=random.Random(seed)
    for epoch in range(5):
        sh.shuffle(data)
        block.train()
        for i in range(0,len(data),8):
            part=data[i:i+8]
            opt.zero_grad()
            z=head(net(pixel_values=batch(part)).pooler_output)
            loss=torch.nn.functional.cross_entropy(z,torch.tensor([int(r['label']) for r in part],device='cuda'))
            loss.backward()
            opt.step()
        print(name,epoch+1,float(loss))
    net.eval()
    head.eval()
    preds=[]
    with torch.no_grad():
        for j in range(0,len(evaluation),8):
            part=evaluation[j:j+8]
            scores=head(net(pixel_values=batch(part)).pooler_output).softmax(1)[:,1].tolist()
            for r,s in zip(part,scores):
                preds.append(dict(domain=r['domain'],id=r.get('id',''),sha256=r['sha256'],label=r['label'],score=s,pred=int(s>=.5)))
    torch.save(dict(block=block.state_dict(),head=head.state_dict()),O/(name+'.pt'))
    write(dest,preds)
    print('Completed',name)
for seed in [42,43,44]:
    for arm in arms:run(arm,seed)
