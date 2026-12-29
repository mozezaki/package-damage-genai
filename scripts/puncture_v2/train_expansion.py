"""Fixed follow-up. Use the archived trainer, with separate outputs."""
from pathlib import Path
import sys,json,hashlib,ctypes,gc,os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
import classify as cl
import torch
assert torch.cuda.is_available()
root=Path('cohort_v2')
manifest=root/'manifest.csv'
orig=cl.select
spec=[]
for model in ['siglip','convnext','dino']:
    for arm in ['real','mixed','synthetic','control','full']:
        spec.append((model,arm,42,False))
for seed in [42,43,44]:
    for arm in ['allreal','full']:spec.append(('siglip',arm,seed,True))
protocol=dict(manifest=hashlib.sha256(manifest.read_bytes()).hexdigest(),runs=spec,epochs=5,threshold=.5)
lock=root/'protocol.json'
if not lock.exists():lock.write_text(json.dumps(protocol,indent=2))
assert json.loads(lock.read_text())==json.loads(json.dumps(protocol))
power=ctypes.windll.kernel32.SetThreadExecutionState
power(0x80000001)
try:
 for model,arm,seed,tune in spec:
    tag=f'{model}_{arm}_{seed}' + ('_tuned' if tune and arm=='full' and seed==42 else '')
    out=root/tag
    if (out/'results.json').exists():continue
    print('Starting',tag,flush=True)
    def select(rows,kind,n,s):
        train,val=orig(rows,kind,n,s)
        if arm in ('full','allreal'):
            train=[r for r in rows if r['split']=='train' and (arm=='full' or r['domain']=='real')]
            assert len(train)==(2000 if arm=='full' else 1167)
        return train,val
    cl.select=select
    sys.argv=['classify',str(manifest),str(out),'--model',model,'--local-model','weights/'+model,'--seed',str(seed),'--arm',dict(control='real',allreal='real',full='mixed').get(arm,arm),'--per-class','150' if arm=='control' else '300']+(['--tune'] if tune else [])
    cl.main()
    gc.collect()
    torch.cuda.empty_cache()
finally:power(0x80000000)


