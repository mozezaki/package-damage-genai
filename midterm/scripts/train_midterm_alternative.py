"""Fixed-protocol last-block ResNet18 fine-tuning on the original development folds."""
import argparse,csv,json,os,hashlib,random,importlib.metadata
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageOps
from torchvision.models import resnet18,ResNet18_Weights
from run_pilot_baseline import metrics
from sklearn.metrics import average_precision_score

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',type=Path,default=Path('outputs/pilot_baseline/run_01/predictions.csv'))
    args=parser.parse_args()
    os.environ['TORCH_HOME']=str(Path('outputs/torch_cache').resolve())
    torch.set_num_threads(4)
    rows=list(csv.DictReader(args.predictions.open(encoding='utf-8-sig')))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    x=[]
    for r in rows:
        assert hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['sha256']
        with Image.open(r['path']) as im:
            im=ImageOps.exif_transpose(im).convert('RGB');s=max(im.size)
            im=ImageOps.pad(im,(s,s),color=(127,127,127)).resize((224,224),Image.Resampling.BILINEAR)
            x.append(torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/255)
    x=torch.stack(x).to(device);y=torch.tensor([int(r['label']) for r in rows],device=device)
    mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    probabilities=np.zeros(len(rows));results=[];history=[]
    out=Path('outputs/midterm/finetuned');out.mkdir(parents=True,exist_ok=True)
    for fold in range(3):
        torch.manual_seed(42+fold);random.seed(42+fold);np.random.seed(42+fold)
        train=[i for i,r in enumerate(rows) if int(r['fold'])!=fold]
        val=[i for i,r in enumerate(rows) if int(r['fold'])==fold]
        assert not {rows[i]['physical_group'] for i in train}&{rows[i]['physical_group'] for i in val}
        model=resnet18(weights=ResNet18_Weights.DEFAULT);model.fc=torch.nn.Linear(512,2)
        for name,param in model.named_parameters():param.requires_grad=name.startswith(('layer4.','fc.'))
        model.to(device)
        counts=torch.bincount(y[train],minlength=2).float();weight=len(train)/(2*counts)
        criterion=torch.nn.CrossEntropyLoss(weight=weight)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4)
        for epoch in range(8):
            model.train()
            # Freeze batch-normalization statistics for tiny batches.
            for module in model.modules():
                if isinstance(module,torch.nn.BatchNorm2d):module.eval()
            order=torch.tensor(train,device=device)[torch.randperm(len(train),device=device)]
            losses=[]
            for ids in order.split(16):
                batch=x[ids].clone();flip=torch.rand(len(ids),device=device)<.5
                batch[flip]=torch.flip(batch[flip],dims=[3])
                batch=(batch*(.9+.2*torch.rand(len(ids),1,1,1,device=device))).clamp(0,1)
                opt.zero_grad();logits=model((batch-mean)/std);loss=criterion(logits,y[ids]);loss.backward();opt.step();losses.append(loss.item())
            history.append(dict(fold=fold,epoch=epoch+1,training_loss=float(np.mean(losses))))
        model.eval()
        with torch.inference_mode():
            for start in range(0,len(val),16):
                ids=val[start:start+16];probabilities[ids]=model((x[ids]-mean)/std).softmax(1)[:,1].cpu().numpy()
        torch.save(model.state_dict(),out/f'fold_{fold}.pt')
        result=dict(fold=fold,**metrics(y[val].cpu().numpy(),(probabilities[val]>=.5).astype(int)))
        results.append(result);print(json.dumps(result),flush=True)
        del model,opt
        if device=='cuda':torch.cuda.empty_cache()
    labels=y.cpu().numpy();summary=dict(model='ResNet18: last block and head fine-tuned',epochs=8,
        optimizer='AdamW',learning_rate=.0001,weight_decay=.0001,batch_size=16,seed_base=42,
        train_augmentation='horizontal flip p=.5 and brightness multiplier [0.9,1.1]',batchnorm='frozen running statistics',
        checkpoint='final epoch fixed before evaluation; no validation selection',device=device,
        protocol='Same 82 images and original 3 group folds; exploratory development comparison, not final test',
        pooled=metrics(labels,(probabilities>=.5).astype(int)),average_precision=average_precision_score(labels,probabilities),folds=results,
        packages={p:importlib.metadata.version(p) for p in ['torch','torchvision','numpy','scikit-learn','Pillow']})
    Path('reports/midterm/finetuned_metrics.json').write_text(json.dumps(summary,indent=2))
    records=[dict(id=r['id'],sha256=r['sha256'],label=r['label'],physical_group=r['physical_group'],fold=r['fold'],probability_punctured=float(probabilities[i]),prediction=int(probabilities[i]>=.5)) for i,r in enumerate(rows)]
    with Path('reports/midterm/finetuned_predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    (out/'training_history.json').write_text(json.dumps(history,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
