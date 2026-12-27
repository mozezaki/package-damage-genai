"""Train frozen ResNet18 + logistic regression on main_v1; validation only.

Reserved test images are filtered before image loading or feature extraction.
"""
import argparse,csv,hashlib,json,os,importlib.metadata
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageOps
from torchvision.models import resnet18,ResNet18_Weights
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
import joblib
from run_pilot_baseline import metrics
from prepare_main_dataset import write_csv


def extract(rows,dataset):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=resnet18(weights=ResNet18_Weights.DEFAULT);model.fc=torch.nn.Identity();model.eval().to(device)
    mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
    features=[]
    with torch.inference_mode():
        for start in range(0,len(rows),16):
            batch=[]
            for r in rows[start:start+16]:
                p=dataset/r['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
                with Image.open(p) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB');side=max(im.size)
                    im=ImageOps.pad(im,(side,side),color=(127,127,127)).resize((224,224),Image.Resampling.BILINEAR)
                    x=torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/255
                    batch.append((x-mean)/std)
            features.append(model(torch.stack(batch).to(device)).cpu().numpy())
    return np.concatenate(features),device


def fit_classifier(x,y):
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=42))
    return clf.fit(x,y)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--dataset',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():raise FileExistsError('Preserve earlier runs; use a new folder.')
    os.environ['TORCH_HOME']=str(Path('outputs/torch_cache').resolve())
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    with args.manifest.open(encoding='utf-8-sig') as f:all_rows=list(csv.DictReader(f))
    assert set(r['split'] for r in all_rows)=={'train','validation','test'}
    rows=[r for r in all_rows if r['split'] in {'train','validation'}]
    assert all(r['decision']=='keep' for r in rows)
    group_sets={s:{r['physical_group'] for r in all_rows if r['split']==s} for s in ['train','validation','test']}
    assert not group_sets['train']&group_sets['validation'] and not group_sets['train']&group_sets['test'] and not group_sets['validation']&group_sets['test']
    x,device=extract(rows,args.dataset)
    y=np.array([int(r['label']) for r in rows])
    train=np.array([r['split']=='train' for r in rows]);val=~train
    clf=fit_classifier(x[train],y[train])
    scores=clf.predict_proba(x[val])[:,1];prediction=(scores>=.5).astype(int)
    vr=[r for r in rows if r['split']=='validation']
    records=[dict(id=r['id'],sha256=r['sha256'],physical_group=r['physical_group'],label=r['label'],
        prediction=int(prediction[i]),probability_punctured=float(scores[i]),graphics=r['graphics'],tape=r['tape'],marks=r['marks']) for i,r in enumerate(vr)]
    majority=np.full(sum(val),int(y[train].mean()>=.5))
    summary=dict(model='Frozen ImageNet ResNet18 + training-only StandardScaler + balanced logistic regression',
        protocol='One frozen train/validation split; reserved test not loaded or evaluated.',
        train_images=int(sum(train)),validation_images=int(sum(val)),test_images_reserved=sum(r['split']=='test' for r in all_rows),
        threshold=.5,seed=42,device=device,validation=metrics(y[val],prediction),
        average_precision=average_precision_score(y[val],scores),majority_reference=metrics(y[val],majority),
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        packages={k:importlib.metadata.version(k) for k in ['torch','torchvision','numpy','scikit-learn','Pillow']},
        subgroups={})
    for tag in ['graphics','tape','marks']:
        for value in ['0','1']:
            ids=[i for i,r in enumerate(vr) if r[tag]==value]
            if not ids:continue
            truth=y[val][ids];pred=prediction[ids]
            summary['subgroups'][tag+'='+value]=dict(images=len(ids),negative=int(sum(truth==0)),positive=int(sum(truth==1)),
                false_positives=int(sum((truth==0)&(pred==1))),false_negatives=int(sum((truth==1)&(pred==0))))
    args.output.mkdir(parents=True)
    joblib.dump(clf,args.output/'classifier.joblib')
    write_csv(args.output/'validation_predictions.csv',records)
    (args.output/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
