"""CPU-only inference for a known pilot image using its held-out fold checkpoint."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageOps
from torchvision.models import resnet18

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--id',type=int,default=79);args=ap.parse_args()
    root=Path(__file__).resolve().parents[1]
    rows=list(csv.DictReader((root/'reports/midterm/reviewed_manifest.csv').open()))
    row=next(r for r in rows if int(r['id'])==args.id and r['decision']=='keep')
    path=root/row['path']
    if not path.exists():
        local=root/'outputs/pilot_baseline/reviewed_manifest.csv'
        if local.exists():path=Path(next(r for r in csv.DictReader(local.open()) if int(r['id'])==args.id)['path'])
    if not path.exists():raise FileNotFoundError('Obtain source data and place it at the path in the portable manifest.')
    checkpoint=root/f"outputs/midterm/finetuned/fold_{row['fold']}.pt"
    torch.set_num_threads(4)
    model=resnet18(weights=None);model.fc=torch.nn.Linear(512,2)
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True));model.eval()
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGB');s=max(im.size)
        im=ImageOps.pad(im,(s,s),color=(127,127,127)).resize((224,224),Image.Resampling.BILINEAR)
        x=torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/255
    x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
    with torch.inference_mode():score=float(model(x[None]).softmax(1)[0,1])
    print(json.dumps(dict(id=args.id,device='cpu',held_out_fold=int(row['fold']),true_label=int(row['label']),prediction=int(score>=.5),puncture_score=score,warning='Uncalibrated score; development example, not deployment evidence.'),indent=2))

if __name__=='__main__':main()
