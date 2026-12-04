"""Read-only source audit, portable manifests, interpreted EDA inputs and charts."""
import argparse,csv,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import imagehash
from PIL import Image,ImageOps,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',type=Path,required=True)
    ap.add_argument('--manifest',type=Path,default=Path('reports/midterm/reviewed_manifest.csv'))
    ap.add_argument('--predictions',type=Path,default=Path('outputs/pilot_baseline/run_01/predictions.csv'))
    args=ap.parse_args()
    out=Path('reports/midterm');out.mkdir(parents=True,exist_ok=True)
    rows=list(csv.DictReader(args.manifest.open(encoding='utf-8-sig')))
    pred=list(csv.DictReader(args.predictions.open(encoding='utf-8-sig')))
    folds={r['sha256']:r['fold'] for r in pred}
    source=defaultdict(list);raw_counts=Counter()
    for p in sorted(args.dataset.rglob('*')):
        if p.suffix.lower() in {'.png','.jpg','.jpeg','.webp'}:
            relative=p.relative_to(args.dataset).as_posix()
            source[hashlib.sha256(p.read_bytes()).hexdigest()].append(relative)
            raw_counts['/'.join(p.relative_to(args.dataset).parts[:2])]+=1
    records=[];hashes=[];sizes=[];errors=[]
    for r in rows:
        p=Path(r['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
        try:
            with Image.open(p) as im:
                im=ImageOps.exif_transpose(im).convert('RGB');sizes.append(im.size)
                variants=[im.rotate(a,expand=True) for a in [0,90,180,270]]
                variants += [ImageOps.mirror(v) for v in variants[:]]
                hashes.append([int(str(imagehash.phash(v)),16) for v in variants])
        except Exception as exc: errors.append(dict(id=r['id'],error=str(exc)));raise
        matches=source.get(r['sha256'],[])
        records.append(dict(id=r['id'],path='data/raw/boxcondition_v1/'+matches[0] if matches else 'MISSING_SOURCE',
                            sha256=r['sha256'],label=r['label'],decision=r['decision'],physical_group=r['physical_group'],
                            fold=folds.get(r['sha256'],''),width=sizes[-1][0],height=sizes[-1][1],
                            original_matches=' | '.join(matches),review_note=r['review_note']))
    pairs=[]
    for i,a in enumerate(rows):
        for j in range(i):
            distance=min((ha^hb).bit_count() for ha in hashes[i] for hb in hashes[j])
            if distance<=8:
                b=rows[j];fa=folds.get(a['sha256']);fb=folds.get(b['sha256'])
                pairs.append(dict(a=a['id'],b=b['id'],phash_distance=distance,
                                  cross_fold=fa is not None and fb is not None and fa!=fb,
                                  same_group=a['physical_group']==b['physical_group']))
    assert not any(p['cross_fold'] for p in pairs), 'Review new potential cross-fold pairs before reporting!'
    write_csv(out/'reviewed_manifest.csv',records)
    write_csv(out/'similarity_pairs.csv',pairs)
    portable=[]
    for r in pred:
        portable.append({k:v for k,v in r.items() if k not in {'path','review_method'}})
    write_csv(out/'baseline_predictions.csv',portable)
    keep=[r for r in records if r['decision']=='keep']
    summary=dict(total_images=len(rows),raw_dataset_images=sum(raw_counts.values()),raw_counts=dict(raw_counts),
                 exact_unique=len({r['sha256'] for r in rows}),read_errors=errors,
                 missing_required_fields=sum(not r['sha256'] or not r['physical_group'] for r in rows),
                 missing_label_count=sum(r['label']=='' for r in rows),
                 matched_to_original=sum(r['path']!='MISSING_SOURCE' for r in records),
                 retained_source_matches=sum(r['path']!='MISSING_SOURCE' for r in keep),
                 raw_unique_hashes=len(source),dimensions=dict(Counter(f'{w}x{h}' for w,h in sizes)),
                 included=len(keep),held=len(rows)-len(keep),included_classes=dict(Counter(r['label'] for r in keep)),
                 included_groups=len({r['physical_group'] for r in keep}),
                 folds={f:dict(images=sum(r['fold']==f for r in keep),negative=sum(r['fold']==f and r['label']=='0' for r in keep),positive=sum(r['fold']==f and r['label']=='1' for r in keep)) for f in ['0','1','2']},
                 perceptual_candidates=len(pairs),cross_fold_perceptual_candidates=sum(p['cross_fold'] for p in pairs),
                 limitation='SHA and rotation/mirror pHash plus earlier manual grouping are not proof of all physical identities. No final untouched test set.')
    (out/'data_audit.json').write_text(json.dumps(summary,indent=2))
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,3,figsize=(13,3.6))
    axs[0].bar(['No puncture','Puncture/tear','User uncertain'],[40,66,33],color=['#248f91','#ee874d','#9aa6b2']);axs[0].set_title('139 collected images');axs[0].set_ylabel('Images')
    axs[1].bar(['No puncture','Puncture/tear','Held aside'],[29,53,57],color=['#248f91','#ee874d','#9aa6b2']);axs[1].set_title('82 retained; 57 held aside')
    axs[2].bar(['Fold 1','Fold 2','Fold 3'],[10,9,10],label='No puncture',color='#248f91');axs[2].bar(['Fold 1','Fold 2','Fold 3'],[18,18,17],bottom=[10,9,10],label='Puncture/tear',color='#ee874d');axs[2].set_title('Grouped development evaluation');axs[2].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'data_overview.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3));d=summary['dimensions'];ax.bar(list(d),list(d.values()),color='#248f91');ax.set(xlabel='Original dimensions',ylabel='Images',title='Resolution distribution');fig.tight_layout();fig.savefig(out/'image_dimensions.png',dpi=160);plt.close(fig)
    # Local visual evidence for slides only; do not redistribute source images in Git.
    local=Path('outputs/midterm');local.mkdir(exist_ok=True)
    selected=['12','24','41','79','106','110'];canvas=Image.new('RGB',(1200,470),'white');draw=ImageDraw.Draw(canvas)
    for k,identity in enumerate(selected):
        r=next(r for r in rows if r['id']==identity)
        with Image.open(r['path']) as im:
            im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((195,410));canvas.paste(im,(k*200,0))
        draw.text((k*200+3,420),f"ID {identity}: "+({'0':'no puncture','1':'puncture/tear','':'uncertain'}[r['label']]),fill='black')
    canvas.save(local/'examples.jpg')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
