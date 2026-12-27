"""Rebuild the published 2,130 image study from four local ZIP files. Standard library only."""
from pathlib import Path
from zipfile import ZipFile
import csv, hashlib, argparse, io

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archives', type=Path, help='Folder with FLUX-892.zip and all three Roboflow ZIP exports')
    ap.add_argument('output', type=Path, help='New directory for the dataset')
    ap.add_argument('--cohort',type=Path,default=Path(__file__).resolve().parents[2]/'reports/puncture_v2/cohort.csv')
    args=ap.parse_args()
    if args.output.exists():
        ap.error('Choose a new output directory.')
    with args.cohort.open(encoding='utf-8-sig', newline='') as f:
        rows=list(csv.DictReader(f))
    wanted={r['sha256']:r for r in rows}
    if len(wanted)!=2130 or len(rows)!=2130:
        ap.error('Expected 2,130 unique rows in cohort.csv')
    hits={}
    for archive in sorted(args.archives.glob('*.zip')):
        with ZipFile(archive) as z:
            for entry in z.infolist():
                ext=Path(entry.filename).suffix.lower()
                if ext not in {'.png','.jpg','.jpeg','.webp'} or entry.file_size>20_000_000:
                    continue
                h=hashlib.sha256(z.read(entry)).hexdigest()
                if h in wanted:
                    hits[h]=(archive,entry.filename,ext)
    if set(hits)!=set(wanted):
        from collections import Counter
        ap.error('Missing exact file matches by source: '+str(Counter(wanted[h]['source'] for h in wanted.keys()-hits.keys())))
    args.output.mkdir(parents=True)
    for archive in sorted(set(v[0] for v in hits.values())):
        with ZipFile(archive) as z:
            for h,(src,name,ext) in hits.items():
                if src!=archive:continue
                row=wanted[h]
                if row['split'] not in ('train','validation','test') or row['label'] not in ('0','1'):
                    raise ValueError('Invalid split or label')
                rel=Path(row['split'])/('hole' if row['label']=='1' else 'no_hole')/(h+ext)
                target=args.output/rel
                target.parent.mkdir(parents=True,exist_ok=True)
                data=z.read(name)
                if hashlib.sha256(data).hexdigest()!=h:raise ValueError('Input changed')
                target.write_bytes(data)
                row.update(path=rel.as_posix(),review='approved')
    with (args.output/'manifest.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('Rebuilt 2,130 verified files in',args.output)

if __name__=='__main__':main()
