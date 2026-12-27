"""Reconstruct the classifier manifest from an authorized directory of original files."""
from pathlib import Path
import argparse,csv,hashlib
from classify import select

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('images',type=Path)
    ap.add_argument('destination',type=Path)
    a=ap.parse_args()
    with (Path(__file__).resolve().parents[2]/'reports/puncture_v2/cohort.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    wanted={r['sha256'] for r in rows}
    found={}
    for path in a.images.resolve().rglob('*'):
        if path.is_file() and path.suffix.lower() in ('.jpg','.png','.jpeg','.webp','.bmp'):
            with path.open('rb') as f:
                key=hashlib.file_digest(f,'sha256').hexdigest()
            if key in wanted:
                found[key]=path
    if wanted-found.keys():
        raise SystemExit(f'Missing {len(wanted-found.keys())} exact files. No manifest written.')
    for r in rows:
        r.update(path=str(found[r['sha256']]),review='approved')
    for arm,count in [('real',150),('real',300),('mixed',300),('synthetic',300)]:
        train,val=select(rows,arm,count,42)
        print(arm,len(train),len(val))
    a.destination.parent.mkdir(exist_ok=True,parents=True)
    with a.destination.open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    main()
