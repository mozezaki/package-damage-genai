"""Build a private, portable snapshot from reviewed originals. Run from outputs/puncture_v2."""
import csv, hashlib, io, json, zipfile
from pathlib import Path
from PIL import Image
import imagehash

desktop = Path.home() / 'Desktop/Package_Datasets'
root = Path('cohort_v1')
def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def collect():
    files = root / 'images'
    files.mkdir(parents=True, exist_ok=True)
    rows = []
    def add(data, sha, label, source, name, scene='', crushed='', prior='unassigned'):
        assert hashlib.sha256(data).hexdigest() == sha, name
        with Image.open(io.BytesIO(data)) as im:
            ext = im.format.lower()
            im = im.convert('RGB')
            ph = [str(imagehash.phash(im.rotate(i, expand=True))) for i in (0,90,180,270)]
            pixel = hashlib.sha256(im.tobytes()).hexdigest()
        dest = files / (sha+'.'+ext)
        if not dest.exists():
            dest.write_bytes(data)
        assert dest.read_bytes()==data
        rows.append(dict(source=source,domain='synthetic' if scene else 'real',original=name,
                         scene=scene,prior=prior,label=int(label),crushed=crushed,sha256=sha,
                         path=dest.relative_to(root).as_posix(),width=im.width,height=im.height,
                         pixels=pixel,phash=' '.join(ph)))
    names = {r['id']:r['source'] for r in json.loads(Path('apizee/annotations.json').read_text())}
    archives = {k:zipfile.ZipFile(desktop / v) for k,v in
                [('BoxCondition','BoxCondition.v1i.folder.zip'),('PackageV2','Package V2.v4i.coco.zip')]}
    for r in read('reviewed_pool_after_recovery183.csv'):
        s,f = r['source'],r['file']
        if s=='Apizee':
            data=(Path('apizee')/f).read_bytes()
            name=names[Path(f).stem]
        else:
            data=archives[s].read(f)
            name=Path(f).name.split('.rf.')[0]
        add(data,r['sha256'],r['label'],s,name,crushed=r['crushed'],prior=r['split'])
    print('Real photos verified',flush=True)
    for r in read('flux20/reviewed.csv'):
        add((Path('flux20')/r['file']).read_bytes(),r['sha256'],r['observed_hole'],'FLUX20',r['file'],r['scene'],r['observed_crushed'])
    for n in (200,300,400):
        directory=desktop/'FLUX syntethic images'/f'Batch{n}'
        index=read(directory/'Batch300-review.csv' if n==300 else f'flux{n}/Batch{n}-final.csv')
        lookup={r['sha256']:r for r in index}
        for p in sorted(directory.glob('*punctured/*/*.png')):
            data=p.read_bytes()
            r=lookup[hashlib.sha256(data).hexdigest()]
            label=int(p.parent.parent.name=='punctured')
            assert p.parent.name in (('hole_and_crushed','hole_only') if label else ('crushed','intact'))
            add(data,r['sha256'],label,f'FLUX{n}',p.name,r['scene'],int('crushed' in p.parent.name))
    assert len(rows)==len({r['sha256'] for r in rows})==2131
    write(root/'inventory.csv',rows)
    print('Verified',len(rows),'files')
if __name__=='__main__':
    collect()
