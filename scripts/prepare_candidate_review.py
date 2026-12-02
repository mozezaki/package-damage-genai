"""Create a read-only gallery and review CSV without changing original images."""
import argparse
import csv
import hashlib
import html
from pathlib import Path
from PIL import Image, ImageOps

FIELDS = ['id', 'path', 'sha256', 'width', 'height', 'error', 'decision', 'label',
          'features', 'physical_group', 'design_group', 'source_url', 'license', 'notes']

def prepare(source, output):
    source, output = source.resolve(), output.resolve()
    if not source.is_dir():
        raise ValueError(f'Image folder does not exist: {source}')
    if output == source or source in output.parents:
        raise ValueError('Output must be outside the input image folder.')
    review = output / 'review.csv'
    if review.exists():
        raise FileExistsError(f'Existing review preserved: {review}')
    paths = sorted(p for p in source.rglob('*') if p.is_file() and
                   p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff', '.bmp'})
    if not paths:
        raise ValueError('No supported images found.')
    (output / 'previews').mkdir(parents=True, exist_ok=True)
    rows, cards = [], []
    for index, path in enumerate(paths, 1):
        key = f'C{index:03d}'
        row = dict.fromkeys(FIELDS, '')
        row.update(id=key, path=path.relative_to(source).as_posix(), decision='review')
        try:
            row['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as original:
                im = ImageOps.exif_transpose(original).convert('RGB')
                row.update(width=im.width, height=im.height)
                im.thumbnail((700, 520))
                im.save(output / 'previews' / f'{key}.jpg', quality=88)
            preview = f'<img src="previews/{key}.jpg" loading="lazy" alt="{key}">'
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
            row['decision'] = 'exclude'
            preview = '<p>Image could not be read.</p>'
        cards.append(f'<article><h2>{key}</h2>{preview}<p>{html.escape(row["path"])}</p></article>')
        rows.append(row)
    with review.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    page = '''<!doctype html><html lang="en"><meta charset="utf-8">
<title>Package candidate review</title><style>
body{font:16px system-ui;margin:24px;background:#f3f4f6;color:#17212b}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:20px}
article{background:white;padding:16px;border-radius:10px;overflow-wrap:anywhere}
img{width:100%;height:340px;object-fit:contain} h2{margin-top:0}
</style><h1>Package candidate review</h1>
<p>Read-only gallery. Record decisions in review.csv; this page does not save labels.</p>
<p>0: no visible unintended cardboard puncture or tear. 1: visible unintended
puncture or tear. Leave uncertain labels blank.</p><main>'''
    (output / 'gallery.html').write_text(page + '\n'.join(cards) + '</main></html>', encoding='utf-8')
    print(f'Candidates: {len(rows)}; unreadable: {sum(bool(r["error"]) for r in rows)}')
    print(f'Gallery: {output / "gallery.html"}')
    return rows

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.input, args.output)
