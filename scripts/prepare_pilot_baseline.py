"""Inventory the Desktop pilot without modifying originals; create review sheets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import imagehash
from PIL import Image, ImageOps, ImageDraw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, hashes = [], []
    for folder, label in [('not_punctured', 0), ('punctured', 1), ('uncertain', '')]:
        for path in sorted((args.input / folder).iterdir()):
            if path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}:
                continue
            with Image.open(path) as src:
                im = ImageOps.exif_transpose(src).convert('RGB')
                variants = [im.rotate(a, expand=True) for a in [0, 90, 180, 270]]
                variants += [ImageOps.mirror(v) for v in variants[:]]
                hashes.append([int(str(imagehash.phash(v)), 16) for v in variants])
            rows.append(dict(id=len(rows), path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             label=label, folder=folder))
    with (args.output / 'inventory.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    pairs = []
    for i in range(len(rows)):
        for j in range(i):
            distance = min((a ^ b).bit_count() for a in hashes[i] for b in hashes[j])
            if distance <= 8:
                pairs.append(dict(a=j, b=i, distance=distance))
    (args.output / 'similar_pairs.json').write_text(json.dumps(pairs, indent=2))
    labeled = [r for r in rows if r['label'] != '']
    for start in range(0, len(labeled), 16):
        canvas = Image.new('RGB', (1000, 1040), 'white'); draw = ImageDraw.Draw(canvas)
        for k, row in enumerate(labeled[start:start+16]):
            x, y = (k % 4)*250, (k // 4)*260
            with Image.open(row['path']) as src:
                im = ImageOps.exif_transpose(src).convert('RGB'); im.thumbnail((245, 232))
                canvas.paste(im, (x, y))
            draw.text((x+3, y+235), f"ID {row['id']} | label {row['label']}", fill='black')
        canvas.save(args.output / f'review_{start//16:02d}.jpg')
    print(json.dumps({'images': len(rows), 'similar_pairs': pairs}))


if __name__ == '__main__':
    main()
