"""Build contact sheets and verify batch integrity; never approve labels automatically."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('batch', type=Path)
    args = ap.parse_args()
    source = np.asarray(Image.open(args.batch / 'source.png').convert('RGB'))
    files = sorted(args.batch.glob('*/candidate.png'))
    records = []
    for start in range(0, len(files), 8):
        canvas = Image.new('RGB', (1000, 560), 'white'); draw = ImageDraw.Draw(canvas)
        full = Image.new('RGB', (1000, 560), 'white'); full_draw = ImageDraw.Draw(full)
        for k, path in enumerate(files[start:start+8]):
            meta = json.loads((path.parent / 'metadata.json').read_text())
            assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['output_sha256']
            im = Image.open(path).convert('RGB')
            mask = np.asarray(Image.open(path.parent/'mask.png'))
            assert np.array_equal(np.asarray(im)[mask==0], source[mask==0])
            box = [round(v*1024) for v in meta['mask_xyxy_normalized']]
            crop = im.crop((box[0]-40,box[1]-40,box[2]+40,box[3]+40))
            crop.thumbnail((245,245)); im.thumbnail((245,245))
            x,y=k%4*250,k//4*280
            canvas.paste(crop,(x,y)); full.paste(im,(x,y))
            draw.text((x+2,y+248),path.parent.name,fill='black')
            full_draw.text((x+2,y+248),path.parent.name,fill='black')
            records.append(dict(trial=path.parent.name,intended_label=meta['intended_label'],
                                acceptance=meta['acceptance'],source_sha256=meta['source_sha256'],
                                output_sha256=meta['output_sha256'],physical_group=meta['physical_group'],
                                prohibited_evaluation_fold=meta['prohibited_evaluation_fold'],
                                review_note=meta.get('review_note','')))
        canvas.save(args.batch/f'review_crops_{start//8:02d}.jpg')
        full.save(args.batch/f'review_full_{start//8:02d}.jpg')
    with (args.batch/'review.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
    print(f'{len(records)} image hashes and outside-mask regions verified. Review labels manually.')


if __name__ == '__main__':
    main()
