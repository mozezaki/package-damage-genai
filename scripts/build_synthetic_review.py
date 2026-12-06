"""Verify matched synthetic outputs and build an offline human review page."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('batch', type=Path)
    args = ap.parse_args()
    records = []
    for folder in sorted((args.batch / 'candidates').glob('pair_*')):
        source = np.asarray(Image.open(folder / 'source.png').convert('RGB'))
        outside = np.asarray(Image.open(folder / 'mask.png')) == 0
        for arm in ['generic', 'targeted']:
            path = folder / (arm + '.png')
            if not path.exists() or not path.with_suffix('.json').exists():
                continue
            meta = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
            assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['output_sha256']
            with Image.open(path) as im:
                pixels = np.asarray(im.convert('RGB'))
            assert np.array_equal(pixels[outside], source[outside])
            if meta['protected_box']:
                x1, y1, x2, y2 = [round(v * 1024) for v in meta['protected_box']]
                assert np.array_equal(pixels[y1:y2, x1:x2], source[y1:y2, x1:x2])
            assert meta['source_split'] == 'train' and not meta['training_eligible']
            meta.update(image=path.relative_to(args.batch).as_posix(), source=(folder/'source.png').relative_to(args.batch).as_posix())
            records.append(meta)
    assert len(records) == 60, f'Expected 60 generated candidates, found {len(records)}'
    assert len({r['source_sha256'] for r in records}) == 30
    assert all(sum(r['arm']==arm and r['intended_label']==label for r in records)==15 for arm in ['generic','targeted'] for label in [0,1])
    template = Path(__file__).with_name('synthetic_review_template.html').read_text(encoding='utf-8')
    data = json.dumps(records).replace('<', '\\u003c')
    key = hashlib.sha256(data.encode()).hexdigest()[:16]
    (args.batch/'review.html').write_text(template.replace('__RECORDS__', data).replace('__KEY__', key), encoding='utf-8')
    summary = dict(candidates=60, pairs=30, sources=30, per_arm={'generic':30,'targeted':30},
                   positive_per_arm=15, negative_per_arm=15, accepted=0, training_eligible=0,
                   all_sources_train=True, hashes_verified=True, outside_masks_verified=True,
                   protected_regions_verified=True, review_key=key,
                   note='Generation candidates only. Human quality/label review is pending; no synthetic training or evaluation has run.')
    (args.batch/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print((args.batch/'review.html').resolve())


if __name__ == '__main__':
    main()
