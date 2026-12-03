"""Read-only candidate audit. Writes reports; never changes source images."""
import argparse, csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageOps
import imagehash

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(args.manifest.open(encoding='utf-8-sig')))
    cache = []
    errors = []
    for path in sorted(args.dataset.rglob('*')):
        if path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff'}:
            continue
        try:
            with Image.open(path) as im:
                ph = int(str(imagehash.phash(ImageOps.exif_transpose(im).convert('RGB'))), 16)
            cache.append((path, hashlib.sha256(path.read_bytes()).hexdigest(), ph))
        except Exception as exc:
            errors.append({'path': str(path), 'error': str(exc)})
    pairs = []
    for row in rows:
        path = Path(row['paths'].split(' | ')[0])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Candidate changed: {path}')
        with Image.open(path) as im:
            ph = int(str(imagehash.phash(ImageOps.exif_transpose(im).convert('RGB'))), 16)
        for other, sha, oph in cache:
            if sha == row['sha256']:
                continue
            distance = (ph ^ oph).bit_count()
            if distance <= 6:
                pairs.append({'candidate': str(path), 'candidate_sha256': row['sha256'],
                    'dataset_image': str(other.relative_to(args.dataset)),
                    'dataset_split': other.relative_to(args.dataset).parts[0],
                    'phash_distance': distance, 'status': 'candidate_only_manual_review_required'})
    fields = ['candidate', 'candidate_sha256', 'dataset_image', 'dataset_split', 'phash_distance', 'status']
    with (args.output / 'near_duplicate_review.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(pairs)
    summary = {'unique_candidates': len(rows), 'user_labels': dict(Counter(r['user_label'] for r in rows)),
        'dataset_images_checked': len(cache), 'read_errors': errors,
        'near_duplicate_candidate_pairs': len(pairs),
        'candidates_with_possible_valid_test_relatives': len({p['candidate_sha256'] for p in pairs if p['dataset_split'] in {'valid', 'test'}}),
        'note': 'Perceptual similarity is not proof of duplication. No final splits assigned.'}
    (args.output / 'audit_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary))

if __name__ == '__main__':
    main()
