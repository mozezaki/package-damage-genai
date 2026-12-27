"""Fixed SigLIP 2 zero-shot and prototype comparisons. Run from outputs/puncture_v2."""
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.nn.functional import normalize
from transformers import AutoImageProcessor, AutoTokenizer, SiglipModel

from classify import select

ROOT = Path('cohort_v1')
MODEL = Path('weights/siglip')
OUT = ROOT / 'low_shot'
PROMPTS = [
    'a photo of a cardboard shipping box with an unbroken cardboard surface.',
    'a photo of a cardboard shipping box with a visible torn hole through the cardboard.',
]
SEEDS = range(42, 52)
DOMAINS = ('real', 'synthetic')
ARMS = {'real5': (5, 0), 'real10': (10, 0), 'mixed10': (5, 5), 'synthetic10': (0, 10)}


def write(name, records):
    with (OUT / name).open('w', newline='', encoding='utf8') as file:
        w = csv.DictWriter(file, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def support_sets(rows):
    # Nested draws ensure mixed10 adds synthetic examples to exactly real5.
    for seed in SEEDS:
        rng = random.Random(seed)
        draws = {}
        used = set()
        for domain in DOMAINS:
            for label in ('0', '1'):
                pool = [r for r in rows if r['split'] == 'train'
                        and r['domain'] == domain and r['label'] == label]
                rng.shuffle(pool)
                selected = []
                for r in pool:
                    if r['group'] in used:
                        continue
                    used.add(r['group'])
                    selected.append(r['sha256'])
                    if len(selected) == 10:
                        break
                assert len(selected) == 10
                draws[domain, label] = selected
        for arm, (nr, ns) in ARMS.items():
            yield arm, seed, [draws['real', y][:nr] + draws['synthetic', y][:ns] for y in ('0', '1')]


def evaluate(arm, seed, val, similarities, predictions, metrics):
    margin = (similarities[:, 1] - similarities[:, 0]).tolist()
    assert torch.isfinite(similarities).all()
    for domain in DOMAINS:
        counts = Counter()
        for r, score in zip(val, margin, strict=True):
            if r['domain'] != domain:
                continue
            y, pred = int(r['label']), int(score > 0)
            counts[y, pred] += 1
            predictions.append(dict(arm=arm, seed=seed, domain=domain, sha256=r['sha256'],
                                    label=y, pred=pred, cosine_margin=score))
        tn, fp, fn, tp = [counts[k] for k in ((0,0),(0,1),(1,0),(1,1))]
        metrics.append(dict(arm=arm, seed=seed, domain=domain, tn=tn, fp=fp, fn=fn, tp=tp,
                            recall=tp/(tp+fn), fpr=fp/(fp+tn), f1=2*tp/(2*tp+fp+fn),
                            balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2))


@torch.inference_mode()
def main():
    manifest = ROOT / 'manifest.csv'
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert digest == '54e4a169937b27c7ae2816fab3a2235b151543e7da8fc04cfbaa7fc009b9166f'
    with manifest.open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    _, val = select(rows, 'real', 2, 42)
    ref = json.loads((ROOT/'siglip_real/results.json').read_text())
    assert {r['sha256'] for r in val} == {p['sha256'] for p in ref['predictions']}
    assert len(val) == 323
    plans = list(support_sets(rows))
    ids = {i for _, _, pair in plans for group in pair for i in group}
    chosen = val + [r for r in rows if r['sha256'] in ids]
    assert len(chosen) == len(ids) + len(val)
    assert all(r['split'] == 'train' for r in chosen[len(val):])
    revision = (MODEL/'revision.txt').read_text().strip()
    assert revision == '75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2'
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    processor = AutoImageProcessor.from_pretrained(MODEL, local_files_only=True)
    net = SiglipModel.from_pretrained(MODEL, local_files_only=True).eval().to(dev)
    inputs = tokenizer(PROMPTS, padding='max_length', max_length=64,
                       truncation=True, return_tensors='pt').to(dev)
    text = normalize(net.get_text_features(input_ids=inputs.input_ids,
                        attention_mask=inputs.get('attention_mask')).pooler_output)
    print('Tokenizer',type(tokenizer).__name__, 'support union',len(ids), 'validation',len(val))
    vectors = {}
    for j in range(0, len(chosen), 16):
        part = chosen[j:j+16]
        images = []
        for r in part:
            path = ROOT/r['path']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == r['sha256']
            with Image.open(path) as im:
                images.append(im.convert('RGB'))
        x = processor(images=images, return_tensors='pt').pixel_values.to(dev)
        z = normalize(net.get_image_features(pixel_values=x).pooler_output)
        if j == 0:
            logits = net(pixel_values=x, input_ids=inputs.input_ids,
                         attention_mask=inputs.get('attention_mask')).logits_per_image
            assert torch.equal(logits.argmax(1), (z @ text.T).argmax(1))
        vectors.update((r['sha256'], v) for r,v in zip(part,z))
    queries = torch.stack([vectors[r['sha256']] for r in val])
    predictions, metrics, supports = [], [], []
    evaluate('zero', '', val, queries @ text.T, predictions, metrics)
    for arm, seed, pair in plans:
        centers = normalize(torch.stack([torch.stack([vectors[i] for i in group]).mean(0)
                                         for group in pair]))
        evaluate(arm, seed, val, queries @ centers.T, predictions, metrics)
        for label, group in enumerate(pair):
            supports.extend(dict(arm=arm, seed=seed, label=label, sha256=i) for i in group)
    OUT.mkdir(exist_ok=True)
    write('metrics.csv', metrics)
    write('predictions.csv', predictions)
    write('supports.csv', supports)
    (OUT/'protocol.json').write_text(json.dumps(dict(prompts=PROMPTS, seeds=list(SEEDS),
        arms=ARMS, manifest=digest, revision=revision, split='validation',
        decision='positive if cosine similarity to positive exceeds negative'),indent=2))
    print(len(metrics), 'metric rows', len(predictions), 'predictions')


if __name__ == '__main__':
    main()

