"""Real-only pilot: frozen ImageNet ResNet18 + trained logistic regression.

Three-fold grouped out-of-fold evaluation is DEVELOPMENT evidence, not a final
test. No synthetic images, hyperparameter search, or test-based threshold tuning.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, ImageDraw
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, precision_score, recall_score, f1_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import resnet18, ResNet18_Weights
import joblib


def metrics(y, prediction):
    return dict(accuracy=accuracy_score(y, prediction),
                balanced_accuracy=balanced_accuracy_score(y, prediction),
                precision=precision_score(y, prediction, zero_division=0),
                recall=recall_score(y, prediction, zero_division=0),
                f1=f1_score(y, prediction, zero_division=0),
                confusion_matrix=confusion_matrix(y, prediction, labels=[0, 1]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('outputs/torch_cache'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['TORCH_HOME'] = str(args.cache.resolve())
    torch.manual_seed(42); np.random.seed(42)
    torch.set_num_threads(4)
    rows = list(csv.DictReader(args.manifest.open(encoding='utf-8-sig')))
    rows = [r for r in rows if r['decision'] == 'keep']
    for row in rows:
        assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() == row['sha256'], row['path']
    assert len({r['sha256'] for r in rows}) == len(rows), 'Exact duplicates in manifest'
    y = np.array([int(r['label']) for r in rows])
    groups = np.array([r['physical_group'] for r in rows])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    # Pad the whole photograph to a square to avoid cropping away edge defects.
    transform = weights.transforms()
    features = []
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            batch = []
            for row in rows[start:start+16]:
                with Image.open(row['path']) as src:
                    im = ImageOps.exif_transpose(src).convert('RGB')
                    side = max(im.size)
                    im = ImageOps.pad(im, (side, side), color=(127, 127, 127))
                    im = im.resize((224, 224), Image.Resampling.BILINEAR)
                    # Normalize only: avoid the default center-crop.
                    array = np.asarray(im, dtype=np.float32).copy() / 255.0
                    tensor = torch.from_numpy(array).permute(2, 0, 1)
                    tensor = (tensor - torch.tensor(transform.mean)[:, None, None]) / torch.tensor(transform.std)[:, None, None]
                    batch.append(tensor)
            features.append(model(torch.stack(batch).to(device)).cpu().numpy())
    X = np.concatenate(features)
    probabilities = np.zeros(len(rows)); folds = np.zeros(len(rows), dtype=int)
    majority = np.zeros(len(rows), dtype=int)
    split = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    fold_results = []
    for fold, (train, val) in enumerate(split.split(X, y, groups)):
        assert not set(groups[train]) & set(groups[val]), 'Group leakage'
        assert set(y[train]) == {0, 1} and set(y[val]) == {0, 1}
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000, random_state=42))
        classifier.fit(X[train], y[train])
        probabilities[val] = classifier.predict_proba(X[val])[:, 1]
        folds[val] = fold
        majority[val] = int(y[train].mean() >= 0.5)
        joblib.dump(classifier, args.output / f'classifier_fold_{fold}.joblib')
        result = metrics(y[val], (probabilities[val] >= 0.5).astype(int))
        fold_results.append(dict(fold=fold, train_images=len(train), evaluation_images=len(val), **result))
        print(json.dumps(fold_results[-1]), flush=True)
    prediction = (probabilities >= 0.5).astype(int)
    records = [{**r, 'fold':int(folds[i]), 'probability_punctured':float(probabilities[i]),
                'prediction':int(prediction[i]), 'correct':bool(prediction[i] == y[i])} for i, r in enumerate(rows)]
    with (args.output / 'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys()); writer.writeheader(); writer.writerows(records)
    summary = dict(model='ImageNet ResNet18 frozen features + StandardScaler + balanced logistic regression',
                   protocol='3-fold StratifiedGroupKFold, seed 42; development evaluation only',
                   manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                   images=len(rows), groups=len(set(groups)), negative=int((y==0).sum()), positive=int((y==1).sum()),
                   device=device, torch_version=torch.__version__, threshold=0.5,
                   pooled=metrics(y, prediction), majority_baseline=metrics(y, majority), folds=fold_results)
    (args.output / 'metrics.json').write_text(json.dumps(summary, indent=2))
    errors = [r for r in records if not r['correct']]
    for start in range(0, len(errors), 12):
        canvas = Image.new('RGB', (1000, 810), 'white'); draw = ImageDraw.Draw(canvas)
        for k, r in enumerate(errors[start:start+12]):
            x, yy = k%4*250, k//4*270
            with Image.open(r['path']) as src:
                im = ImageOps.exif_transpose(src).convert('RGB'); im.thumbnail((245, 235)); canvas.paste(im, (x, yy))
            draw.text((x+2, yy+238), f"ID {r['id']} true={r['label']} pred={r['prediction']}", fill='black')
            draw.text((x+2, yy+252), f"P(hole/tear)={r['probability_punctured']:.2f}", fill='black')
        canvas.save(args.output / f'errors_{start//12:02d}.jpg')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
