"""Verify saved binary decisions and paired group interval without images or GPU."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPORT = Path(__file__).resolve().parents[2] / "reports/puncture_v2"


def read(name):
    with (REPORT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


rows = read("cohort.csv") + read("expansion_additions.csv")
assert len(set(r["sha256"] for r in rows)) == len(rows) == 2642
assert Counter(r["split"] for r in rows) == dict(train=2000, validation=323, test=319)
assert all(r["split"] == "train" for r in rows[2130:])
assert len(set((r["group"], r["split"]) for r in rows)) == len(set(r["group"] for r in rows))
metrics = {(r["method"], r["split"], r["domain"]): r for r in read("expansion_metrics.csv")}
assert len(metrics) == 84
seen = set()
correct = defaultdict(list)
for run in read("expansion_predictions.csv"):
    split = run["split"]
    items = [r for r in rows if r["split"] == split]
    predicted = run["predictions_in_cohort_order"]
    assert len(items) == len(predicted) and set(predicted) <= {"0", "1"}
    for domain in ("real", "synthetic"):
        key = (run["method"], split, domain)
        assert key not in seen
        seen.add(key)
        m = metrics[key]
        pairs = [(r["label"], p) for r, p in zip(items, predicted) if r["domain"] == domain]
        counts = Counter(pairs)
        tn, fp, fn, tp = [counts[tuple(k)] for k in ("00", "01", "10", "11")]
        assert [int(m[k]) for k in ("tn", "fp", "fn", "tp")] == [tn, fp, fn, tp]
        ba = (tn / (tn + fp) + tp / (tp + fn)) / 2
        assert abs(float(m["ba"]) - ba) < 1e-10
        if split == "test" and domain == "real" and m["fine_tuned"] == "True":
            correct[int(m["n_train"])].append([y == p for y, p in pairs])
assert seen == set(metrics)
assert {n: len(v) for n, v in correct.items()} == {1167: 3, 2000: 3}
test = [r for r in rows if r["split"] == "test" and r["domain"] == "real"]
y = np.array([int(r["label"]) for r in test])
groups, index = np.unique([r["group"] for r in test], return_inverse=True)
delta = np.mean(correct[2000], axis=0) - np.mean(correct[1167], axis=0)
weights = np.random.default_rng(42).multinomial(
    len(groups), np.ones(len(groups)) / len(groups), size=20000
)[:, index]
boot = sum((weights @ (delta * (y == k))) / (weights @ (y == k)) for k in (0, 1)) / 2
print("84 confusion matrices and balanced accuracies verified")
print("Gain in points", 50 * sum(delta[y == k].mean() for k in (0, 1)))
print("Paired group 95% interval", np.quantile(boot, [.025, .975]) * 100)
shared = ~np.any(correct[2000] + correct[1167], axis=0)
print("Shared misses and false alarms", sum(shared & (y == 1)), sum(shared & (y == 0)))

