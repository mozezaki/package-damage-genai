# SigLIP 2 | Zero-shot and few-shot validation

Each method saw the same 187 real and 136 synthetic validation images. No test image was used. Counts below are examples **per class**. The model weights stayed frozen.

| Examples per class | Real balanced accuracy | Synthetic balanced accuracy | Real recall | Real false-alarm rate | Real F1 |
|---|---:|---:|---:|---:|---:|
| Text only | 84.72% | 98.53% | 70.53% | 1.09% | 82.21% |
| 5 real | 78.05% (+/- 3.88 pp) | 86.62% (+/- 15.64 pp) | 79.58% | 23.48% | 78.74% |
| 10 real | 77.84% (+/- 2.23 pp) | 90.37% (+/- 11.69 pp) | 78.84% | 23.15% | 78.31% |
| 5 real + 5 synthetic | 80.26% (+/- 3.18 pp) | 99.26% (+/- 0.78 pp) | 80.42% | 19.89% | 80.59% |
| 10 synthetic | 80.75% (+/- 1.45 pp) | 99.85% (+/- 0.31 pp) | 73.89% | 12.39% | 79.48% |

Values average ten selections of training examples, except for the single fixed text comparison. Spread is sample SD in percentage points across selections. It does not measure uncertainty across new validation datasets.

## Comparison on real photos

- Mixed minus 5 real per class averaged +2.21 points. Mixed scored higher in 8 of 10 paired draws.
- Mixed minus 10 real per class averaged +2.42 points. Mixed scored higher in 8 of 10 paired draws.

## Fixed procedure

Zero-shot compares a normalized image vector with two normalized text vectors. The class descriptions in label order are

- a photo of a cardboard shipping box with an unbroken cardboard surface.
- a photo of a cardboard shipping box with a visible torn hole through the cardboard.

Few-shot uses one prototype per class. Average normalized support image vectors, normalize the mean and choose the higher cosine similarity. Ties select no hole. Score margins are not calibrated probabilities. No gradient updates or validation threshold search were used.

Seeds 42 through 51 sample training examples from distinct groups. Each mixed draw retains the five real examples per class from the smaller control and adds five synthetic ones from the synthetic draw. The larger real control retains those same five real examples and adds five real examples per class.

The support pool, model and validation split are fixed across draws. The choice of SigLIP 2 follows earlier validation comparisons. Zero-shot here means no labeled support images in the prediction rule. This is exploratory validation.

Run low_shot.py then report_low_shot.py from outputs/puncture_v2 with the local SigLIP 2 checkpoint and tokenizer. The private low_shot directory under cohort_v1 retains protocol.json, supports.csv, predictions.csv and metrics.csv.

Checkpoint revision 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2

Manifest SHA-256 54e4a169937b27c7ae2816fab3a2235b151543e7da8fc04cfbaa7fc009b9166f
