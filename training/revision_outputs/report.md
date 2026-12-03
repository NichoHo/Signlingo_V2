# JOIV revision: Person 1 results (A1, A10b, A4, A5, A6a)

Source of predictions: phase2_results.json, single run (no seed repetitions yet).
dataset.npz labels match all 16 saved folds exactly.

## A1. Block D is computed per frame

Block D has 4 values per frame: mouth_aperture, mouth_width, brow_raise_L, brow_raise_R. There is no eye ratio:
the retained face landmarks have no eyelid contour (prepare_features, BLOCK_D_FEATURES).
Face detected in 99.92% of all frames.

| feature | mean SD across the 30 frames of a sequence | SD of sequence means | ratio |
|---|---|---|---|
| mouth_aperture | 0.0519 | 0.0481 | 1.08 |
| mouth_width | 0.0367 | 0.0461 | 0.80 |
| brow_raise_L | 0.0921 | 0.1434 | 0.64 |
| brow_raise_R | 0.0979 | 0.1388 | 0.71 |

Resting level per signer (mean of sequence means). Large gaps here are what
lets Block D identify the signer:

| signer | mouth_aperture | mouth_width | brow_raise_L | brow_raise_R |
|---|---|---|---|---|
| A | 0.048 | 0.802 | 0.523 | 0.567 |
| B | 0.062 | 0.778 | 0.573 | 0.582 |
| C | 0.111 | 0.812 | 0.714 | 0.735 |
| D | 0.126 | 0.811 | 0.417 | 0.442 |

## A10b. Face Shift

Executed the augmentation cell of run_ablation.ipynb unchanged and compared one
sequence augmented with and without the shift (same random seed).

- Blocks A, B, C: unchanged (max |diff| 0.0e+00).
- Block D: each ratio gets its own offset, the same in all 30 frames: mouth_aperture -0.0385, mouth_width -0.0280, brow_raise_L +0.0523, brow_raise_R -0.0693.
- Offsets are drawn uniformly in [-0.07, 0.07], once per augmented copy.

So the shift is added to the ratio VALUES, not to the face landmarks. It does change
Block D. Neither reply version in the letter is right (both assume landmark shifts).
The un-augmented original of every training sequence also stays in the pool,
so 1 in AUG_FACTOR (= 3) training copies carries no shift.

## A5. Per-fold ABC vs ABCD

| held-out signer | n | ABC % | ABCD % | ABCD - ABC (pp) | 95% bootstrap CI (pp) | McNemar b / c | p |
|---|---|---|---|---|---|---|---|
| A | 966 | 70.81 | 65.73 | -5.07 | -7.87 to -2.28 | 117 / 68 | 0.000 |
| B | 800 | 72.38 | 72.12 | -0.25 | -3.12 to +2.62 | 73 / 71 | 0.934 |
| C | 800 | 60.88 | 60.12 | -0.75 | -3.50 to +2.00 | 67 / 61 | 0.659 |
| D (native) | 1834 | 82.61 | 82.55 | -0.05 | -1.58 to +1.47 | 99 / 98 | 1.000 |
| macro mean (each fold 0.25) | 4400 | 71.67 | 70.13 | -1.53 | | | |
| sequence-weighted mean | 4400 | 74.20 | 72.89 | -1.32 | | | |

b = sequences ABC got right and ABCD got wrong, c = the reverse. p is the exact
two-sided McNemar test. The CI resamples the held-out sequences of that fold.

Where the ABCD decline sits (sum over folds = -6.13 pp):
- A: -5.07 pp (83% of the total)
- B: -0.25 pp (4% of the total)
- C: -0.75 pp (12% of the total)
- D: -0.05 pp (1% of the total)
- Three non-native folds together: -6.07 pp, native fold: -0.05 pp.

All arms per fold (accuracy %):

| arm | A | B | C | D | macro mean | weighted mean |
|---|---|---|---|---|---|---|
| A_hands | 66.15 | 71.00 | 62.50 | 74.97 | 68.66 | 70.05 |
| AB_artic | 69.88 | 76.62 | 62.38 | 71.76 | 70.16 | 70.52 |
| ABC_postural | 70.81 | 72.38 | 60.88 | 82.61 | 71.67 | 74.20 |
| ABCD_facial | 65.73 | 72.12 | 60.12 | 82.55 | 70.13 | 72.89 |

## A4. Per-class ABCD - ABC

Pooled over the 4 held-out folds (110 sequences per class). Full table with the
per-signer differences: revision_outputs/a4_per_class.csv. The ratings test
(Spearman rho against the per-class NMS ratings) waits for Person 3's ratings.

| class | NMS-focused | ABC % | ABCD % | ABCD - ABC (pp) |
|---|---|---|---|---|
| Selamat Sore | no | 91.82 | 71.82 | -20.00 |
| Mereka | no | 46.36 | 27.27 | -19.09 |
| Tinggi | yes | 60.91 | 43.64 | -17.27 |
| Saya | no | 100.00 | 82.73 | -17.27 |
| Mandi | no | 71.82 | 55.45 | -16.36 |
| Belajar | no | 97.27 | 82.73 | -14.55 |
| Tidur | no | 82.73 | 73.64 | -9.09 |
| Kapan | yes | 71.82 | 62.73 | -9.09 |
| Apa Kabar | yes | 90.00 | 81.82 | -8.18 |
| Kamu | no | 72.73 | 64.55 | -8.18 |
| Dimana | yes | 80.00 | 73.64 | -6.36 |
| Duduk | no | 70.00 | 63.64 | -6.36 |
| Siapa | yes | 84.55 | 78.18 | -6.36 |
| Selamat Malam | no | 78.18 | 74.55 | -3.64 |
| Sedih | yes | 91.82 | 89.09 | -2.73 |
| Berapa | yes | 67.27 | 65.45 | -1.82 |
| Kemana | yes | 75.45 | 73.64 | -1.82 |
| Bingung | yes | 81.82 | 80.91 | -0.91 |
| Marah | yes | 84.55 | 83.64 | -0.91 |
| Baik | yes | 82.73 | 82.73 | +0.00 |
| Membaca | no | 36.36 | 36.36 | +0.00 |
| Terima Kasih | yes | 100.00 | 100.00 | +0.00 |
| Makan | no | 93.64 | 94.55 | +0.91 |
| Kami | no | 92.73 | 94.55 | +1.82 |
| Sabar | yes | 97.27 | 99.09 | +1.82 |
| Selamat Pagi | no | 70.00 | 71.82 | +1.82 |
| Dia | no | 48.18 | 50.91 | +2.73 |
| Minum | no | 87.27 | 90.00 | +2.73 |
| Selamat Siang | no | 79.09 | 82.73 | +3.64 |
| Pendek | yes | 67.27 | 72.73 | +5.45 |
| Bagaimana | yes | 80.91 | 87.27 | +6.36 |
| Menulis | no | 66.36 | 72.73 | +6.36 |
| Berdiri | no | 53.64 | 60.91 | +7.27 |
| Kita | no | 70.91 | 78.18 | +7.27 |
| Senang | yes | 20.91 | 29.09 | +8.18 |
| Ramah | yes | 74.55 | 83.64 | +9.09 |
| Melihat | yes | 58.18 | 67.27 | +9.09 |
| Apa | yes | 43.64 | 53.64 | +10.00 |
| Halo | yes | 72.73 | 88.18 | +15.45 |
| Kalian | no | 72.73 | 90.00 | +17.27 |

- NMS-focused (20 classes): mean +0.50 pp, 8 better with D, 10 worse, 2 unchanged.
- standard-manual (20 classes): mean -3.14 pp, 10 better with D, 9 worse, 1 unchanged.

## A6a. Signer C (weakest fold, ABC_postural)

Classes where Signer C falls furthest below the other three folds:

| class | Signer C % | other folds mean % | gap (pp) |
|---|---|---|---|
| Bingung | 0.00 | 100.00 | -100.0 |
| Kita | 0.00 | 90.38 | -90.4 |
| Kemana | 0.00 | 90.33 | -90.3 |
| Ramah | 0.00 | 87.00 | -87.0 |
| Duduk | 0.00 | 82.67 | -82.7 |
| Kalian | 5.00 | 81.88 | -76.9 |
| Menulis | 0.00 | 76.63 | -76.6 |
| Baik | 20.00 | 95.15 | -75.2 |
| Mereka | 0.00 | 70.75 | -70.7 |
| Mandi | 20.00 | 88.37 | -68.4 |

16 classes are below 50% for Signer C, 9 of them at 0%.

Most frequent Signer C confusions (of 20 sequences per class):

| true | predicted | count |
|---|---|---|
| Bingung | Apa Kabar | 20.0 |
| Menulis | Sabar | 20.0 |
| Mereka | Sabar | 20.0 |
| Kalian | Dimana | 19.0 |
| Senang | Bagaimana | 19.0 |
| Kita | Kapan | 18.0 |
| Membaca | Berapa | 17.0 |
| Ramah | Tinggi | 17.0 |
| Baik | Senang | 16.0 |
| Mandi | Tinggi | 16.0 |

Tracking quality and motion per signer (percent of frames detected):

| signer | left hand | right hand | no hand | pose | face | hand motion / frame |
|---|---|---|---|---|---|---|
| A | 14.06 | 47.39 | 50.02 | 100.00 | 99.88 | 0.1913 |
| B | 75.45 | 28.03 | 19.30 | 100.00 | 99.72 | 0.1744 |
| C | 21.33 | 60.68 | 37.02 | 100.00 | 99.99 | 0.2696 |
| D | 23.41 | 64.75 | 32.14 | 100.00 | 100.00 | 0.2663 |

Hand motion is the mean landmark displacement between consecutive frames, in
shoulder-width units, over frames where that hand is tracked in both.

Within Signer C: sequences classified correctly had a hand in 62.22% of frames,
misclassified ones in 64.17% (n = 487 correct, 313 wrong).

Pose not detected in 0 of 132000 frames. (An undetected pose frame would turn into a
random unit vector in augmented copies, so this count must stay 0 for B10.)
