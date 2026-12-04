# JOIV revision: Person 1 results (A1, A10b, A4, A5, A6a, A6b/B6, A7b, A9, A10a, B5, B10, X4)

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

## A6b / B6. Sequences per class and signer, before and after balancing

Re-running compact_features and prepare_features on ..\features reproduces dataset.npz
exactly (same 4400 files, same features). Full per-stage table: b6_class_signer.csv.
Every dropped file with its reason: b6_dropped.csv.

| signer | files recorded | near-duplicates removed | dropped by balancing | in dataset |
|---|---|---|---|---|
| A | 977 | 11 | 0 | 966 |
| B | 813 | 13 | 0 | 800 |
| C | 811 | 11 | 0 | 800 |
| D (native) | 2020 | 20 | 166 | 1834 |
| unclassifiable filename | 7 | | | 0 |
| total | 4628 | 55 | 166 | 4400 |

Unclassifiable files (dropped before de-duplication): Apa Kabar/apa kabar.npy, Marah/marah-15fps.npy, Selamat Malam/selamat malam.npy, Selamat Pagi/selamat pagi.npy, Selamat Siang/selamat siang.npy, Selamat Sore/selamat sore.npy, Terima Kasih/terima kasih.npy.
Balancing fills each class round-robin over the signers up to 110, so it only
removes sequences from classes that had more than 110 after de-duplication.

Per class, recorded -> in dataset (after de-duplication and balancing):

| class | A | B | C | D | total |
|---|---|---|---|---|---|
| Apa | 26 -> 26 | 20 -> 20 | 20 -> 20 | 50 -> 44 | 116 -> 110 |
| Apa Kabar | 25 -> 25 | 20 -> 20 | 20 -> 20 | 50 -> 45 | 115 -> 110 |
| Bagaimana | 26 -> 26 | 20 -> 20 | 20 -> 20 | 50 -> 44 | 116 -> 110 |
| Baik | 22 -> 22 | 20 -> 20 | 20 -> 20 | 50 -> 48 | 112 -> 110 |
| Belajar | 25 -> 25 | 20 -> 20 | 20 -> 20 | 50 -> 45 | 115 -> 110 |
| Berapa | 31 -> 27 | 22 -> 20 | 20 -> 20 | 59 -> 43 | 132 -> 110 |
| Berdiri | 29 -> 29 | 20 -> 20 | 20 -> 20 | 50 -> 41 | 119 -> 110 |
| Bingung | 22 -> 22 | 20 -> 20 | 20 -> 20 | 50 -> 48 | 112 -> 110 |
| Dia | 25 -> 25 | 20 -> 20 | 20 -> 20 | 50 -> 45 | 115 -> 110 |
| Dimana | 24 -> 24 | 20 -> 20 | 20 -> 20 | 50 -> 46 | 114 -> 110 |
| Duduk | 25 -> 25 | 20 -> 20 | 20 -> 20 | 50 -> 45 | 115 -> 110 |
| Halo | 25 -> 25 | 20 -> 20 | 20 -> 20 | 50 -> 45 | 115 -> 110 |
| Kalian | 23 -> 23 | 20 -> 20 | 20 -> 20 | 50 -> 47 | 113 -> 110 |
| Kami | 24 -> 24 | 20 -> 20 | 20 -> 20 | 50 -> 46 | 114 -> 110 |
| Kamu | 22 -> 22 | 20 -> 20 | 20 -> 20 | 50 -> 48 | 112 -> 110 |
| Kapan | 23 -> 23 | 20 -> 20 | 20 -> 20 | 50 -> 47 | 113 -> 110 |
| Kemana | 25 -> 25 | 20 -> 20 | 20 -> 20 | 50 -> 45 | 115 -> 110 |
| Kita | 26 -> 26 | 20 -> 20 | 20 -> 20 | 50 -> 44 | 116 -> 110 |
| Makan | 24 -> 24 | 20 -> 20 | 20 -> 20 | 50 -> 46 | 114 -> 110 |
| Mandi | 27 -> 27 | 20 -> 20 | 20 -> 20 | 50 -> 43 | 117 -> 110 |
| Marah | 29 -> 27 | 28 -> 20 | 28 -> 20 | 61 -> 43 | 146 -> 110 |
| Melihat | 29 -> 24 | 23 -> 20 | 23 -> 20 | 50 -> 46 | 125 -> 110 |
| Membaca | 27 -> 27 | 20 -> 20 | 20 -> 20 | 50 -> 43 | 117 -> 110 |
| Menulis | 23 -> 23 | 20 -> 20 | 20 -> 20 | 50 -> 47 | 113 -> 110 |
| Mereka | 21 -> 21 | 20 -> 20 | 20 -> 20 | 50 -> 49 | 111 -> 110 |
| Minum | 23 -> 23 | 20 -> 20 | 20 -> 20 | 50 -> 47 | 113 -> 110 |
| Pendek | 22 -> 22 | 20 -> 20 | 20 -> 20 | 50 -> 48 | 112 -> 110 |
| Ramah | 25 -> 25 | 20 -> 20 | 20 -> 20 | 50 -> 45 | 115 -> 110 |
| Sabar | 24 -> 24 | 20 -> 20 | 20 -> 20 | 50 -> 46 | 114 -> 110 |
| Saya | 24 -> 24 | 20 -> 20 | 20 -> 20 | 50 -> 46 | 114 -> 110 |
| Sedih | 22 -> 22 | 20 -> 20 | 20 -> 20 | 50 -> 48 | 112 -> 110 |
| Selamat Malam | 26 -> 26 | 20 -> 20 | 20 -> 20 | 50 -> 44 | 116 -> 110 |
| Selamat Pagi | 23 -> 23 | 20 -> 20 | 20 -> 20 | 50 -> 47 | 113 -> 110 |
| Selamat Siang | 25 -> 25 | 20 -> 20 | 20 -> 20 | 50 -> 45 | 115 -> 110 |
| Selamat Sore | 24 -> 24 | 20 -> 20 | 20 -> 20 | 50 -> 46 | 114 -> 110 |
| Senang | 24 -> 24 | 20 -> 20 | 20 -> 20 | 50 -> 46 | 114 -> 110 |
| Siapa | 20 -> 20 | 20 -> 20 | 20 -> 20 | 50 -> 50 | 110 -> 110 |
| Terima Kasih | 21 -> 21 | 20 -> 20 | 20 -> 20 | 50 -> 49 | 111 -> 110 |
| Tidur | 20 -> 20 | 20 -> 20 | 20 -> 20 | 50 -> 50 | 110 -> 110 |
| Tinggi | 26 -> 26 | 20 -> 20 | 20 -> 20 | 50 -> 44 | 116 -> 110 |

Native signer's share of the training signers in each LOSO fold (before the
validation split):

| held-out signer | training sequences | from native signer D |
|---|---|---|
| A | 3434 | 53.41% |
| B | 3600 | 50.94% |
| C | 3600 | 50.94% |
| D | 2566 | 0.00% |

## A9. Block A vs the hands of the 447-dimensional set

- Block A equals columns 321:447 (both hands) of the raw 447 set in all 4400 sequences: yes, bit for bit.
- So the A arm (68.66% macro LOSO) trains on exactly the 447 set's hand coordinates.
- Caution for the letter: the 41.3% baseline came from the Round 1 code
  (archive/round1/results/loso_results.json), which trained a GRU 32 -> 256 with other
  augmentation and balancing. A vs 41.3% mixes the feature change with the harness
  change. Control (i) runs in the Round 2 harness and avoids that.

## A7b. Signer-identification probe, one block alone

Predict the signer (4 classes) from one block. Same probe as the prepare_features
separability gate: split by sequence 70/30 stratified by signer, every 3rd frame,
frames pooled, standardized, logistic regression. It reproduces the gate's stored
numbers within 0.5 pp: A_hands 65.57% here vs 65.49% stored, ABCD 94.96% vs 94.95% (the small gap
is the scikit-learn version).
The sequence-level column describes each sequence by the mean and SD of every
feature over its 30 frames. That removes the per-frame handicap of block A, whose
values are zero in frames where a hand is not detected.

| block alone | dims | frame-level accuracy % | sequence-level accuracy % |
|---|---|---|---|
| A hands | 126 | 65.57 | 95.45 |
| B articulator pose | 13 | 82.18 | 97.58 |
| C head posture | 3 | 72.09 | 81.52 |
| D facial ratios | 4 | 65.42 | 90.45 |
| majority class (signer D) | | 41.67 | 41.67 |

## B10. Facts for the reproducibility appendix

Order in the code: extraction (shoulder normalization, 30 frames) -> compact_features
(derive blocks B, C, D) -> prepare_features (de-duplicate, balance) -> run_ablation,
inside each fold: validation split, then augmentation and mirroring of the training
part only. The letter's "normalize -> augment -> derive" is wrong.

Extraction, read from archive/round1/code/extraction.py. Person 1 diffed it against the
canonical bisindo_project/extraction.py: same logic, only class-folder names, whitespace
and a final call to derive the compact features differ.
- Per frame, c = midpoint of pose 11 and 12 and s = 3D distance between them, from
  the raw MediaPipe output. Every pose, face and hand landmark becomes (v - c) / s,
  in x, y and z.
- An undetected block is stored as zeros: pose 99, face 222, each hand 63 values.
  (If pose were missing, c = 0 and s = 1. That never happens in this data.)
- 30 frames per video, sampled at evenly spaced frame indices over the whole video.
  A video with fewer than 30 frames is padded by repeating its last frame.
- Measured on the 4400 raw sequences: max | |p11 - p12| - 1 | = 2.2e-16 and max |p11 + p12| =
  0.0e+00, so the shoulders sit at +/-0.5 of a unit vector as described.
- Sequences ending in repeated identical frames (padding): 7 of 4400, median 3
  repeated frames among those.

The 74 face-mesh landmarks (stored in ascending id order):
- lips (38): 0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 415
- eyebrows (16): 46, 52, 53, 55, 65, 70, 105, 107, 276, 282, 283, 285, 295, 300, 334, 336
- cheek, first side (10): 50, 118, 123, 137, 205, 206, 207, 212, 214, 216
- cheek, second side (10): 280, 347, 352, 366, 425, 426, 427, 432, 434, 436
Only 20 of them are used by any derived feature (lips 13, 14, 61, 291 and the 16
eyebrow points). The cheeks only enter the raw 447 set.

Formulas (derive_frame in compact_features). p_k = pose landmark k, f_k = face-mesh
landmark k, all shoulder-normalized. |.|_2D uses x and y only.
- Block A (126): left hand 21 x (x, y, z), then right hand, copied from the 447 set.
- Block B (13): u(a, b) = (p_b - p_a) / |p_b - p_a| in 3D for (11, 13) left upper arm,
  (13, 15) left forearm, (12, 14) right upper arm, (14, 16) right forearm = 12 values.
  Shoulder tilt = atan2(y11 - y12, x11 - x12). The letter says "upper-arm unit vectors
  and shoulder-tilt angle": the forearm vectors are missing there.
- Block C (3): io = |p2 - p5|_2D (pose eyes). Roll = atan2(y2 - y5, x2 - x5).
  Yaw = (x0 - (x7 + x8) / 2) / |p7 - p8|_2D. Pitch = (y0 - (y2 + y5) / 2) / io.
- Block D (4): mouth aperture = |y(f14) - y(f13)| / io. Mouth width = |f291 - f61|_2D / io.
  Brow raise L = (y2 - mean y of f276, 282, 283, 285, 295, 300, 334, 336) / io.
  Brow raise R = (y5 - mean y of f46, 52, 53, 55, 65, 70, 105, 107) / io.

Missing landmarks:
- Undetected pose: B, C and D are all 0. io below 1e-6: C and D are 0. Ear distance
  below 1e-6: yaw is 0. Undetected face: D is 0. A limb of length below 1e-6: its unit
  vector is 0. Undetected hand: its 63 values stay 0. No division by zero can occur.
- Measured in dataset.npz: 0 non-finite values. Frames with a zero block, of 132000:
  pose 0, face 105, left hand 91820, right hand 61350.
- In augmented training copies, zero-filled values do not stay zero: Gaussian noise
  is added to every value. Measured on a sequence with no left hand at all, the
  augmented left-hand values have SD 0.0040 (NOISE_STD = 0.004). Rotation and scaling
  keep zeros at zero. Time resampling interpolates between neighbouring frames, so
  at the edge of a detection gap a hand is blended toward zero. Face Shift adds its
  offset to block D even in the rare frames without a face.

## X4. Fig. 5 numbers (held-out signer D, paper run)

| arm | correct of 1834 | accuracy % | change vs previous arm |
|---|---|---|---|
| A_hands | 1375 | 74.97 |  |
| AB_artic | 1316 | 71.76 | -3.22 pp (-59 of 1834) |
| ABC_postural | 1515 | 82.61 | +10.85 pp (+199 of 1834) |
| ABCD_facial | 1514 | 82.55 | -0.05 pp (-1 of 1834) |

The step changes are computed from sequence counts, so A -> AB is -3.22 pp, not the
-3.21 pp you get by subtracting the rounded accuracies.
Redrawn figure with the y-axis from 0: ablation_bisindo_D_v2.png (revision_figures.py).

## A9. Controls for the 447 -> 142 comparison (Job 2)

Not run yet: needs job2_results.json from revision_job2.py.

## A6b. Native signer cut to 20 sequences per class (Job 2)

Not run yet: needs job2_results.json from revision_job2.py.

## A10a. ABC without mirroring (Job 2)

Not run yet: needs job2_results.json from revision_job2.py.

## A7b. Signer identity in the GRU embeddings (Job 2)

Not run yet: needs the job2_embeddings folder from revision_job2.py.

## B5. Nested LOSO (Job 2)

Not run yet: needs job2_results.json from revision_job2.py.

