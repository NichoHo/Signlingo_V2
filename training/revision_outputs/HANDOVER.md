# Handover: Person 1 results for rows A1, A10b, A4, A5, A6a

All numbers are in `report.md` next to this file. `revision_analysis.py` writes it from saved results. It does not train anything.

Data: `dataset.npz` was rebuilt from the same `features` folder that is on the team Google Drive (same 4,628 files in all 40 classes). It reproduces the labels of all 16 paper folds exactly.

Status: A1, A10b and A6a are final. A4 and A5 come from the single paper run for now. When the seed runs finish (`phase2_seeds.json`), re-run `python revision_analysis.py` in `training/`. The same tables then show mean ± SD over 5 runs: the paper run plus 4 new seeds.

## A1 (Person 2, row 1)

- Confirmed: Block D is computed for every frame. A sequence holds 30 values for each ratio.
- The ratios move inside a sequence. The frame-to-frame SD is 0.6 to 1.1 times the SD between sequences.
- Correction: Block D has **no eye ratio**. The 4 values are mouth aperture, mouth width, left eyebrow raise and right eyebrow raise. The kept face landmarks have no eyelid points. The letter says "mouth, eye and eyebrow" in rows 1 and 6c. Drop "eye" there and in Section III-B.

## A10b (row 10b)

- Face Shift adds a random offset to each of the 4 ratio **values**. It does not move landmarks.
- Each ratio gets its own offset, drawn uniformly from −0.07 to +0.07. The offset is the same in all 30 frames of the augmented copy.
- So Face Shift does change Block D. No fix and no rerun are needed.
- Neither reply version in the letter fits, because both talk about landmark shifts. The reply needs a third version: "offsets are added directly to the four ratio values, drawn independently per ratio and held constant within a sequence."
- 1 in 3 training copies is the un-augmented original, so it has no shift.

## A5 (Person 3, row 5)

Single run, ABCD minus ABC per held-out fold:

| fold | ABCD − ABC | 95% CI | McNemar p |
|---|---|---|---|
| A | −5.07 pp | −7.87 to −2.28 | < 0.001 |
| B | −0.25 pp | −3.12 to +2.62 | 0.93 |
| C | −0.75 pp | −3.50 to +2.00 | 0.66 |
| D (native) | −0.05 pp | −1.58 to +1.47 | 1.00 |

- The reviewer's arithmetic holds: the three non-native folds total −6.07 pp and the native fold −0.05 pp.
- But the decline is **not spread over the non-native folds**. Fold A alone carries 83% of it. Only fold A is significant. The CIs for B, C and D include zero.
- Averaging: macro mean (each fold 0.25) is ABC 71.67% and ABCD 70.13%. The sequence-weighted mean is ABC 74.20% and ABCD 72.89%.
- Resting eyebrow-raise level differs a lot by signer: D is 0.42 to 0.44 and C is 0.71 to 0.74 (A1 table in `report.md`).

## A4 (Person 3, row 4, ratings test on hold)

- `a4_per_class.csv` has, for each class, the ABC and ABCD accuracy, the difference, and the difference per held-out signer. Join it with the ratings on the `class` column.
- In the single run, NMS-focused classes average +0.50 pp with Block D. Standard-manual classes average −3.14 pp.
- Caution: in one run, the large per-class swings come from a whole class flipping in a single fold. Examples: Selamat Sore −95 pp and Mereka −100 pp, both only in fold B. Correlate with the ratings only after the seed runs.

## A6a (Person 3, row 6a)

- Signer C's low accuracy is **class-specific, not tracking**.
- 16 of 40 classes are below 50% for Signer C, and 9 are at 0%. For 12 of these 16, the other three folds average 70% or more. The other 4 (Senang, Berdiri, Membaca, Melihat) are hard for every signer.
- The errors are systematic. Each failing class maps to one wrong class: Bingung → Apa Kabar (20 of 20), Menulis → Sabar (20/20), Mereka → Sabar (20/20), Kalian → Dimana (19/20), Senang → Bagaimana (19/20).
- Tracking is not worse for C. A hand is visible in 63% of C's frames, against 50% (A), 81% (B) and 68% (D). Pose is tracked in 100% of frames and face in 99.7% or more for every signer.
- Inside fold C, the correct and the wrong sequences have similar hand visibility (62% vs 64%).
- C's hand motion per frame (0.27) is the same as D's and larger than A's (0.19) and B's (0.17).
- Likely cause: Signer C uses a different form for these words (a regional or lexical variant), or those folders have a labelling problem. To decide which, someone should watch a few Signer C videos of Bingung, Menulis, Mereka and Kita next to the other signers' versions. This needs the raw videos.
- Side note for row 10a (mirroring): Signer B's left-hand slot is filled in 75% of frames and the right in 28%. The other signers show the opposite. B probably signs with the left hand dominant.

## Other code facts the writers need

- `train_final.ipynb` (the 98.64% model) does not use the same augmentation as `run_ablation.ipynb`, although its comment says "identical". Time stretch is ±10% vs ±15%. Rotation is ±5° vs ±6°. Hand scale is ±5% vs ±10%. Noise SD is 0.005 vs 0.004. Early stopping watches val_accuracy vs val_loss. Methods must describe each, or we align them and retrain.
- Row 10 order: the code normalizes (at extraction), then derives the compact features, then augments inside each fold. The letter says "normalize → augment → derive", which is wrong.

## For Person 2 or 3, whoever has the stronger computer: the seed runs (row 8, feeds A5 and A4)

1. Get the latest `training/` folder and put `dataset.npz` in it. It is not in git (36 MB). Use the copy Person 1 sends you, or rebuild it with `compact_features.ipynb` and then `prepare_features.ipynb`.
2. Optional smoke test: set `TOY_MODE = True` in cell 1. Run cells 0 to 4, then the last cell. It finishes in minutes. Delete `phase2_seeds_toy.json`, then set `TOY_MODE = False` again.
3. Run cells 0 to 4, then the last cell ("9 -- Seed repetitions"). "Run All" also works, because the earlier sections skip work that is already saved.
4. It trains 64 runs of about 5 minutes each (roughly 5 hours). The 16 paper runs are reused from `phase2_results.json`, so they are not trained again. You can stop it at any time. A re-run continues where it stopped.
5. Send back `training/phase2_seeds.json`.
