# Handover: Person 1 results for rows A1, A10b, A4, A5, A6a, A6b/B6, A7b, A9, A10a, B5, B8, B10, X4, X5

All numbers are in `report.md` next to this file. `revision_analysis.py` writes it from saved results. It does not train anything.

Data: `dataset.npz` was rebuilt from the same `features` folder that is on the team Google Drive (same 4,628 files in all 40 classes). It reproduces the labels of all 16 paper folds exactly.

Status: A1, A10b, A6a, the A6b/B6 table, the A7b probe, the A9 check, B8, B10, X4 and X5 are final. A4 and A5 come from the single paper run for now. The A6b balanced rerun, the A9 controls, A10a, the A7b t-SNE and B5 wait for Job 2 (last section). `report.md` already has their sections, marked "not run yet". When the seed runs finish (`phase2_seeds.json`), re-run `python revision_analysis.py` in `training/`. The same tables then show mean ± SD over 5 runs: the paper run plus 4 new seeds.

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

## A6b / B6 (Person 3, rows A6b and Reviewer B 6): the signer x class table

- The full table (recorded and final count per class and signer) is in `report.md`. `b6_class_signer.csv` also has the count after de-duplication. `b6_dropped.csv` lists every dropped file and why.
- Recorded: 4,628 files. A 977, B 813, C 811, D 2,020, plus 7 files whose names fit no signer (dropped).
- 55 near-duplicates removed (Windows "(1)" copies, always the same signer). Balancing to 110 per class then dropped 166 sequences, all from signer D.
- In the dataset: A 966, B 800, C 800, D 1,834 = 4,400.
- Signer D supplies 53.4% of the training sequences when A is held out, 50.9% when B or C is held out, and 0% when D is held out.
- The balanced rerun (D cut to 20 per class) is in Job 2. No number yet. When signer D is cut, the training sets become 2,400 sequences (fold A) and 2,566 (folds B and C). Fold D does not change, because D is not in its training set.

## A7b (Person 3, row 7b): signer-ID probe

| block alone | frame-level | sequence-level |
|---|---|---|
| A hands (126 dims) | 65.57% | 95.45% |
| D facial ratios (4 dims) | 65.42% | 90.45% |
| majority class | 41.67% | 41.67% |

- Same probe as the separability gate in `prepare_features` (logistic regression, split by sequence). Sequence-level uses the mean and SD of each feature over the 30 frames.
- Plain reading: the 4 facial ratios identify the signer about as well as the 126 hand coordinates.
- Blocks B and C alone are in `report.md` too. The t-SNE comes from Job 2. It embeds all 4,400 sequences (all four signers), so it can be coloured by signer and by class.

## A9 (row 9): Block A vs the 447 set

- Confirmed: Block A is exactly the hand columns of the 447 set, bit for bit. The "Confirm before sending" sentence can stay.
- Caution: the 41.3% baseline came from the Round 1 code, which trained a GRU 32 -> 256 with other augmentation and balancing. So "A arm vs 41.3%" mixes the feature change with the training-code change. The three controls run in Job 2, in the Round 2 code, so they avoid that problem.
- Job 2 also trains the full 447 set in the Round 2 code. That splits the 41.3% -> ABC gain into a code part (447 in the old code vs the new code) and a feature part (447 vs ABC, both in the new code).
- Control (ii) is hands + nose, elbows and wrists as raw coordinates (141 dims). It carries the same arm points as AB, but as coordinates instead of directions.
- Control (iii): PCA to 142 keeps 99.9986% to 99.9988% of the variance of the training signers' frames (measured on all 4 folds). 90% needs only 7 components. So (iii) removes dimensions but almost no information.

## B10 (Reviewer B 10): appendix facts

All of it is in `report.md`: the 74 face landmark ids, the formulas for Blocks B, C, D, the missing-landmark rules and the order of steps. Two corrections to the letter:
- Block B has upper-arm **and forearm** unit vectors (4 x 3 = 12 values) plus the shoulder tilt. The letter mentions upper arms only.
- In augmented training copies, a missing (zero) block does not stay zero: noise with SD 0.004 is added to it.

## X4 and X5: Figs. 5 and 6

- Fig. 5: `ablation_bisindo_D_v2.png` (and `.pdf`) in `training/`. Same look as the published figure, y-axis from 0, the "+7.63 pp" label removed.
- Numbers for the text (held-out signer D): A 74.97% -> AB 71.76% is **-3.22 pp** (59 sequences of 1,834). AB -> ABC is +10.85 pp. ABC -> ABCD is -0.05 pp (1 sequence).
- Fig. 6: `phase2_confusion_v2.png` (and `.pdf`) in `training/`, title "Confusion Matrix: ABC configuration". Nothing else changed.

## B8 (Reviewer B 8): recording sessions

Signer letters here are the code's and the paper's (set by filename): A = `21.npy`, B = `ApaKabar-0041.npy`, C = `Apa Kabar_001.npy`, D = `BISINDO_...`.

- **Signer A (verified from the original videos):** one session. All 40 words were filmed on 8 April 2026 between 11:36 and 14:38 (UTC+7), one continuous video per word (39 to 133 s, 1280x720, 60 fps). The takes of each word were signed in a row and cut out later (11 to 12 April, Saya re-cut on 7 May). Each clip's position in its source video follows its take number. The MP4 creation times give the dates. The originals are in Person 1's copy of `bisindo_project/raw`.
- **The other two non-native signers (reported by them):** each recorded everything on one day, starting and stopping the camera for each take. One session each.
- **Signer D:** one native signer, from a Kaggle dataset. Its session structure is whatever that dataset documents.
- A session-disjoint split is impossible for A, B and C, because each has only one session. Use the letter's fallback text and describe the sessions as above. Add that takes of a word were recorded one after another, so the 80/10/10 split puts neighbouring takes of the same word and signer in both training and test. The 98.64% is an upper bound for seen-signer accuracy.
- The LOSO results are already session-disjoint by construction. Each session belongs to one signer, so holding out a signer holds out all of that signer's sessions. The reviewer's worry (neighbouring takes in both training and test) can only happen in the 80/10/10 split behind 98.64%, not in LOSO. Say this in the B8 reply.
- Two clauses in the letter point to a session split that does not exist and must be reworded. A6e: the last sentence ("A session-disjoint version of this split is reported in response to Reviewer B, comment 8"). B7: the clause "and a session-disjoint split is now reported as well (see comment 8)". Point them to the B8 reply instead. Everything else in A6e, A7c and B7 stays as written.
- Side fact: 7 of Signer A's uncut videos also sit in the data folders. They are the 7 "unclassifiable" files that `prepare_features` drops, so they do not affect any result.

## Other code facts the writers need

- `train_final.ipynb` (the 98.64% model) does not use the same augmentation as `run_ablation.ipynb`, although its comment says "identical". Time stretch is ±10% vs ±15%. Rotation is ±5° vs ±6°. Hand scale is ±5% vs ±10%. Noise SD is 0.005 vs 0.004. Early stopping watches val_accuracy vs val_loss. Methods must describe each, or we align them and retrain.
- Row 10 order: the code normalizes (at extraction), then derives the compact features, then augments inside each fold. The letter says "normalize → augment → derive", which is wrong.

## For Person 2 or 3, whoever has the stronger computer: the seed runs (row 8, feeds A5 and A4)

1. Get the latest `training/` folder and put `dataset.npz` in it. It is not in git (36 MB). Use the copy Person 1 sends you, or rebuild it with `compact_features.ipynb` and then `prepare_features.ipynb`.
2. Optional smoke test: set `TOY_MODE = True` in cell 1. Run cells 0 to 4, then the last cell. It finishes in minutes. Delete `phase2_seeds_toy.json`, then set `TOY_MODE = False` again.
3. Run cells 0 to 4, then the last cell ("9 -- Seed repetitions"). "Run All" also works, because the earlier sections skip work that is already saved.
4. It trains 64 runs of about 5 minutes each (roughly 5 hours). The 16 paper runs are reused from `phase2_results.json`, so they are not trained again. You can stop it at any time. A re-run continues where it stopped.
5. Send back `training/phase2_seeds.json`.

## For Person 2 or 3: Job 2 (A6b, A9, A10a, A7b, B5)

Job 2 is one script, `training/revision_job2.py`. It does not need Job 1, and Job 1 does not need it. On the same computer, run them one after the other, not at the same time.

1. Get the latest `training/` folder and put `dataset.npz` in it (the same file as for Job 1).
2. Put the raw `features` folder from the team Drive (the `(30, 447)` .npy files, one subfolder per word) at `training/features` or next to `training/`. Only the A9 runs need it.
3. Smoke test: in `training/`, run `python revision_job2.py --toy`. It uses a tiny model and 1 epoch, and takes about 10 to 20 minutes. Then delete `job2_results_toy.json` and the `job2_embeddings_toy` folder.
4. The real job: `python revision_job2.py`. In Jupyter, `%run revision_job2.py` also works. It trains 84 runs, about 6.5 hours. It needs about 3 GB of free RAM for the A9 runs.
5. You can stop it at any time. Run the same command again to continue where it stopped. The order is A9, A6b, A10a, A7b, B5, so the earlier rows finish first.
6. Send back `training/job2_results.json` and the `training/job2_embeddings` folder (about 10 MB).

Person 1 then runs `revision_analysis.py` and `revision_figures.py`. The new tables go into `report.md`, and the t-SNE plots are `a7b_tsne_<signer>.png`.

What the writers need to know about Job 2:
- Each Job 2 setting is one run with seed 42 (the validation split, the augmentation and the weights). The A7b runs are plain ABC and ABCD runs with the same seed. So they are the same-seed comparison for A6b and A10a. The seed runs of Job 1 show how much one run can vary.
- The A9 runs (the full 447 set and the three controls) augment the raw coordinates in the same way as the compact arms: time stretch, rotation, hand scale, noise and mirroring. Face Shift is left out, because it only exists for the Block D ratios.
- A6b and B5 always test on every sequence of the held-out signer.
- A10a uses the same augmentation draws as the A7b ABC run. Only the left-right flip is off.
- B5: for each held-out signer, the inner loop picks the arm with the best mean accuracy over the other three signers. The chosen arm is then scored with the paper run on the held-out signer.
