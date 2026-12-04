# ============================================================
# JOIV revision, Person 1: A1, A10b, A4, A5, A6a, A6b/B6, A7b, A9, A10a, B5, B10, X4
# ============================================================
# Reads saved artifacts only. Nothing here trains a model. Run from training/:
#
#     python revision_analysis.py
#
# Inputs
#   dataset.npz          prepare_features output (same file run_ablation read)
#   phase2_results.json  run_ablation output, per-sequence predictions per fold
#   phase2_seeds.json    OPTIONAL, run_ablation section 9. When it exists, every
#                        table below is computed from the seed runs instead of
#                        the single paper run, with mean +/- SD across seeds.
#   run_ablation.ipynb   its augmentation cell is executed as-is for A10b
#   features/ or ../features   OPTIONAL, the raw (30, 447) tree. A6b/B6 and the
#                        A9 check need it; without it those two sections say
#                        "skipped". compact_features and prepare_features are
#                        re-run on it in memory (plots stubbed, nothing written
#                        outside revision_outputs/).
#   job2_results.json, job2_embeddings/   OPTIONAL, revision_job2.py. The Job 2
#                        sections (A9 controls, A6b balanced, A10a, A7b
#                        embeddings, B5 nested) say "not run yet" without them.
#
# Output: revision_outputs/report.md, a4_per_class.csv, b6_class_signer.csv,
#         b6_dropped.csv, a10a_per_class.csv (once Job 2 is back)
import contextlib
import csv
import io
import json
import os
import re
import tempfile
import warnings
from unittest import mock

import numpy as np
from scipy.stats import binomtest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)   # nanmean of empty rows
warnings.filterwarnings("ignore", category=ConvergenceWarning)  # A7b probe, same max_iter as prepare_features

OUT_DIR = "revision_outputs"
SEEDS_PATH = "phase2_seeds.json"
SIGNERS = ["Signer_A_numeric", "Signer_B_dash", "Signer_C_underscore", "Signer_D_bisindo"]
SHORT = {s: s.split("_")[1] for s in SIGNERS}                  # A, B, C, D
NATIVE = "Signer_D_bisindo"
ARMS = ["A_hands", "AB_artic", "ABC_postural", "ABCD_facial"]
D_NAMES = ["mouth_aperture", "mouth_width", "brow_raise_L", "brow_raise_R"]
N_BOOT = 10000
rng = np.random.default_rng(0)

d = np.load("dataset.npz", allow_pickle=True)
X, y, g = d["X"], d["y"].astype(int), d["groups"].astype(str)
classes = [str(c) for c in d["class_names"]]
nms = d["nms_mask"].astype(bool)
N = len(y)

report = []


def out(line=""):
    print(line)
    report.append(line)


def pct(v):
    return "%.2f" % (100 * v)


# ── Predictions: seed runs if present, else the single paper run ─────────────
p2 = json.load(open("phase2_results.json"))
if os.path.exists(SEEDS_PATH):
    runs = json.load(open(SEEDS_PATH))["runs"]                # arm -> signer -> seed -> row
    preds = {a: {s: [np.asarray(r["pred"]) for r in runs[a][s].values()]
                 for s in SIGNERS} for a in ARMS}
    source = "%s, %d runs per fold (paper run + new seeds)" % (SEEDS_PATH, len(preds[ARMS[0]][SIGNERS[0]]))
else:
    preds = {a: {s: [np.asarray(p2["arms"][a]["folds"][s]["pred"])] for s in SIGNERS}
             for a in ARMS}
    source = "phase2_results.json, single run (no seed repetitions yet)"

# The saved fold labels must equal dataset.npz's, or every table below is misaligned.
for a in ARMS:
    for s in SIGNERS:
        assert np.array_equal(np.asarray(p2["arms"][a]["folds"][s]["true"]), y[g == s]), \
            "dataset.npz does not match the run in phase2_results.json (%s, %s)" % (a, s)
        assert all(len(p) == (g == s).sum() for p in preds[a][s])

# Per-sequence correctness, averaged over seeds, aligned to dataset order.
corr = {a: np.zeros(N) for a in ARMS}
for a in ARMS:
    for s in SIGNERS:
        corr[a][g == s] = np.mean([p == y[g == s] for p in preds[a][s]], axis=0)

out("# JOIV revision: Person 1 results (A1, A10b, A4, A5, A6a, A6b/B6, A7b, A9, A10a, B5, B10, X4)")
out()
out("Source of predictions: %s." % source)
out("dataset.npz labels match all 16 saved folds exactly.")
out()

# ============================================================
# A1 -- Is Block D computed per frame?
# ============================================================
# derive() in compact_features applies derive_frame() to each of the 30 frames,
# so Block D is a (30, 4) series. This measures how much it actually moves.
Dblk = X[..., 142:146]
face_ok = Dblk.any(axis=-1)                                    # (N, 30)
Dm = np.where(face_ok[..., None], Dblk, np.nan)
within = np.nanmean(np.nanstd(Dm, axis=1), axis=0)             # frame-to-frame, per sequence
seq_mean = np.nanmean(Dm, axis=1)                              # (N, 4)
between = np.nanstd(seq_mean, axis=0)

out("## A1. Block D is computed per frame")
out()
out("Block D has 4 values per frame: %s. There is no eye ratio:" % ", ".join(D_NAMES))
out("the retained face landmarks have no eyelid contour (prepare_features, BLOCK_D_FEATURES).")
out("Face detected in %s%% of all frames." % pct(face_ok.mean()))
out()
out("| feature | mean SD across the 30 frames of a sequence | SD of sequence means | ratio |")
out("|---|---|---|---|")
for k, n in enumerate(D_NAMES):
    out("| %s | %.4f | %.4f | %.2f |" % (n, within[k], between[k], within[k] / between[k]))
out()
out("Resting level per signer (mean of sequence means). Large gaps here are what")
out("lets Block D identify the signer:")
out()
out("| signer | " + " | ".join(D_NAMES) + " |")
out("|---" * (len(D_NAMES) + 1) + "|")
for s in SIGNERS:
    m = np.nanmean(seq_mean[g == s], axis=0)
    out("| %s | " % SHORT[s] + " | ".join("%.3f" % v for v in m) + " |")
out()

# ============================================================
# A10b -- What does Face Shift actually change?
# ============================================================
# Executes the real augmentation cell from run_ablation.ipynb (including its own
# self-check), then runs augment_sequence twice with the same seed, once with the
# shift range zeroed. The shift is the only difference, so out_on - out_off is
# exactly what Face Shift adds.
nb = json.load(open("run_ablation.ipynb", encoding="utf8"))
aug_src = next("".join(c["source"]) for c in nb["cells"]
               if "def augment_sequence" in "".join(c["source"]))
ns = {"np": np, "X": X, "mirror": lambda a: a}
exec(aug_src, ns)
seq = X[np.flatnonzero(face_ok.all(axis=1))[0]]
on = ns["augment_sequence"](seq, np.random.default_rng(7))
shift_range = (ns["FACE_SHIFT_MIN"], ns["FACE_SHIFT_MAX"])
ns["FACE_SHIFT_MIN"] = ns["FACE_SHIFT_MAX"] = 0.0
off = ns["augment_sequence"](seq, np.random.default_rng(7))
delta = on - off

assert np.allclose(delta[:, :142], 0), "Face Shift touched a block other than D"
assert np.allclose(delta[:, 142:146], delta[0, 142:146], atol=1e-6), \
    "Face Shift offset is not constant across frames"

out("## A10b. Face Shift")
out()
out("Executed the augmentation cell of run_ablation.ipynb unchanged and compared one")
out("sequence augmented with and without the shift (same random seed).")
out()
out("- Blocks A, B, C: unchanged (max |diff| %.1e)." % np.abs(delta[:, :142]).max())
out("- Block D: each ratio gets its own offset, the same in all 30 frames: "
    + ", ".join("%s %+.4f" % (n, v) for n, v in zip(D_NAMES, delta[0, 142:146])) + ".")
out("- Offsets are drawn uniformly in [%.2f, %.2f], once per augmented copy." % shift_range)
out()
out("So the shift is added to the ratio VALUES, not to the face landmarks. It does change")
out("Block D. Neither reply version in the letter is right (both assume landmark shifts).")
out("The un-augmented original of every training sequence also stays in the pool,")
out("so 1 in AUG_FACTOR (= 3) training copies carries no shift.")
out()

# ============================================================
# A5 -- Per-fold ABC vs ABCD, with paired tests
# ============================================================
def paired(s, a1, a2):
    """a2 - a1 on the same held-out sequences of fold s."""
    t = y[g == s]
    diff = corr[a2][g == s] - corr[a1][g == s]
    idx = rng.integers(0, len(t), size=(N_BOOT, len(t)), dtype=np.int32)
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    mc = []
    for p1, p2_ in zip(preds[a1][s], preds[a2][s]):          # exact McNemar, per seed
        b = int(np.sum((p1 == t) & (p2_ != t)))
        c = int(np.sum((p1 != t) & (p2_ == t)))
        mc.append((b, c, binomtest(c, b + c, 0.5).pvalue if b + c else 1.0))
    return diff.mean(), lo, hi, mc


def seed_stats(a, s):
    v = [np.mean(p == y[g == s]) for p in preds[a][s]]
    return np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0


def acc_cell(a, s):
    """'71.23' for one run, '71.23 +/- 0.85' once there are seeds."""
    m, sd = seed_stats(a, s)
    return pct(m) + (" +/- %s" % pct(sd) if len(preds[a][s]) > 1 else "")


n_fold = {s: int((g == s).sum()) for s in SIGNERS}
w = np.array([n_fold[s] for s in SIGNERS]) / N

out("## A5. Per-fold ABC vs ABCD")
out()
out("| held-out signer | n | ABC % | ABCD % | ABCD - ABC (pp) | 95% bootstrap CI (pp) | McNemar b / c | p |")
out("|---|---|---|---|---|---|---|---|")
dsum = {}
for s in SIGNERS:
    dm, lo, hi, mc = paired(s, "ABC_postural", "ABCD_facial")
    dsum[s] = dm
    out("| %s%s | %d | %s | %s | %+.2f | %+.2f to %+.2f | %s | %s |"
        % (SHORT[s], " (native)" if s == NATIVE else "", n_fold[s],
           acc_cell("ABC_postural", s), acc_cell("ABCD_facial", s),
           100 * dm, 100 * lo, 100 * hi,
           ", ".join("%d / %d" % (b, c) for b, c, _ in mc),
           ", ".join("%.3f" % p for _, _, p in mc)))
macro = {a: np.mean([seed_stats(a, s)[0] for s in SIGNERS]) for a in ARMS}
micro = {a: np.sum([wi * seed_stats(a, s)[0] for wi, s in zip(w, SIGNERS)]) for a in ARMS}
out("| macro mean (each fold 0.25) | %d | %s | %s | %+.2f | | | |"
    % (N, pct(macro["ABC_postural"]), pct(macro["ABCD_facial"]),
       100 * (macro["ABCD_facial"] - macro["ABC_postural"])))
out("| sequence-weighted mean | %d | %s | %s | %+.2f | | | |"
    % (N, pct(micro["ABC_postural"]), pct(micro["ABCD_facial"]),
       100 * (micro["ABCD_facial"] - micro["ABC_postural"])))
out()
out("b = sequences ABC got right and ABCD got wrong, c = the reverse. p is the exact")
out("two-sided McNemar test. The CI resamples the held-out sequences of that fold.")
out()
total = sum(dsum.values())
non_native = sum(v for s, v in dsum.items() if s != NATIVE)
out("Where the ABCD decline sits (sum over folds = %+.2f pp):" % (100 * total))
for s in SIGNERS:
    out("- %s: %+.2f pp (%.0f%% of the total)" % (SHORT[s], 100 * dsum[s], 100 * dsum[s] / total))
out("- Three non-native folds together: %+.2f pp, native fold: %+.2f pp."
    % (100 * non_native, 100 * dsum[NATIVE]))
out()
out("All arms per fold (accuracy %):")
out()
out("| arm | " + " | ".join(SHORT[s] for s in SIGNERS) + " | macro mean | weighted mean |")
out("|---" * (len(SIGNERS) + 3) + "|")
for a in ARMS:
    out("| %s | " % a + " | ".join(acc_cell(a, s) for s in SIGNERS)
        + " | %s | %s |" % (pct(macro[a]), pct(micro[a])))
out()

# ============================================================
# A4 -- Per-class ABCD - ABC (the ratings test joins on this CSV later)
# ============================================================
rows = []
for ci, cname in enumerate(classes):
    m = y == ci
    r = {"class": cname, "nms_focused": bool(nms[ci]), "n": int(m.sum()),
         "acc_ABC": corr["ABC_postural"][m].mean(), "acc_ABCD": corr["ABCD_facial"][m].mean()}
    r["diff_pp"] = 100 * (r["acc_ABCD"] - r["acc_ABC"])
    for s in SIGNERS:
        ms = m & (g == s)
        r["diff_pp_" + SHORT[s]] = 100 * (corr["ABCD_facial"][ms].mean()
                                          - corr["ABC_postural"][ms].mean())
    rows.append(r)
rows.sort(key=lambda r: r["diff_pp"])

cols = list(rows[0])
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR, "a4_per_class.csv"), "w", encoding="utf8") as fh:
    fh.write(",".join(cols) + "\n")
    for r in rows:
        fh.write(",".join("%.4f" % r[c] if isinstance(r[c], float) else str(r[c])
                          for c in cols) + "\n")

out("## A4. Per-class ABCD - ABC")
out()
out("Pooled over the 4 held-out folds (110 sequences per class). Full table with the")
out("per-signer differences: revision_outputs/a4_per_class.csv. The ratings test")
out("(Spearman rho against the per-class NMS ratings) waits for Person 3's ratings.")
out()
out("| class | NMS-focused | ABC % | ABCD % | ABCD - ABC (pp) |")
out("|---|---|---|---|---|")
for r in rows:
    out("| %s | %s | %s | %s | %+.2f |" % (r["class"], "yes" if r["nms_focused"] else "no",
                                         pct(r["acc_ABC"]), pct(r["acc_ABCD"]), r["diff_pp"]))
out()
for label, sel in (("NMS-focused", True), ("standard-manual", False)):
    v = [r["diff_pp"] for r in rows if r["nms_focused"] == sel]
    out("- %s (%d classes): mean %+.2f pp, %d better with D, %d worse, %d unchanged."
        % (label, len(v), np.mean(v), sum(x > 0 for x in v), sum(x < 0 for x in v),
           sum(x == 0 for x in v)))
out()

# ============================================================
# A6a -- Why Signer C is the weakest fold
# ============================================================
C = "Signer_C_underscore"
arm = "ABC_postural"
others = [s for s in SIGNERS if s != C]

out("## A6a. Signer C (weakest fold, %s)" % arm)
out()
cls_c = [(classes[ci], corr[arm][(y == ci) & (g == C)].mean(),
          np.mean([corr[arm][(y == ci) & (g == s)].mean() for s in others]))
         for ci in range(len(classes))]
cls_c.sort(key=lambda r: r[1] - r[2])
out("Classes where Signer C falls furthest below the other three folds:")
out()
out("| class | Signer C % | other folds mean % | gap (pp) |")
out("|---|---|---|---|")
for cname, ac, ao in cls_c[:10]:
    out("| %s | %s | %s | %+.1f |" % (cname, pct(ac), pct(ao), 100 * (ac - ao)))
n_zero = sum(ac == 0 for _, ac, _ in cls_c)
n_below50 = sum(ac < 0.5 for _, ac, _ in cls_c)
out()
out("%d classes are below 50%% for Signer C, %d of them at 0%%." % (n_below50, n_zero))
out()

tc = y[g == C]
conf = {}
for p in preds[arm][C]:
    for t_, p_ in zip(tc, p):
        if t_ != p_:
            conf[(t_, p_)] = conf.get((t_, p_), 0) + 1 / len(preds[arm][C])
out("Most frequent Signer C confusions (of 20 sequences per class):")
out()
out("| true | predicted | count |")
out("|---|---|---|")
for (t_, p_), n in sorted(conf.items(), key=lambda kv: -kv[1])[:10]:
    out("| %s | %s | %.1f |" % (classes[t_], classes[p_], n))
out()

# Tracking quality, read off the compact vector: a block is all-zero exactly
# when MediaPipe did not detect it (compact_features stores zeros, never NaN).
lh, rh = X[..., 0:63].any(-1), X[..., 63:126].any(-1)
pose = X[..., 126:138].any(-1)
hand_xyz = X[..., 0:126].reshape(N, 30, 2, 21, 3)
both = np.stack([lh, rh], axis=-1)
step = np.linalg.norm(np.diff(hand_xyz, axis=1), axis=-1).mean(axis=-1)   # (N, 29, 2)
valid = both[:, 1:] & both[:, :-1]
motion = np.where(valid, step, np.nan)

out("Tracking quality and motion per signer (percent of frames detected):")
out()
out("| signer | left hand | right hand | no hand | pose | face | hand motion / frame |")
out("|---|---|---|---|---|---|---|")
for s in SIGNERS:
    m = g == s
    out("| %s | %s | %s | %s | %s | %s | %.4f |"
        % (SHORT[s], pct(lh[m].mean()), pct(rh[m].mean()), pct((~lh[m] & ~rh[m]).mean()),
           pct(pose[m].mean()), pct(face_ok[m].mean()), np.nanmean(motion[m])))
out()
out("Hand motion is the mean landmark displacement between consecutive frames, in")
out("shoulder-width units, over frames where that hand is tracked in both.")
out()

hand_rate = (lh | rh).mean(axis=1)
mc_ = g == C
right = corr[arm][mc_] >= 0.5
out("Within Signer C: sequences classified correctly had a hand in %s%% of frames,"
    % pct(hand_rate[mc_][right].mean()))
out("misclassified ones in %s%% (n = %d correct, %d wrong)."
    % (pct(hand_rate[mc_][~right].mean()), right.sum(), (~right).sum()))
out()
out("Pose not detected in %d of %d frames. (An undetected pose frame would turn into a"
    % ((~pose).sum(), pose.size))
out("random unit vector in augmented copies, so this count must stay 0 for B10.)")
out()


# ============================================================
# Shared: run the real notebook cells instead of copying their logic
# ============================================================
def nb_cell(path, marker):
    cells = json.load(open(path, encoding="utf8"))["cells"]
    return next("".join(c["source"]) for c in cells if marker in "".join(c["source"]))


cf = {"np": np, "os": os, "json": json}                   # compact_features namespace
with contextlib.redirect_stdout(io.StringIO()):
    for m in ("# 0 -- Config", "# 1 -- The derivation", "# 2 -- Self-check"):
        exec(nb_cell("compact_features.ipynb", m), cf)
RAW_DIR = next((p for p in ("features", os.path.join("..", "features")) if os.path.isdir(p)), None)
fnames = d["filenames"].astype(str)

# ============================================================
# A6b / B6 -- Sequences per class and signer, before and after balancing
# ============================================================
# Re-derives the compact features from the raw tree and runs prepare_features'
# load, de-duplicate and balance cells on them, in memory. Plotting is stubbed,
# so no saved figure is overwritten. The result must equal dataset.npz exactly,
# which proves these counts describe the dataset the paper trained on.
out("## A6b / B6. Sequences per class and signer, before and after balancing")
out()
if RAW_DIR is None:
    out("Skipped: needs the raw features/ tree (gitignored, on the team Drive).")
    out()
else:
    stub = mock.MagicMock()
    stub.subplots.side_effect = lambda *a, **k: (mock.MagicMock(), mock.MagicMock())
    pf = {"np": np, "os": os, "re": re, "plt": stub, "sns": stub,
          "NearestNeighbors": NearestNeighbors}
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        cf.update(SRC_DIR=RAW_DIR, DST_DIR=tmp, FORCE=True)
        exec(nb_cell("compact_features.ipynb", "# 3 -- Derive every sequence"), cf)
        exec(nb_cell("prepare_features.ipynb", "# 0 -- Config"), pf)
        pf["DATA_DIR"] = tmp
        exec(nb_cell("prepare_features.ipynb", "# 1 -- Load and assign signers"), pf)
        exec(nb_cell("prepare_features.ipynb", "# 2 -- De-duplicate"), pf)
        fn_dedup = pf["fn"].astype(str)
        dup_of = {str(pf["f_raw"][i]): str(pf["f_raw"][pf["find"](int(i))])
                  for i in np.flatnonzero(~pf["keep"])}
        exec(nb_cell("prepare_features.ipynb", "# 4 -- Balance"), pf)
    assert np.array_equal(pf["fn"].astype(str), fnames), \
        "re-running prepare_features on %s does not give dataset.npz's files" % RAW_DIR
    assert np.allclose(pf["X"], d["X"], atol=1e-6), "re-derived features differ from dataset.npz"

    signer_of = {c + "/" + f: pf["classify_signer"](f)
                 for c in sorted(os.listdir(RAW_DIR)) if os.path.isdir(os.path.join(RAW_DIR, c))
                 for f in os.listdir(os.path.join(RAW_DIR, c)) if f.endswith(".npy")}

    def count(files):
        m = np.zeros((len(classes), len(SIGNERS)), dtype=int)
        for f in files:
            if signer_of[f] in SIGNERS:
                m[classes.index(f.split("/")[0]), SIGNERS.index(signer_of[f])] += 1
        return m

    raw_m, dedup_m, final_m = count(signer_of), count(fn_dedup), count(fnames)
    assert np.array_equal(final_m, [[((y == ci) & (g == s)).sum() for s in SIGNERS]
                                    for ci in range(len(classes))])
    unk = sorted(f for f, s in signer_of.items() if s not in SIGNERS)
    balanced_out = sorted(set(fn_dedup) - set(fnames))

    with open(os.path.join(OUT_DIR, "b6_class_signer.csv"), "w", newline="", encoding="utf8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["class"] + ["%s_%s" % (SHORT[s], st) for s in SIGNERS
                                 for st in ("raw", "dedup", "final")]
                    + ["total_raw", "total_dedup", "total_final"])
        for ci, cname in enumerate(classes):
            wr.writerow([cname] + [m[ci, si] for si in range(len(SIGNERS))
                                   for m in (raw_m, dedup_m, final_m)]
                        + [raw_m[ci].sum(), dedup_m[ci].sum(), final_m[ci].sum()])
    with open(os.path.join(OUT_DIR, "b6_dropped.csv"), "w", newline="", encoding="utf8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["file", "signer", "reason", "duplicate_of"])
        for f in unk:
            wr.writerow([f, "unknown", "filename matches no signer convention", ""])
        for f in sorted(dup_of):
            wr.writerow([f, SHORT[signer_of[f]], "near-duplicate", dup_of[f]])
        for f in balanced_out:
            wr.writerow([f, SHORT[signer_of[f]], "balancing (class above %d)" % pf["MAX_SAMPLES"], ""])

    out("Re-running compact_features and prepare_features on %s reproduces dataset.npz" % RAW_DIR)
    out("exactly (same %d files, same features). Full per-stage table: b6_class_signer.csv." % N)
    out("Every dropped file with its reason: b6_dropped.csv.")
    out()
    out("| signer | files recorded | near-duplicates removed | dropped by balancing | in dataset |")
    out("|---|---|---|---|---|")
    for si, s in enumerate(SIGNERS):
        out("| %s%s | %d | %d | %d | %d |"
            % (SHORT[s], " (native)" if s == NATIVE else "", raw_m[:, si].sum(),
               raw_m[:, si].sum() - dedup_m[:, si].sum(),
               dedup_m[:, si].sum() - final_m[:, si].sum(), final_m[:, si].sum()))
    out("| unclassifiable filename | %d | | | 0 |" % len(unk))
    out("| total | %d | %d | %d | %d |" % (len(signer_of), len(dup_of), len(balanced_out), N))
    out()
    out("Unclassifiable files (dropped before de-duplication): " + ", ".join(unk) + ".")
    out("Balancing fills each class round-robin over the signers up to %d, so it only"
        % pf["MAX_SAMPLES"])
    out("removes sequences from classes that had more than %d after de-duplication."
        % pf["MAX_SAMPLES"])
    out()
    out("Per class, recorded -> in dataset (after de-duplication and balancing):")
    out()
    out("| class | " + " | ".join(SHORT[s] for s in SIGNERS) + " | total |")
    out("|---" * (len(SIGNERS) + 2) + "|")
    for ci, cname in enumerate(classes):
        out("| %s | " % cname
            + " | ".join("%d -> %d" % (raw_m[ci, si], final_m[ci, si]) for si in range(len(SIGNERS)))
            + " | %d -> %d |" % (raw_m[ci].sum(), final_m[ci].sum()))
    out()
    out("Native signer's share of the training signers in each LOSO fold (before the")
    out("validation split):")
    out()
    out("| held-out signer | training sequences | from native signer D |")
    out("|---|---|---|")
    for s in SIGNERS:
        tr = g != s
        out("| %s | %d | %s%% |" % (SHORT[s], tr.sum(), pct((g[tr] == NATIVE).mean())))
    out()

# ============================================================
# A9 -- Is Block A the 447 set's own hand coordinates?
# ============================================================
# Also loads what B10 measures on the raw arrays (shoulder normalization, padding).
FE, DR = cf["FACE_END"], cf["DIM_RAW"]
out("## A9. Block A vs the hands of the 447-dimensional set")
out()
if RAW_DIR is None:
    out("Skipped: needs the raw features/ tree.")
    out()
    raw_checks = None
else:
    hands_raw, sh, pad = [], [], []
    for f in fnames:
        a = np.load(os.path.join(RAW_DIR, f))
        hands_raw.append(a[:, FE:DR])
        sh.append(a[:, 33:39])                                 # pose 11 and 12, xyz
        same = np.all(a[1:] == a[:-1], axis=1)                 # frame t+1 == frame t
        pad.append(int(np.argmin(same[::-1])) if not same.all() else len(same))
    hands_raw = np.asarray(hands_raw, dtype=np.float32)
    sh = np.asarray(sh)
    pad = np.asarray(pad)
    a_equal = np.array_equal(X[..., 0:126], hands_raw)
    out("- Block A equals columns %d:%d (both hands) of the raw 447 set in all %d sequences: %s."
        % (FE, DR, N, "yes, bit for bit" if a_equal else "NO"))
    out("- So the A arm (%s%% macro LOSO) trains on exactly the 447 set's hand coordinates."
        % pct(macro["A_hands"]))
    out("- Caution for the letter: the 41.3% baseline came from the Round 1 code")
    out("  (archive/round1/results/loso_results.json), which trained a GRU 32 -> 256 with other")
    out("  augmentation and balancing. A vs 41.3% mixes the feature change with the harness")
    out("  change. Control (i) runs in the Round 2 harness and avoids that.")
    out()
    raw_checks = (sh, pad)

# ============================================================
# A7b -- Signer-identification probe, one block at a time
# ============================================================
# Same probe as prepare_features cell 5 (the separability gate): split by
# sequence (70/30, stratified by signer, random_state 42), every 3rd frame,
# frames pooled, StandardScaler + LogisticRegression(max_iter=1000). Reproducing
# the stored gate numbers below proves the probe is the same one.
s_tr, s_te = train_test_split(np.arange(N), test_size=0.3, stratify=g, random_state=42)
STRIDE = 3


def by_frame(idx, cols):
    P = X[idx][:, ::STRIDE, cols]
    return P.reshape(-1, P.shape[-1]), np.repeat(g[idx], P.shape[1])


def by_sequence(idx, cols):
    P = X[idx][..., cols]
    return np.concatenate([P.mean(axis=1), P.std(axis=1)], axis=1), g[idx]


def probe(cols, featurize):
    F_tr, t_tr = featurize(s_tr, cols)
    F_te, t_te = featurize(s_te, cols)
    sc = StandardScaler().fit(F_tr)
    clf = LogisticRegression(max_iter=1000).fit(sc.transform(F_tr), t_tr)
    return clf.score(sc.transform(F_te), t_te)


gate = json.load(open("dataset_meta.json"))["signer_separability_by_arm"]
repro = {}
for arm_, cut_ in (("A_hands", 126), ("ABCD_facial", 146)):
    repro[arm_] = probe(slice(0, cut_), by_frame)
    assert abs(repro[arm_] - gate[arm_]) < 0.005, "probe differs from prepare_features (%s: %.4f vs %.4f)" \
        % (arm_, repro[arm_], gate[arm_])

BLOCKS = [("A hands", slice(0, 126)), ("B articulator pose", slice(126, 139)),
          ("C head posture", slice(139, 142)), ("D facial ratios", slice(142, 146))]
base = np.max(np.unique(g[s_te], return_counts=True)[1]) / len(s_te)
out("## A7b. Signer-identification probe, one block alone")
out()
out("Predict the signer (4 classes) from one block. Same probe as the prepare_features")
out("separability gate: split by sequence 70/30 stratified by signer, every 3rd frame,")
out("frames pooled, standardized, logistic regression. It reproduces the gate's stored")
out("numbers within 0.5 pp: A_hands %s%% here vs %s%% stored, ABCD %s%% vs %s%% (the small gap"
    % (pct(repro["A_hands"]), pct(gate["A_hands"]), pct(repro["ABCD_facial"]), pct(gate["ABCD_facial"])))
out("is the scikit-learn version).")
out("The sequence-level column describes each sequence by the mean and SD of every")
out("feature over its 30 frames. That removes the per-frame handicap of block A, whose")
out("values are zero in frames where a hand is not detected.")
out()
out("| block alone | dims | frame-level accuracy % | sequence-level accuracy % |")
out("|---|---|---|---|")
for name, cols in BLOCKS:
    out("| %s | %d | %s | %s |" % (name, cols.stop - cols.start, pct(probe(cols, by_frame)),
                                  pct(probe(cols, by_sequence))))
out("| majority class (signer D) | | %s | %s |" % (pct(base), pct(base)))
out()

# ============================================================
# B10 -- Reproducibility facts for the appendix
# ============================================================
out("## B10. Facts for the reproducibility appendix")
out()
out("Order in the code: extraction (shoulder normalization, 30 frames) -> compact_features")
out("(derive blocks B, C, D) -> prepare_features (de-duplicate, balance) -> run_ablation,")
out("inside each fold: validation split, then augmentation and mirroring of the training")
out("part only. The letter's \"normalize -> augment -> derive\" is wrong.")
out()
out("Extraction, read from archive/round1/code/extraction.py. Person 1 diffed it against the")
out("canonical bisindo_project/extraction.py: same logic, only class-folder names, whitespace")
out("and a final call to derive the compact features differ.")
out("- Per frame, c = midpoint of pose 11 and 12 and s = 3D distance between them, from")
out("  the raw MediaPipe output. Every pose, face and hand landmark becomes (v - c) / s,")
out("  in x, y and z.")
out("- An undetected block is stored as zeros: pose 99, face 222, each hand 63 values.")
out("  (If pose were missing, c = 0 and s = 1. That never happens in this data.)")
out("- 30 frames per video, sampled at evenly spaced frame indices over the whole video.")
out("  A video with fewer than 30 frames is padded by repeating its last frame.")
if raw_checks is not None:
    sh, pad = raw_checks
    l_, r_ = sh[..., 0:3], sh[..., 3:6]
    out("- Measured on the %d raw sequences: max | |p11 - p12| - 1 | = %.1e and max |p11 + p12| ="
        % (N, np.abs(np.linalg.norm(l_ - r_, axis=-1) - 1).max()))
    out("  %.1e, so the shoulders sit at +/-0.5 of a unit vector as described."
        % np.abs(l_ + r_).max())
    out("- Sequences ending in repeated identical frames (padding): %d of %d, median %d"
        % ((pad > 0).sum(), N, np.median(pad[pad > 0]) if (pad > 0).any() else 0))
    out("  repeated frames among those.")
out()
ids = cf["SELECTED_FACE_IDS"]
assert len(ids) == 74 and len(cf["_FACE_SORTED"]) == 74
out("The 74 face-mesh landmarks (stored in ascending id order):")
for name_, part in (("lips (38)", ids[0:38]), ("eyebrows (16)", ids[38:54]),
                    ("cheek, first side (10)", ids[54:64]), ("cheek, second side (10)", ids[64:74])):
    out("- %s: %s" % (name_, ", ".join(str(i) for i in part)))
out("Only 20 of them are used by any derived feature (lips 13, 14, 61, 291 and the 16")
out("eyebrow points). The cheeks only enter the raw 447 set.")
out()
out("Formulas (derive_frame in compact_features). p_k = pose landmark k, f_k = face-mesh")
out("landmark k, all shoulder-normalized. |.|_2D uses x and y only.")
out("- Block A (126): left hand 21 x (x, y, z), then right hand, copied from the 447 set.")
out("- Block B (13): u(a, b) = (p_b - p_a) / |p_b - p_a| in 3D for (11, 13) left upper arm,")
out("  (13, 15) left forearm, (12, 14) right upper arm, (14, 16) right forearm = 12 values.")
out("  Shoulder tilt = atan2(y11 - y12, x11 - x12). The letter says \"upper-arm unit vectors")
out("  and shoulder-tilt angle\": the forearm vectors are missing there.")
out("- Block C (3): io = |p2 - p5|_2D (pose eyes). Roll = atan2(y2 - y5, x2 - x5).")
out("  Yaw = (x0 - (x7 + x8) / 2) / |p7 - p8|_2D. Pitch = (y0 - (y2 + y5) / 2) / io.")
out("- Block D (4): mouth aperture = |y(f14) - y(f13)| / io. Mouth width = |f291 - f61|_2D / io.")
out("  Brow raise L = (y2 - mean y of f276, 282, 283, 285, 295, 300, 334, 336) / io.")
out("  Brow raise R = (y5 - mean y of f46, 52, 53, 55, 65, 70, 105, 107) / io.")
out()
out("Missing landmarks:")
out("- Undetected pose: B, C and D are all 0. io below 1e-6: C and D are 0. Ear distance")
out("  below 1e-6: yaw is 0. Undetected face: D is 0. A limb of length below 1e-6: its unit")
out("  vector is 0. Undetected hand: its 63 values stay 0. No division by zero can occur.")
out("- Measured in dataset.npz: %d non-finite values. Frames with a zero block, of %d:"
    % ((~np.isfinite(X)).sum(), lh.size))
out("  pose %d, face %d, left hand %d, right hand %d."
    % ((~pose).sum(), (~face_ok).sum(), (~lh).sum(), (~rh).sum()))
# Propagation through augmentation, measured with the real augment_sequence
# (ns from A10b; its Face Shift range was zeroed there, which does not touch block A).
no_lh = np.flatnonzero(~lh.any(axis=1))[0]                     # left hand absent in all 30 frames
aug_lh = ns["augment_sequence"](X[no_lh], np.random.default_rng(1))[:, 0:63]
out("- In augmented training copies, zero-filled values do not stay zero: Gaussian noise")
out("  is added to every value. Measured on a sequence with no left hand at all, the")
out("  augmented left-hand values have SD %.4f (NOISE_STD = %.3f). Rotation and scaling"
    % (aug_lh.std(), ns["NOISE_STD"]))
out("  keep zeros at zero. Time resampling interpolates between neighbouring frames, so")
out("  at the edge of a detection gap a hand is blended toward zero. Face Shift adds its")
out("  offset to block D even in the rare frames without a face.")
out()

# ============================================================
# X4 -- Numbers for the Fig. 5 text (native fold, paper run)
# ============================================================
out("## X4. Fig. 5 numbers (held-out signer D, paper run)")
out()
out("| arm | correct of %d | accuracy %% | change vs previous arm |" % n_fold[NATIVE])
out("|---|---|---|---|")
prev_ = None
for a in ARMS:
    acc_ = p2["arms"][a]["folds"][NATIVE]["accuracy"]
    k_ = int(round(acc_ * n_fold[NATIVE]))
    out("| %s | %d | %s | %s |" % (a, k_, pct(acc_), "" if prev_ is None else
                                   "%+.2f pp (%+d of %d)" % (100 * (acc_ - prev_[0]), k_ - prev_[1],
                                                            n_fold[NATIVE])))
    prev_ = (acc_, k_)
out()
out("The step changes are computed from sequence counts, so A -> AB is -3.22 pp, not the")
out("-3.21 pp you get by subtracting the rounded accuracies.")
out("Redrawn figure with the y-axis from 0: ablation_bisindo_D_v2.png (revision_figures.py).")
out()

# ============================================================
# Job 2 -- A9 controls, A6b balanced, A10a mirroring, A7b embeddings, B5 nested
# ============================================================
# Reads job2_results.json and job2_embeddings/ from revision_job2.py. Every Job 2
# run is one run with seed 42 (split, augmentation and weights). The A7b runs are
# plain ABC and ABCD runs, so they are the same-seed references for A6b and A10a.
JOB2, EMB_DIR = "job2_results.json", "job2_embeddings"
j2 = json.load(open(JOB2))["runs"] if os.path.exists(JOB2) else {}
NOT_YET = "Not run yet: needs %s from revision_job2.py." % JOB2


def j2_ready(*exps, keys=SIGNERS):
    return all(k in j2.get(e, {}) for e in exps for k in keys)


def j2_pred(exp, s):
    r = j2[exp][s]
    assert np.array_equal(r["true"], y[g == s]), "%s, %s: labels differ from dataset.npz" % (exp, s)
    return np.asarray(r["pred"])


def j2_acc(exp, s):
    return float(np.mean(j2_pred(exp, s) == y[g == s]))


def mcnemar(p1, p2, t):
    b, c = int(np.sum((p1 == t) & (p2 != t))), int(np.sum((p1 != t) & (p2 == t)))
    return b, c, binomtest(c, b + c, 0.5).pvalue if b + c else 1.0


FOLD_HDR = " | ".join(SHORT[s] for s in SIGNERS)

# ── A9 ──
out("## A9. Controls for the 447 -> 142 comparison (Job 2)")
out()
A9_ROWS = [("A9_raw_447", "447 raw, Round 2 code", 447),
           ("A9_pose_hands_225", "(i) pose + hands, raw coordinates", 225),
           ("A9_hands_arms_141", "(ii) hands + nose, elbows, wrists, raw coordinates", 141),
           ("A9_pca_142", "(iii) PCA of the 447 set, fitted on the training signers", 142)]
if not j2_ready(*[e for e, _, _ in A9_ROWS]):
    out(NOT_YET)
else:
    # Round 1 per-fold accuracies, copied from run_ablation.ipynb cell 18.
    R1 = [0.46673490276356194, 0.19334186939820744, 0.4629080118694362, 0.5300713557594292]
    out("| representation | dims | %s | macro mean |" % FOLD_HDR)
    out("|---|---|---|---|---|---|---|")
    out("| 447 raw, Round 1 code (the paper's 41.3%%) | 447 | %s | %s |"
        % (" | ".join(pct(v) for v in R1), pct(np.mean(R1))))
    a9_macro = {}
    for e, name, dims in A9_ROWS:
        accs = [j2_acc(e, s) for s in SIGNERS]
        a9_macro[e] = np.mean(accs)
        out("| %s | %d | %s | %s |" % (name, dims, " | ".join(pct(v) for v in accs), pct(a9_macro[e])))
    for a, name, dims in (("A_hands", "A, hands (compact)", 126), ("AB_artic", "AB (compact)", 139),
                          ("ABC_postural", "ABC (compact)", 142)):
        out("| %s | %d | %s | %s |" % (name, dims, " | ".join(acc_cell(a, s) for s in SIGNERS),
                                       pct(macro[a])))
    var = [j2["A9_pca_142"][s]["pca_variance_kept"] for s in SIGNERS]
    out()
    out("- The 447 Round 2 row and controls (i) to (iii): one run each (seed 42) in the Round 2")
    out("  code. Same GRU, hyperparameters, validation split, augmentation and mirroring as the")
    out("  compact arms. Face Shift is left out because it only exists for the Block D ratios.")
    out("- The 41.3% -> ABC gain splits into two parts (macro means):")
    out("  code change alone (447 raw, Round 1 code -> Round 2 code): %+.2f pp."
        % (100 * (a9_macro["A9_raw_447"] - np.mean(R1))))
    out("  feature change alone (447 raw -> ABC, both Round 2 code): %+.2f pp."
        % (100 * (macro["ABC_postural"] - a9_macro["A9_raw_447"])))
    out("- PCA to 142 keeps %.4f%% to %.4f%% of the variance of the training signers' frames,"
        % (100 * min(var), 100 * max(var)))
    out("  so (iii) removes dimensions but almost no information.")
    out("- Like-for-like pairs. (ii) vs AB: the same arm points, as coordinates in (ii) and as")
    out("  directions in AB (the shoulders are constant after normalization): %+.2f pp."
        % (100 * (a9_macro["A9_hands_arms_141"] - macro["AB_artic"])))
    out("  (iii) vs ABC: the same width: %+.2f pp." % (100 * (a9_macro["A9_pca_142"] - macro["ABC_postural"])))
out()

# ── A6b ──
out("## A6b. Native signer cut to 20 sequences per class (Job 2)")
out()
if not j2_ready("A6b_ABC_postural", "A6b_ABCD_facial", "A7b_ABC_postural", "A7b_ABCD_facial"):
    out(NOT_YET)
else:
    out("| held-out signer | training sequences, full -> cut | ABC full | ABC cut | change pp (p) "
        "| ABCD full | ABCD cut | change pp (p) |")
    out("|---|---|---|---|---|---|---|---|")
    m6 = {k: [] for k in ("ABC_postural full", "ABC_postural cut", "ABCD_facial full", "ABCD_facial cut")}
    for s in SIGNERS:
        t, cells = y[g == s], []
        for a in ("ABC_postural", "ABCD_facial"):
            pf_, pc_ = j2_pred("A7b_" + a, s), j2_pred("A6b_" + a, s)
            af, ac = np.mean(pf_ == t), np.mean(pc_ == t)
            m6[a + " full"].append(af)
            m6[a + " cut"].append(ac)
            cells += [pct(af), pct(ac), "%+.2f (%.3f)" % (100 * (ac - af), mcnemar(pf_, pc_, t)[2])]
        out("| %s | %d -> %d | %s |" % (SHORT[s], N - n_fold[s], j2["A6b_ABC_postural"][s]["train_sequences"],
                                       " | ".join(cells)))
    out("| macro mean | | %s | %s | %+.2f | %s | %s | %+.2f |"
        % (pct(np.mean(m6["ABC_postural full"])), pct(np.mean(m6["ABC_postural cut"])),
           100 * (np.mean(m6["ABC_postural cut"]) - np.mean(m6["ABC_postural full"])),
           pct(np.mean(m6["ABCD_facial full"])), pct(np.mean(m6["ABCD_facial cut"])),
           100 * (np.mean(m6["ABCD_facial cut"]) - np.mean(m6["ABCD_facial full"]))))
    out()
    out("- full = the A7b run (all of signer D, same seed). cut = signer D reduced to 20 random")
    out("  sequences per class (800), so all four signers contribute about equally. One run each.")
    out("- Test set: every sequence of the held-out signer, in both columns. p = exact McNemar.")
    out("- Fold D trains on A, B and C in both columns (identical data and seed), so any change")
    out("  there is run-to-run noise from the GPU, not an effect of the cut.")
out()

# ── A10a ──
out("## A10a. ABC without mirroring (Job 2)")
out()
if not j2_ready("A10a_ABC_no_mirror", "A7b_ABC_postural"):
    out(NOT_YET)
else:
    out("| held-out signer | with mirroring | without | change pp | McNemar b / c | p |")
    out("|---|---|---|---|---|---|")
    mw, mo = [], []
    for s in SIGNERS:
        t, pw, po = y[g == s], j2_pred("A7b_ABC_postural", s), j2_pred("A10a_ABC_no_mirror", s)
        b, c, p = mcnemar(pw, po, t)
        mw.append(np.mean(pw == t))
        mo.append(np.mean(po == t))
        out("| %s | %s | %s | %+.2f | %d / %d | %.3f |"
            % (SHORT[s], pct(mw[-1]), pct(mo[-1]), 100 * (mo[-1] - mw[-1]), b, c, p))
    out("| macro mean | %s | %s | %+.2f | | |" % (pct(np.mean(mw)), pct(np.mean(mo)),
                                                100 * (np.mean(mo) - np.mean(mw))))
    out()
    out("- with = the A7b ABC run. Both use seed 42 and the same augmentation draws. Only the")
    out("  flip is off. b = right with mirroring and wrong without, c = the reverse.")
    out("- The letter compares against the unseeded paper run (71.67%). The same-seed pair")
    out("  above is the cleaner comparison. Mirroring flips 50% of the augmented copies.")
    out()
    PW = np.concatenate([j2_pred("A7b_ABC_postural", s) for s in SIGNERS])
    PO = np.concatenate([j2_pred("A10a_ABC_no_mirror", s) for s in SIGNERS])
    T = np.concatenate([y[g == s] for s in SIGNERS])
    focus = ["Dia", "Kalian", "Dimana"]
    fi = [classes.index(c) for c in focus]
    out("Dia / Kalian / Dimana, all 4 folds pooled, count with mirroring / without:")
    out()
    out("| true \\ predicted | " + " | ".join(focus) + " | any other class |")
    out("|---|---|---|---|---|")
    for c_, i_ in zip(focus, fi):
        cnt = lambda P, j: int(np.sum((T == i_) & (P == j)))
        oth = lambda P: int(np.sum((T == i_) & ~np.isin(P, fi)))
        out("| %s | %s | %d / %d |" % (c_, " | ".join("%d / %d" % (cnt(PW, j), cnt(PO, j)) for j in fi),
                                       oth(PW), oth(PO)))
    out()
    with open(os.path.join(OUT_DIR, "a10a_per_class.csv"), "w", newline="", encoding="utf8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["class", "n", "acc_with_mirror", "acc_without_mirror", "change_pp"])
        for k, c_ in enumerate(classes):
            sel = T == k
            aw, ao = np.mean(PW[sel] == k), np.mean(PO[sel] == k)
            wr.writerow([c_, int(sel.sum()), "%.4f" % aw, "%.4f" % ao, "%+.2f" % (100 * (ao - aw))])
    out("Per-class accuracy with and without mirroring, all folds pooled: a10a_per_class.csv.")
    out("The writers pick the laterally asymmetric signs from it.")
out()

# ── A7b embeddings ──
out("## A7b. Signer identity in the GRU embeddings (Job 2)")
out()
emb_path = lambda a, s: os.path.join(EMB_DIR, "%s_%s.npy" % (a, s))
if not all(os.path.exists(emb_path(a, s)) for a in ("ABC_postural", "ABCD_facial") for s in SIGNERS):
    out("Not run yet: needs the %s folder from revision_job2.py." % EMB_DIR)
else:
    out("The signer-ID probe from A7b, run on the gru_2 output of every sequence (all 4")
    out("signers, no augmentation). Each model was trained without the fold's held-out signer.")
    out("Higher means the embedding separates signers more.")
    out()
    out("| model trained without | ABC | ABCD | ABCD - ABC (pp) |")
    out("|---|---|---|---|")
    for s in SIGNERS:
        acc_ = {}
        for a in ("ABC_postural", "ABCD_facial"):
            E = np.load(emb_path(a, s))
            assert E.shape[0] == N
            sc = StandardScaler().fit(E[s_tr])
            acc_[a] = LogisticRegression(max_iter=1000).fit(sc.transform(E[s_tr]), g[s_tr]).score(
                sc.transform(E[s_te]), g[s_te])
        out("| %s | %s | %s | %+.2f |" % (SHORT[s], pct(acc_["ABC_postural"]), pct(acc_["ABCD_facial"]),
                                         100 * (acc_["ABCD_facial"] - acc_["ABC_postural"])))
    out("| majority class (signer D) | %s | %s | |" % (pct(base), pct(base)))
    out()
    out("t-SNE plots, coloured by signer and by class: a7b_tsne_<held-out signer>.png")
    out("(revision_figures.py).")
out()

# ── B5 ──
out("## B5. Nested LOSO (Job 2)")
out()
if not all(j2_ready("B5/%s/%s" % (o, a), keys=[s for s in SIGNERS if s != o]) for o in SIGNERS for a in ARMS):
    out(NOT_YET)
else:
    out("For each outer held-out signer, every arm is trained on two of the other three signers")
    out("and tested on the third (3 inner folds). The arm with the best inner mean is chosen and")
    out("scored on the outer signer. Inner runs: one run each, seed 42. Outer score: %s." % source)
    out()
    out("| outer held-out signer | inner mean A | AB | ABC | ABCD | chosen | outer accuracy of chosen |")
    out("|---|---|---|---|---|---|---|")
    chosen, outer_acc = {}, {}
    for o in SIGNERS:
        inner_mean = {a: np.mean([j2_acc("B5/%s/%s" % (o, a), s) for s in SIGNERS if s != o]) for a in ARMS}
        chosen[o] = max(ARMS, key=lambda a: inner_mean[a])        # a tie keeps the smaller arm
        outer_acc[o] = seed_stats(chosen[o], o)[0]
        out("| %s | %s | %s | %s |" % (SHORT[o], " | ".join(pct(inner_mean[a]) for a in ARMS), chosen[o],
                                       pct(outer_acc[o])))
    out()
    out("- Nested estimate (macro mean over the 4 outer folds): %s%%." % pct(np.mean(list(outer_acc.values()))))
    out("- ABC chosen in %d of 4 outer folds." % sum(c == "ABC_postural" for c in chosen.values()))
    out("- Not nested (ABC fixed for every fold, as in the paper): %s%%." % pct(macro["ABC_postural"]))
out()

with open(os.path.join(OUT_DIR, "report.md"), "w", encoding="utf8") as fh:
    fh.write("\n".join(report) + "\n")
print("\nWrote %s/: report.md, a4_per_class.csv%s%s"
      % (OUT_DIR, ", b6_class_signer.csv, b6_dropped.csv" if RAW_DIR else "",
         ", a10a_per_class.csv" if j2_ready("A10a_ABC_no_mirror", "A7b_ABC_postural") else ""))
