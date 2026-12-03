# ============================================================
# JOIV revision, Person 1: A1, A10b, A4, A5, A6a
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
#
# Output: revision_outputs/report.md and revision_outputs/a4_per_class.csv
import json
import os
import warnings

import numpy as np
from scipy.stats import binomtest

warnings.filterwarnings("ignore", category=RuntimeWarning)   # nanmean of empty rows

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

out("# JOIV revision: Person 1 results (A1, A10b, A4, A5, A6a)")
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

with open(os.path.join(OUT_DIR, "report.md"), "w", encoding="utf8") as fh:
    fh.write("\n".join(report) + "\n")
print("\nWrote %s/report.md and %s/a4_per_class.csv" % (OUT_DIR, OUT_DIR))
