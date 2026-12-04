# ============================================================
# JOIV revision, Job 2: every new training run except the seeds
# ============================================================
# One resumable job for the reviewer rows that need new training:
#
#   A9    controls for the 447 -> 142 comparison, 4 LOSO folds each
#           all 447 raw dims in this code, to separate the code change from
#                 the feature change (the paper's 41.3% used the Round 1 code)
#           (i)   pose + hands, raw coordinates (225 dims)
#           (ii)  hands + nose, elbows and wrists, raw coordinates (141 dims)
#           (iii) PCA of all 447 raw dims to 142, fitted on the training signers
#                 of each fold only
#   A6b   ABC and ABCD with the native signer cut to 20 sequences per class
#   A10a  ABC without mirroring
#   A7b   ABC and ABCD, saving the gru_2 embeddings for the t-SNE. These are also
#         the same-seed references for A6b and A10a.
#   B5    nested LOSO, inner loop: 4 outer x 3 inner folds x 4 arms. The outer
#         test reuses the paper runs in phase2_results.json.
#
# 84 runs, about 6.5 h at the Phase 2 pace. Job 1 (the seeds, run_ablation section 9)
# is separate. Neither needs the other.
#
# Run from training/ with the Python that ran run_ablation.ipynb:
#
#     python revision_job2.py --toy    # smoke test: tiny model, 1 epoch, *_toy outputs
#     python revision_job2.py          # the real job
#
# Everything model-related is run_ablation.ipynb cells 0 to 4, executed as they
# are: same GRU, hyperparameters, validation split, augmentation and mirroring.
# Every run uses seed 42 for the split, the augmentation and the weights.
# Results go to job2_results.json after every run, and a re-run skips finished
# runs, so it can be stopped at any time. Send back job2_results.json and the
# job2_embeddings folder.
#
# A9 also needs the raw (30, 447) features folder from the team Drive, at
# features/ or ../features.
import json
import os
import sys
import types

import matplotlib
matplotlib.use("Agg")          # run_ablation cell 0 imports pyplot; nothing is drawn
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import LeaveOneGroupOut

TOY_MODE = "--toy" in sys.argv
OUT_PATH = "job2_results_toy.json" if TOY_MODE else "job2_results.json"
EMB_DIR = "job2_embeddings_toy" if TOY_MODE else "job2_embeddings"
NATIVE, NATIVE_PER_CLASS, PCA_DIMS = "Signer_D_bisindo", 20, 142
TOTAL = 84                     # 16 A9 + 8 A6b + 4 A10a + 8 A7b + 48 B5


def cell(path, marker):
    cells = json.load(open(path, encoding="utf8"))["cells"]
    return next("".join(c["source"]) for c in cells if marker in "".join(c["source"]))


# ── run_ablation cells 0-4, verbatim apart from the TOY_MODE switch ──
ra = {"__name__": "run_ablation"}
for marker in ("Phase 2: run_ablation", "# 0 -- Config", "# 1 -- Load the prepared dataset",
               "# 2 -- Augmentation, block-aware", "# 3 -- Model and one train/evaluate cycle"):
    src = cell("run_ablation.ipynb", marker)
    if marker == "# 0 -- Config":
        assert src.count("TOY_MODE = False") == 1, "run_ablation's TOY_MODE line changed"
        src = src.replace("TOY_MODE = False", "TOY_MODE = %r" % TOY_MODE)
    exec(src, ra)

X, y_int, groups, RS = ra["X"], ra["y_int"], ra["groups"], ra["RANDOM_STATE"]
ARMS = dict(ra["ARMS"])
fold_split, train_and_eval = ra["fold_split"], ra["train_and_eval"]
build_training_pool = ra["build_training_pool"]
FOLDS = [(str(groups[te][0]), tr, te) for tr, te in LeaveOneGroupOut().split(X, y_int, groups)]


def rebind(fn, **swap):
    """A run_ablation function with some of its globals swapped (the data, the
    augmenter, the mirror). Its code runs unchanged."""
    return types.FunctionType(fn.__code__, {**fn.__globals__, **swap}, fn.__name__,
                              fn.__defaults__, fn.__closure__)


# ── Results on disk, resumable ──
CONFIG = dict(ra["new_config"], job2_seed=RS, native_per_class=NATIVE_PER_CLASS,
              pca_dims=PCA_DIMS)
store = {"config": CONFIG, "runs": {}}
if os.path.exists(OUT_PATH):
    with open(OUT_PATH) as fh:
        store = json.load(fh)
    assert store["config"] == CONFIG, (
        "%s was written with different settings. Delete it to start clean, or "
        "restore the old settings to continue it." % OUT_PATH)
    print("Resuming from %s" % OUT_PATH)


def run(exp, key, make, meta, trainer=train_and_eval, after=None):
    """Train one run unless it is saved already. make() returns fold_split's six arrays."""
    done = store["runs"].setdefault(exp, {})
    if key in done:
        return
    r = trainer(*make(), tag="%s_%s" % (exp, key), seed=RS)
    if after:
        after()
    r.update(meta)
    done[key] = r
    with open(OUT_PATH, "w") as fh:
        json.dump(store, fh)
    n = sum(len(v) for v in store["runs"].values())
    print("[%d/%d] %-28s %-20s %6.2f%%  (%d ep, %.1f min)"
          % (n, TOTAL, exp, key, 100 * r["accuracy"], r["epochs_run"], r["minutes"]), flush=True)


# ── Raw 447 layout (A9 only) ──
# pose 33 x 3 (0:99), 74 face-mesh points x 3 in ascending id order (99:321),
# left hand 21 x 3 (321:384), right hand 21 x 3 (384:447), shoulder-normalised.
cf = {"np": np, "os": os, "json": json}
exec(cell("compact_features.ipynb", "# 0 -- Config"), cf)
assert cf["DIM_RAW"] == 447
HANDS = slice(321, 447)

# Left/right partners, checked on the data: each landmark's mirrored mean position
# lands nearest its listed partner, and derive(mirror(frame)) equals the compact
# mirror of derive(frame) for blocks B, C and D. Face ids 0, 13, 14 and 17 sit on
# the midline and map to themselves.
POSE_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
              (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
FACE_PAIRS = [(37, 267), (39, 269), (40, 270), (61, 291), (78, 308), (80, 310), (81, 311),
              (82, 312), (84, 314), (87, 317), (88, 318), (91, 321), (95, 324), (146, 375),
              (178, 402), (181, 405), (191, 415),
              (46, 276), (52, 282), (53, 283), (55, 285), (65, 295), (70, 300), (105, 334),
              (107, 336),
              (50, 280), (118, 347), (123, 352), (137, 366), (205, 425), (206, 426),
              (207, 427), (212, 432), (214, 434), (216, 436)]
assert set(cf["_FACE_SORTED"]) - {i for p in FACE_PAIRS for i in p} == {0, 13, 14, 17}
_slot = cf["_SLOT"]
_perm = np.arange(149)
for a, b in POSE_PAIRS:
    _perm[a], _perm[b] = b, a
for a, b in FACE_PAIRS:
    _perm[33 + _slot[a]], _perm[33 + _slot[b]] = 33 + _slot[b], 33 + _slot[a]
_perm[107:128], _perm[128:149] = np.arange(128, 149), np.arange(107, 128)
assert np.array_equal(_perm[_perm], np.arange(149))
RAW_PERM = (_perm[:, None] * 3 + np.arange(3)).ravel()
RAW_SIGN = np.tile(np.float32([-1, 1, 1]), 149)


def raw_mirror(a):
    return a[..., RAW_PERM] * RAW_SIGN


def raw_augment(seq, rng):
    """run_ablation's augment_sequence for the raw layout, same ranges and order:
    time resample, in-plane rotation of every landmark, hand scale on the hand
    landmarks, Gaussian noise. No face shift: it offsets the Block D ratios, which
    the raw layout does not have. No re-normalisation: there are no unit vectors."""
    n, f = seq.shape
    new_len = n * rng.uniform(ra["TIME_STRETCH_MIN"], ra["TIME_STRETCH_MAX"])
    src = np.linspace(0, n - 1, n)
    dst = np.clip(np.linspace(0, new_len - 1, n), 0, n - 1)
    out = np.stack([np.interp(dst, src, seq[:, k]) for k in range(f)], axis=1).astype(np.float32)
    th = np.radians(rng.uniform(ra["ROT_DEG_MIN"], ra["ROT_DEG_MAX"]))
    c, s = np.cos(th), np.sin(th)
    v = out.reshape(n, -1, 3)
    v[..., :2] = v[..., :2] @ np.array([[c, -s], [s, c]], np.float32).T
    out[:, HANDS] *= np.float32(rng.uniform(ra["HAND_SCALE_MIN"], ra["HAND_SCALE_MAX"]))
    out += rng.normal(0, ra["NOISE_STD"], out.shape).astype(np.float32)
    return out


def load_raw():
    dirs = [p for p in ("features", os.path.join("..", "features")) if os.path.isdir(p)]
    assert dirs, "A9 needs the raw features folder (team Drive) at features/ or ../features"
    files = ra["d"]["filenames"].astype(str)
    R = np.empty((len(files), 30, 447), np.float32)
    for i, f in enumerate(files):
        R[i] = np.load(os.path.join(dirs[0], f))
    assert np.array_equal(R[..., HANDS], X[..., :126]), "raw files do not line up with dataset.npz"
    assert np.allclose(raw_mirror(R[:64])[..., HANDS], ra["mirror"](X[:64])[..., :126], atol=1e-6)
    assert np.array_equal(raw_mirror(raw_mirror(R[:64])), R[:64])
    a = raw_augment(R[0], np.random.default_rng(0))
    assert a.shape == R[0].shape and not np.allclose(a, R[0])
    assert np.array_equal(a, raw_augment(R[0], np.random.default_rng(0)))
    print("Loaded the raw 447 set from %s. Mirror and augmentation self-checks passed." % dirs[0])
    return R


def pose_cols(ids):
    return [3 * i + k for i in ids for k in range(3)]


# ── A9: three controls on the raw coordinates ──
A9 = {"A9_raw_447": list(range(447)),
      "A9_pose_hands_225": list(range(99)) + list(range(321, 447)),
      "A9_hands_arms_141": list(range(321, 447)) + pose_cols([0, 13, 14, 15, 16]),
      "A9_pca_142": None}
assert [len(c) for c in A9.values() if c] == [447, 225, 141]
for _cols in A9.values():
    assert _cols is None or sorted(RAW_PERM[_cols]) == sorted(_cols), "subset not closed under the mirror"

if any(h not in store["runs"].get(e, {}) for e in A9 for h, _, _ in FOLDS):
    RAW = load_raw()
    # Augment and mirror all 447 columns, then keep the control's columns.
    raw_split = rebind(fold_split, X=RAW, build_training_pool=rebind(
        build_training_pool, augment_sequence=raw_augment, mirror=raw_mirror))

    def a9_split(tr, te, cols, info):
        Xtr, ytr, Xva, yva, Xte, yte = raw_split(tr, te, 447, RS)
        if cols is None:
            p = PCA(PCA_DIMS, svd_solver="full").fit(RAW[tr].reshape(-1, 447))
            W = p.components_.T.astype(np.float32)
            b = (p.mean_ @ p.components_.T).astype(np.float32)
            Xtr, Xva, Xte = (a @ W - b for a in (Xtr, Xva, Xte))
            info["pca_variance_kept"] = float(p.explained_variance_ratio_.sum())
        else:
            Xtr, Xva, Xte = (a[..., cols] for a in (Xtr, Xva, Xte))
        return Xtr, ytr, Xva, yva, Xte, yte

    for exp, cols in A9.items():
        for held, tr, te in FOLDS:
            info = {"held_out_signer": held}
            run(exp, held, lambda: a9_split(tr, te, cols, info), info)

# ── A6b: native signer cut to 20 per class ──
# Training uses the cut set. The test is always every sequence of the held-out
# signer, so fold D trains on A, B and C exactly as before.
_rng = np.random.default_rng(RS)
SUB = np.sort(np.concatenate(
    [np.where(groups != NATIVE)[0]]
    + [_rng.choice(np.where((groups == NATIVE) & (y_int == c))[0], NATIVE_PER_CLASS, replace=False)
       for c in range(ra["num_classes"])]))
for arm in ("ABC_postural", "ABCD_facial"):
    for held, tr, te in FOLDS:
        tr_sub = SUB[groups[SUB] != held]
        run("A6b_" + arm, held, lambda: fold_split(tr_sub, te, ARMS[arm], RS),
            {"held_out_signer": held, "train_sequences": int(len(tr_sub))})

# ── A10a: ABC without mirroring ──
# The flip draws still happen, so every other augmentation draw matches the
# mirrored run with the same seed. Only the flip itself is off.
no_mirror_split = rebind(fold_split, build_training_pool=rebind(build_training_pool, MIRROR_PROB=0.0))
for held, tr, te in FOLDS:
    run("A10a_ABC_no_mirror", held, lambda: no_mirror_split(tr, te, ARMS["ABC_postural"], RS),
        {"held_out_signer": held})

# ── A7b: ABC and ABCD, keeping the gru_2 embeddings ──
# Embeds all 4,400 un-augmented sequences (all four signers, dataset.npz order),
# so the t-SNE can be coloured by signer as well as by class.
_kept = {}


def _build_and_keep(dim):
    _kept["model"] = ra["build_model"](dim)
    return _kept["model"]


train_and_keep = rebind(train_and_eval, build_model=_build_and_keep)


def save_embedding(arm, held):
    m = _kept.pop("model")
    enc = ra["tf"].keras.Model(m.inputs, m.get_layer("gru_2").output)
    emb = enc.predict(X[..., :ARMS[arm]], batch_size=256, verbose=0)
    os.makedirs(EMB_DIR, exist_ok=True)
    np.save(os.path.join(EMB_DIR, "%s_%s.npy" % (arm, held)), np.asarray(emb, np.float32))


for arm in ("ABC_postural", "ABCD_facial"):
    for held, tr, te in FOLDS:
        run("A7b_" + arm, held, lambda: fold_split(tr, te, ARMS[arm], RS),
            {"held_out_signer": held}, trainer=train_and_keep,
            after=lambda: save_embedding(arm, held))

# ── B5: nested LOSO, inner loop ──
# For each outer held-out signer, every arm is trained on two of the other three
# signers and tested on the third. revision_analysis.py picks the arm with the
# best inner mean and scores it on the outer signer from phase2_results.json.
for outer in ra["signers"]:
    inner = [s for s in ra["signers"] if s != outer]
    for arm, cut in ARMS.items():
        for held in inner:
            tr = np.where(np.isin(groups, [s for s in inner if s != held]))[0]
            te = np.where(groups == held)[0]
            run("B5/%s/%s" % (outer, arm), held, lambda: fold_split(tr, te, cut, RS),
                {"outer": str(outer), "arm": arm, "held_out_signer": held})

print("\nDone: %d of %d runs saved. Send back %s and the %s folder."
      % (sum(len(v) for v in store["runs"].values()), TOTAL, OUT_PATH, EMB_DIR))
