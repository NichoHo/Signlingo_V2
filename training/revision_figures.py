# ============================================================
# JOIV revision, Person 1: X4 (Fig. 5) and X5 (Fig. 6), redrawn
# ============================================================
# Reads phase2_results.json only. Writes *_v2 files, so the originals stay.
# Run from training/:
#
#     python revision_figures.py
#
# Fig. 5: same look as the published figure (colours sampled from it), but the
#         y-axis starts at 0 and the "+7.63 pp (ABC vs. A)" label is gone. The
#         text reports the A -> AB and AB -> ABC steps instead.
# Fig. 6: run_ablation cell 13's confusion matrix, unchanged except the title
#         ("ABC_postural" -> "ABC configuration"). Needs seaborn for its "mako"
#         colormap. Without seaborn it is skipped, not approximated.
# A7b:    a7b_tsne_<signer>.png/.pdf from job2_embeddings/ (revision_job2.py).
#         Skipped until that folder exists.
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

res = json.load(open("phase2_results.json"))
ARMS = ["A_hands", "AB_artic", "ABC_postural", "ABCD_facial"]

# ── Fig. 5: held-out native signer D, per arm ───────────────
LABELS = ["A\nHands\n(126)", "AB\n+ Pose\n(139)", "ABC\n+ Head NMS\n(142)", "ABCD\n+ Facial NMS\n(146)"]
MANUAL, NMS = "#b5604a", "#2b556e"
accs = [100 * res["arms"][a]["folds"]["Signer_D_bisindo"]["accuracy"] for a in ARMS]
colors = [MANUAL, MANUAL, NMS, NMS]

fig, ax = plt.subplots(figsize=(4.6, 3.6))
bars = ax.bar(range(4), accs, width=0.6, color=colors, zorder=3)
for b, v in zip(bars, accs):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.5, "%.2f" % v,
            ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylim(0, 100)
ax.set_yticks(range(0, 101, 20))
ax.set_xticks(range(4))
ax.set_xticklabels(LABELS, fontsize=9.5)
ax.set_ylabel("LOSO accuracy, Signer D (%)", fontsize=10)
ax.set_xlabel("Feature arm (input dimensions)", fontsize=10)
ax.grid(axis="y", color="#dddddd", linewidth=0.8, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(handles=[Patch(color=MANUAL, label="Manual only"),
                   Patch(color=NMS, label="With non-manual")],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig("ablation_bisindo_D_v2." + ext, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Wrote ablation_bisindo_D_v2.png/.pdf: " + ", ".join("%.2f" % v for v in accs))

# ── Fig. 6: pooled LOSO confusion matrix, ABC ───────────────
try:
    import seaborn as sns
except ImportError:
    sns = None
    print("seaborn not installed: phase2_confusion_v2 skipped (needs the 'mako' colormap)")

if sns is not None:
    from sklearn.metrics import confusion_matrix

    assert res["best_arm"]["name"] == "ABC_postural"
    class_names = [str(c) for c in np.load("dataset.npz", allow_pickle=True)["class_names"]]
    n = len(class_names)
    cm = sum(confusion_matrix(f["true"], f["pred"], labels=list(range(n)))
             for f in res["arms"]["ABC_postural"]["folds"].values())

    # Below here: run_ablation cell 13, with only the title text changed.
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(11, 9))
    fig.patch.set_facecolor("white")
    sns.heatmap(cm, ax=ax, cmap="mako", cbar=True, square=True,
                xticklabels=class_names, yticklabels=class_names)
    ax.text(0.0, 1.05, "Confusion Matrix: ABC configuration",
            transform=ax.transAxes, fontsize=16, fontweight="bold", color="#111111", va="bottom")
    ax.text(0.0, 1.01, "Pooled across all Leave-One-Signer-Out folds",
            transform=ax.transAxes, fontsize=10.5, color="#777777", va="bottom")
    ax.set_xlabel("Predicted class", fontsize=10.5, color="#333333", labelpad=6)
    ax.set_ylabel("True class", fontsize=10.5, color="#333333", labelpad=6)
    plt.xticks(fontsize=6.5, rotation=90, color="#333333")
    plt.yticks(fontsize=6.5, rotation=0, color="#333333")
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig("phase2_confusion_v2." + ext, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Wrote phase2_confusion_v2.png/.pdf")

# ── A7b: t-SNE of the gru_2 embeddings (Job 2) ──────────────
# One figure per LOSO model: rows ABC and ABCD, columns coloured by signer and by
# class. Both panels of a row share one t-SNE. 40 class hues cannot be told apart,
# so the class panel draws grey points and prints each class name at its median.
# Signer colours: 4 slots of a categorical palette, checked for colour-blind
# separation (worst pair dE 10.2, deuteranopia).
EMB_DIR = "job2_embeddings"
SIGNERS = ["Signer_A_numeric", "Signer_B_dash", "Signer_C_underscore", "Signer_D_bisindo"]
SIGNER_COLORS = ["#00b894", "#f2a600", "#6a4ce2", "#ec4647"]
EMB_ARMS = [("ABC_postural", "ABC"), ("ABCD_facial", "ABCD")]
emb_files = {(a, s): "%s/%s_%s.npy" % (EMB_DIR, a, s) for a, _ in EMB_ARMS for s in SIGNERS}
if not all(os.path.exists(f) for f in emb_files.values()):
    print("%s/ not found: A7b t-SNE skipped (needs revision_job2.py)" % EMB_DIR)
else:
    from sklearn.manifold import TSNE

    d = np.load("dataset.npz", allow_pickle=True)
    y, g = d["y"].astype(int), d["groups"].astype(str)
    class_names = [str(c) for c in d["class_names"]]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    for held in SIGNERS:
        fig, axes = plt.subplots(2, 2, figsize=(9, 9))
        for row, (arm, label) in enumerate(EMB_ARMS):
            Z = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(np.load(emb_files[arm, held]))
            ax_s, ax_c = axes[row]
            for s, col in zip(SIGNERS, SIGNER_COLORS):
                m = g == s
                name = s.split("_")[1] + (" (held out)" if s == held else "")
                ax_s.scatter(Z[m, 0], Z[m, 1], s=3, color=col, alpha=0.7, linewidths=0, label=name)
            ax_c.scatter(Z[:, 0], Z[:, 1], s=3, color="#b8b8b8", alpha=0.6, linewidths=0)
            for k, c in enumerate(class_names):
                mx, my = np.median(Z[y == k], axis=0)
                ax_c.text(mx, my, c, fontsize=5.5, ha="center", va="center", color="#111111")
            ax_s.set_title("%s, coloured by signer" % label, fontsize=10, loc="left")
            ax_c.set_title("%s, class names at class medians" % label, fontsize=10, loc="left")
            for ax in (ax_s, ax_c):
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("#cccccc")
        axes[0, 0].legend(loc="best", fontsize=8, markerscale=3, frameon=False)
        short = held.split("_")[1]
        fig.suptitle("t-SNE of gru_2 embeddings, model trained without signer %s" % short,
                     fontsize=12, x=0.01, ha="left")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig("a7b_tsne_%s.%s" % (short, ext), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Wrote a7b_tsne_%s.png/.pdf" % short)
