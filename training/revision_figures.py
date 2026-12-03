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
import json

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
