"""v23 Figure 1: difference in pooled AUC from the ratio composite with 95% bootstrap interval, drawn on a difference axis."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fdic_figs import COL, LAB, INK, MUTED, GRID
V = json.load(open("data/v10.json"))
ORDER = ["camels", "logit_spl", "gbm_t", "xgbm", "zscore", "equity", "top2", "cnt90", "weakest"]
panels = [("07", "main", "2007–2013, all low-NPL failures"), ("07", "cap_ge3", "2007–2013, equity ≥ 3%"),
          ("86", "main", "1986–1992, all low-NPL failures"), ("86", "cap_ge3", "1986–1992, equity ≥ 3%")]
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharey=True)
for ax, (w, des, title) in zip(axes.flat, panels):
    vc = V[w][des]["vs_composite"]
    for i, s in enumerate(ORDER):
        if s not in vc: continue
        m, lo, hi, _ = vc[s]
        ax.plot([lo, hi], [i, i], color=COL[s], lw=1.6, solid_capstyle="round"); ax.plot(m, i, "o", color=COL[s], ms=5)
    ax.axvline(0, color=MUTED, lw=0.8, ls=":")
    ax.set_title(title, fontsize=8, color=INK); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)

for a0 in axes[:, 0]: a0.set_yticks(range(len(ORDER))); a0.set_yticklabels([LAB[s] for s in ORDER])
fig.supxlabel("Difference in pooled AUC from the ratio composite", fontsize=8.5, color=MUTED)
fig.tight_layout(); fig.savefig("output/fig1_auc.png", dpi=300); plt.close(fig); print("fig1")
