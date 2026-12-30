"""Figures for the v10 manuscript: output/fig1_auc.png, output/fig2_top5.png, output/fig3_sim.png."""
import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("output", exist_ok=True)
V = json.load(open("data/v10.json")); S = json.load(open("data/sim.json"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
COL = {"composite": "#7f7f7f", "camels": "#b5b5b5", "equity": "#c0504d", "gbm_t": "#8064a2", "zscore": "#e3a33b", "xgbm": "#5b3a8a", "logit_spl": "#9e7b4f", "top2": "#1f5fa8", "redflag": "#7fb3e0", "cnt90": "#4f9bd9", "weakest": "#2e8b57"}
LAB = {"composite": "Ratio composite", "camels": "CAMELS composite", "equity": "Equity ratio only", "gbm_t": "Tuned boosting", "zscore": "Bank Z-score", "xgbm": "Boosting, other wave", "logit_spl": "Spline logit, tuned",
       "top2": "Two worst ratios", "redflag": "Red-flag maximum", "cnt90": "Count of extreme ratios", "weakest": "Weakest-link rating"}
ORDER = ["composite", "camels", "logit_spl", "gbm_t", "xgbm", "zscore", "equity", "top2", "cnt90", "weakest"]

# Figure 1: AUC with 95% CI for low-NPL failures, by wave and capital stratum
panels = [("07", "main", "2007–2013, all low-NPL failures"), ("07", "cap_ge3", "2007–2013, equity ≥ 3%"),
          ("86", "main", "1986–1992, all low-NPL failures"), ("86", "cap_ge3", "1986–1992, equity ≥ 3%")]
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharey=True)
for ax, (w, des, title) in zip(axes.flat, panels):
    r = V[w][des]; a = r["auc"]; vc = r["vs_composite"]
    for i, s in enumerate(ORDER):
        if s not in a: continue
        if s == "composite": lo = hi = 0.0
        else: _, lo, hi, _ = vc[s]; lo, hi = lo - (a[s] - a["composite"]) , hi - (a[s] - a["composite"])
        ax.plot([a[s] + lo, a[s] + hi], [i, i], color=COL[s], lw=1.6, solid_capstyle="round")
        ax.plot(a[s], i, "o", color=COL[s], ms=5)
    ax.axvline(a["composite"], color=MUTED, lw=0.8, ls=":")
    ax.set_title(title, fontsize=8, color=INK); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("Pooled AUC", color=MUTED)
for a0 in axes[:, 0]: a0.set_yticks(range(len(ORDER))); a0.set_yticklabels([LAB[s] for s in ORDER])
fig.text(0.01, 0.01, "Bars: 95% bootstrap interval of the difference from the ratio composite, centred on each score's AUC. Dotted line: ratio composite.", fontsize=6.5, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig("output/fig1_auc.png", dpi=300); plt.close(fig)

# Figure 2: low-NPL failures captured in the top 5%
SC2 = ["composite", "camels", "logit_spl", "gbm_t", "xgbm", "zscore", "equity", "redflag", "top2", "cnt90", "weakest"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), sharey=True)
for ax, w, title in zip(axes, ("07", "86"), ("2007–2013", "1986–1992")):
    c = V[w]["capture"]; tot = c["composite"]["low_pos"]
    vals = [100 * c[s]["low_hits"] / tot for s in SC2]
    ax.barh(range(len(SC2)), vals, color=[COL[s] for s in SC2], height=0.62)
    for i, s in enumerate(SC2):
        ax.text(vals[i] + 1, i, f"{c[s]['low_hits']}/{tot}  (precision {c[s]['precision']:.2f})", va="center", fontsize=6.8, color=INK)
    ax.set_title(title, fontsize=8.5, color=INK); ax.set_xlim(0, 100)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
axes[0].set_yticks(range(len(SC2))); axes[0].set_yticklabels([LAB[s] for s in SC2]); axes[0].invert_yaxis()
fig.supxlabel("Share of low-NPL failure observations in the top 5% at each origin (%); labels give counts", fontsize=8, color=MUTED)
fig.tight_layout(); fig.savefig("output/fig2_top5.png", dpi=300); plt.close(fig)

# Figure 3: simulation, AUC against the number of ratios carrying the distress (D = 3)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
for ax, reg, title in zip(axes, ("random", "capital"), ("Distress in varying ratios", "Distress always includes capital")):
    rows = [g for g in S["grid"] if g["regime"] == reg and g["D"] == 3.0]; m = [g["m"] for g in rows]
    for s, lab, col in (("composite", "Ratio composite", COL["composite"]), ("top2", "Two worst ratios", COL["top2"]),
                        ("cnt90", "Count of extreme ratios", COL["cnt90"]), ("equity", "Capital ratio only", COL["equity"])):
        ax.plot(m, [g[s] for g in rows], "-o", color=col, ms=3.5, lw=1.5, label=lab)
    ax.set_title(title, fontsize=8.5, color=INK); ax.set_xlabel("Number of ratios carrying the distress (of 13)", color=MUTED)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xticks([1, 2, 3, 4, 6, 9, 13])
axes[0].set_ylabel("AUC", color=MUTED); axes[1].legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig("output/fig3_sim.png", dpi=300); plt.close(fig)
# Figure 4: learners against the number of training failures (sim2)
S2 = json.load(open("data/sim2.json"))
ms = sorted({g["m"] for g in S2["grid"]})
fig, axes = plt.subplots(1, len(ms), figsize=(7.2, 2.4), sharey=True)
for ax, m in zip(axes, ms):
    rows = sorted([g for g in S2["grid"] if g["m"] == m], key=lambda g: g["n_fail_train"]); n = [g["n_fail_train"] for g in rows]
    for s, lab, col in (("composite", "Ratio composite", COL["composite"]), ("top2", "Two worst ratios", COL["top2"]),
                        ("spline_logit", "Spline logit", "#e3a33b"), ("boosting", "Boosting", COL["gbm_t"])):
        ax.plot(n, [g[s] for g in rows], "-o", color=col, ms=3, lw=1.4, label=lab)
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(n); ax.set_xticklabels([str(x) for x in n], fontsize=7)
    ax.set_title(f"m = {m} ratios", fontsize=8, color=INK); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel("AUC", color=MUTED); axes[-1].legend(frameon=False, fontsize=6.5, loc="lower right")
fig.supxlabel("Failures available for training (log scale)", fontsize=8, color=MUTED)
fig.tight_layout(); fig.savefig("output/fig4_learn.png", dpi=300); plt.close(fig)
print("figures saved")
