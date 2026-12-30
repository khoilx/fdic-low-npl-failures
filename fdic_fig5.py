"""Figure 5 (v15): AUC of power means of the ratio percentiles against the tail weight r, with Z-score and hybrid references."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
T = json.load(open("data/v15_tail.json")); RS = T["r"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=False)
for a, (w, ttl) in zip(ax, (("07", "2007–2013"), ("86", "1986–1992"))):
    for des, lab, c in (("main", "all low-NPL failures", "#1f4e79"), ("cap_ge3", "equity ≥ 3%", "#c55a11")):
        A = T[w][des]["auc"]; y = [A["composite"]] + [A[f"pm{r}"] for r in RS[1:]]
        a.plot(RS, y, "o-", color=c, ms=3.5, label=f"Power mean, {lab}")
        a.axhline(A["zscore"], color=c, ls=":", lw=1.2, label=f"Z-score, {lab}")
        a.plot([RS[-1] * 1.35], [A["hyb_z_top2"]], marker="*", ms=10, color=c, ls="none", label=f"Z-score + two-worst, {lab}")
    a.set_xscale("log"); a.set_xticks(RS); a.set_xticklabels([str(r) for r in RS]); a.minorticks_off()
    a.set_xlabel("Tail weight r (1 = ratio composite)"); a.set_title(ttl, fontsize=10); a.grid(alpha=.3)
ax[0].set_ylabel("Pooled AUC, low-NPL failures")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.2, 1, 1)); fig.savefig("output/fig5_tail.png", dpi=200); print("ok")
