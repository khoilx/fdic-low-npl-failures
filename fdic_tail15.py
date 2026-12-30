"""v15: tail-weighted aggregation. Power means of the ratio percentiles, M_r = mean((p/100)^r)^(1/r), r = 1 (composite) ... 16 (near max);
rank-weighted OWA; Z-score-anchored hybrids. Same common evaluation sample as fdic_main.py. Output: data/v15_tail.json."""
import json, sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import fdic_main as M
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
RS = [1, 1.5, 2, 3, 4, 6, 8, 16]
A = pd.read_parquet("data/P07.parquet"); B = pd.read_parquet("data/P86.parquet")
feat = [c for c in A.columns if c.startswith("p_") and c in B.columns]
trB = B[~B.assist4]; A["gbm_pool"] = np.nan
for o in sorted(A.q.unique()):
    trA = A[(A.q <= o - 4) & ~A.assist4]; tr = pd.concat([trB[feat + ["y4"]], trA[feat + ["y4"]]])
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[feat].fillna(50), tr.y4)
    idx = A.q == o; A.loc[idx, "gbm_pool"] = m.predict_proba(A.loc[idx, feat].fillna(50))[:, 1]
out = {"n_boot": NB, "r": RS}
for w, G0, seed in (("07", A, 15007), ("86", B, 15086)):
    G = G0[G0[M.COMMON].notna().all(axis=1) | G0.assist4].copy()
    P = [c for c in G.columns if c.startswith("p_")]; X = G[P].to_numpy() / 100
    for r in RS: G[f"pm{r}"] = np.nanmean(X ** r, axis=1) ** (1 / r)
    srt = -np.sort(-np.nan_to_num(X, nan=-1), axis=1)            # descending, NaN last (as -1)
    nn = (~np.isnan(X)).sum(axis=1)
    def owa(wf):
        v = np.empty(len(G))
        for i, (row, k) in enumerate(zip(srt, nn)):
            wt = wf(np.arange(1, k + 1), k); v[i] = (row[:k] * wt).sum() / wt.sum()
        return v
    G["owa_lin"] = owa(lambda j, k: (k + 1 - j).astype(float))        # linearly decreasing weights on ranked ratios
    G["owa_geo"] = owa(lambda j, k: 0.7 ** (j - 1))                    # geometric weights
    pr = lambda s: G.groupby("q")[s].rank(pct=True)
    G["hyb_z_sq"] = (pr("zscore") + pr("pm2")) / 2
    G["hyb_z_top2"] = (pr("zscore") + pr("top2")) / 2
    G["hyb_z_eq"] = (pr("zscore") + pr("equity")) / 2
    sc = ["composite", "equity", "zscore", "camels", "logit_spl", "xgbm", "top2", "cnt90", "redflag"] + [f"pm{r}" for r in RS[1:]] + \
         ["owa_lin", "owa_geo", "hyb_z_sq", "hyb_z_top2", "hyb_z_eq"] + (["gbm_pool"] if w == "07" else [])
    rf = ["composite", "zscore", "xgbm", "equity", "top2", "pm2"] + (["gbm_pool"] if w == "07" else [])
    surv = G.y4 == 0; low = G.low; cap = G.eq_ta >= 0.03; crf = G.BKCLASS.isin(["N", "NM", "SM", "SB", "SI"])
    R = {"corr_pm2_composite": round(float(G[["pm2", "composite"]].corr("spearman").iloc[0, 1]), 3),
         "corr_pm2_zscore": round(float(G[["pm2", "zscore"]].corr("spearman").iloc[0, 1]), 3)}
    R["main"] = M.design(G, low, surv, NB, seed, scores=sc, refs=rf)
    R["cap_ge3"] = M.design(G, low & cap, surv & cap, NB, seed + 1, scores=sc, refs=rf)
    R["cap_lt3"] = M.design(G, low & ~cap, surv & ~cap, NB // 2, seed + 2, scores=sc, refs=rf)
    R["callrep"] = M.design(G, low & crf, surv & crf, NB // 2, seed + 3, scores=sc, refs=rf)
    R["callrep_cap_ge3"] = M.design(G, low & crf & cap, surv & crf & cap, NB // 2, seed + 4, scores=sc, refs=rf)
    R["all_fail"] = M.design(G, G.y4 == 1, surv, NB // 4, seed + 5, scores=sc, refs=rf)
    for k in (0.05, 0.10):
        R[f"capture{int(k*100)}"] = M.capture(G, k, scores=sc); R[f"capture{int(k*100)}_cap_ge3"] = M.capture(G, k, scores=sc, mask=cap)
    out[w] = R
    print(w, R["corr_pm2_composite"], R["corr_pm2_zscore"], {k: R[d]["auc"][k] for d in ["main"] for k in sc}, flush=True)
    for d in ("main", "cap_ge3", "callrep_cap_ge3"): print(d, "pm2-z", R[d]["vs_zscore"]["pm2"], "pm2-comp", R[d]["vs_composite"]["pm2"], flush=True)
json.dump(out, open("data/v15_tail.json", "w"), indent=1); print("saved")
