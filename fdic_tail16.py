"""v16: robustness of the Z-score + tail hybrids. Ranks computed among non-assistance rows; weight grid; non-capital two-worst control;
quarterly-ROA Z-score; Holm over the hybrid family; leave-one-origin-year-out; bank-level top-5% counts. Output: data/v16_hyb.json."""
import json, sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import fdic_main as M
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
FIN = {"07": "data/fin_2005_2014.parquet", "86": "data/fin_1984_1995.parquet"}
A = pd.read_parquet("data/P07.parquet"); B = pd.read_parquet("data/P86.parquet")
feat = [c for c in A.columns if c.startswith("p_") and c in B.columns]
trB = B[~B.assist4]; A["gbm_pool"] = np.nan
for o in sorted(A.q.unique()):
    trA = A[(A.q <= o - 4) & ~A.assist4]; tr = pd.concat([trB[feat + ["y4"]], trA[feat + ["y4"]]])
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[feat].fillna(50), tr.y4)
    idx = A.q == o; A.loc[idx, "gbm_pool"] = m.predict_proba(A.loc[idx, feat].fillna(50))[:, 1]
def zq(G, w):
    X = pd.read_parquet(FIN[w], columns=["CERT", "REPDTE", "NETINC", "ASSET"])
    X["q"] = pd.to_datetime(X.REPDTE.astype(str)).dt.to_period("Q"); X = X.sort_values(["CERT", "q"])
    prev = X.groupby("CERT").NETINC.shift(); pq = X.groupby("CERT").q.shift()
    same = pq.notna() & (X.q.dt.quarter > 1) & (pq == X.q - 1); first = X.q.dt.quarter == 1
    X["roaq"] = 400 * np.where(first, X.NETINC, np.where(same, X.NETINC - prev, np.nan)) / X.ASSET.where(X.ASSET > 0)
    X["sdq"] = X.groupby("CERT").roaq.transform(lambda s: s.rolling(8, min_periods=4).std())
    G = G.merge(X[["CERT", "q", "roaq", "sdq"]].drop_duplicates(["CERT", "q"]), on=["CERT", "q"], how="left")
    G["zscore_q"] = -((G.roaq + 100 * G.eq_ta) / G.sdq.replace(0, np.nan))
    G["zscore_q"] = G.zscore_q.fillna(G.zscore_q.groupby(G.q).transform("median")); return G
out = {"n_boot": NB}
for w, G0, seed in (("07", A, 16007), ("86", B, 16086)):
    G = G0[G0[M.COMMON].notna().all(axis=1) & ~G0.assist4].copy()     # assistance rows out before any ranking
    G["assist4"] = False; G = zq(G, w)
    P = [c for c in G.columns if c.startswith("p_")]; NC = [c for c in P if c not in ("p_eq_ta", "p_t1lev")]
    G["pm2"] = np.sqrt(np.nanmean((G[P].to_numpy() / 100) ** 2, axis=1))
    G["top2_nc"] = np.sort(G[NC].fillna(50).to_numpy(), axis=1)[:, -2:].mean(axis=1)
    pr = lambda s: G.groupby("q")[s].rank(pct=True)
    for a in (0.25, 0.5, 0.75): G[f"hzt_{a}"] = a * pr("zscore") + (1 - a) * pr("top2")
    G["hyb_z_top2"] = G["hzt_0.5"]; G["hyb_z_sq"] = (pr("zscore") + pr("pm2")) / 2; G["hyb_z_eq"] = (pr("zscore") + pr("equity")) / 2
    G["hyb_z_top2nc"] = (pr("zscore") + pr("top2_nc")) / 2; G["hyb_zq_top2"] = (pr("zscore_q") + pr("top2")) / 2
    sc = ["composite", "equity", "zscore", "zscore_q", "xgbm", "top2", "top2_nc", "pm2", "hzt_0.25", "hyb_z_top2", "hzt_0.75", "hyb_z_sq", "hyb_z_eq", "hyb_z_top2nc", "hyb_zq_top2"] + (["gbm_pool"] if w == "07" else [])
    rf = ["zscore", "zscore_q", "top2", "equity", "xgbm", "hyb_z_eq"] + (["gbm_pool"] if w == "07" else [])
    surv = G.y4 == 0; low = G.low; cap = G.eq_ta >= 0.03; crf = G.BKCLASS.isin(["N", "NM", "SM", "SB", "SI"])
    DES = {"main": (low, surv), "cap_ge3": (low & cap, surv & cap), "callrep": (low & crf, surv & crf), "callrep_cap_ge3": (low & crf & cap, surv & crf & cap),
           "cap_lt3": (low & ~cap, surv & ~cap), "all_fail": (G.y4 == 1, surv)}
    R = {}
    for i, (k, (p, n)) in enumerate(DES.items()):
        R[k] = M.design(G, p, n, NB // 4 if k == "all_fail" else NB, seed + i, scores=sc, refs=rf); print(w, k, R[k]["auc"]["hyb_z_top2"], R[k]["vs_zscore"]["hyb_z_top2"], R[k]["vs_top2"]["hyb_z_top2"], flush=True)
    loyo = {}
    for yr in sorted(G.q.dt.year.unique()):
        mk = G.q.dt.year != yr
        r = M.design(G[mk], low[mk], surv[mk], 200, seed + yr, scores=["zscore", "top2", "hyb_z_top2"], refs=["zscore", "top2"])
        loyo[int(yr)] = {"vs_zscore": r["vs_zscore"]["hyb_z_top2"], "vs_top2": r["vs_top2"]["hyb_z_top2"]}
    R["loyo"] = loyo
    # bank-level top-5%: distinct low-NPL failing banks flagged at least once
    bank = {}
    for s in ["composite", "equity", "zscore", "top2", "pm2", "hyb_z_top2", "hyb_z_sq", "hyb_z_eq", "redflag", "logit_spl", "xgbm"]:
        if s not in G: G[s] = G0.loc[G.index, s] if s in G0 else np.nan
        flag = G.groupby("q")[s].rank(ascending=False, method="first") <= G.groupby("q")[s].transform("count") * 0.05
        bank[s] = {"all": int(G.loc[flag & low, "CERT"].nunique()), "cap": int(G.loc[flag & low & cap, "CERT"].nunique())}
    R["bank_top5"] = bank; R["bank_tot"] = {"all": int(G.loc[low, "CERT"].nunique()), "cap": int(G.loc[low & cap, "CERT"].nunique())}
    out[w] = R
ps = {f"{w}:{d}:{h}": out[w][d]["vs_zscore"][h][3] for w in ("07", "86") for d in ("main", "cap_ge3", "callrep", "callrep_cap_ge3") for h in ("hyb_z_top2", "hyb_z_sq", "hyb_z_eq")}
out["holm_hyb_vs_z"] = M.holm(ps); out["holm_bound"] = 24 * 2 / NB
json.dump(out, open("data/v16_hyb.json", "w"), indent=1, default=float); print("saved")
