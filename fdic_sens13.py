"""v13 sensitivity: Z-score from de-cumulated quarterly ROA; missing-percentile rules; scores without Tier 1.
Same common evaluation sample as fdic_main.py. Output: data/v13_sens.json."""
import json, sys, numpy as np, pandas as pd
import fdic_main as M
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
FIN = {"07": "data/fin_2005_2014.parquet", "86": "data/fin_1984_1995.parquet"}
out = {"n_boot": NB}
for w, seed in (("07", 7013), ("86", 8613)):
    G = pd.read_parquet(f"data/P{w}.parquet")
    G = G[G[M.COMMON].notna().all(axis=1) | G.assist4].copy()
    X = pd.read_parquet(FIN[w], columns=["CERT", "REPDTE", "NETINC", "ASSET"])
    X["q"] = pd.to_datetime(X.REPDTE.astype(str)).dt.to_period("Q"); X = X.sort_values(["CERT", "q"])
    prev = X.groupby("CERT").NETINC.shift(); pq = X.groupby("CERT").q.shift()
    same = (pq.notna()) & (X.q.dt.quarter > 1) & (pq == X.q - 1)
    first = X.q.dt.quarter == 1
    netq = np.where(first, X.NETINC, np.where(same, X.NETINC - prev, np.nan))
    X["roaq"] = 400 * netq / X.ASSET.where(X.ASSET > 0)          # annualised quarterly ROA, percent
    X["sdq"] = X.groupby("CERT").roaq.transform(lambda s: s.rolling(8, min_periods=4).std())
    G = G.merge(X[["CERT", "q", "roaq", "sdq"]].drop_duplicates(["CERT", "q"]), on=["CERT", "q"], how="left")
    G["zscore_q"] = -((G.roaq + 100 * G.eq_ta) / G.sdq.replace(0, np.nan))
    G["zscore_q"] = G.zscore_q.fillna(G.zscore_q.groupby(G.q).transform("median"))   # keep the common sample
    P = [c for c in G.columns if c.startswith("p_")]
    srt = np.sort(G[P].to_numpy(), axis=1)                          # NaN sorted last
    nn = G[P].notna().sum(axis=1).to_numpy()
    G["top2_na"] = [np.nanmean(r[max(k - 2, 0):k]) if k else np.nan for r, k in zip(srt, nn)]
    P1 = [c for c in P if c != "p_t1lev"]
    G["composite_not1"] = G[P1].mean(axis=1)
    G["top2_not1"] = np.sort(G[P1].fillna(50).to_numpy(), axis=1)[:, -2:].mean(axis=1)
    G["cnt90_not1"] = (G[P1] >= 90).sum(axis=1) + G.composite_not1 / 1000
    sc = ["composite", "equity", "zscore", "zscore_q", "top2", "top2_na", "cnt90", "composite_not1", "top2_not1", "cnt90_not1"]
    rf = ["composite", "equity", "zscore", "zscore_q", "composite_not1"]
    surv = G.y4 == 0; low = G.low; cap = G.eq_ta >= 0.03; sa = G.BKCLASS.isin(["SA", "SL"])
    R = {"zq_missing_filled": int(G.sdq.isna().sum()), "corr_z_zq": round(float(G[["zscore", "zscore_q"]].corr(method="spearman").iloc[0, 1]), 3)}
    R["main"] = M.design(G, low, surv, NB, seed, scores=sc, refs=rf)
    R["cap_ge3"] = M.design(G, low & cap, surv & cap, NB, seed + 1, scores=sc, refs=rf)
    if (low & sa).sum() > 50: R["sa"] = M.design(G, low & sa, surv & sa, NB // 2, seed + 2, scores=sc, refs=rf)
    R["capture"] = M.capture(G, scores=sc); R["capture_cap_ge3"] = M.capture(G, scores=sc, mask=cap)
    out[w] = R; print(w, R["corr_z_zq"], R["main"]["auc"], flush=True)
json.dump(out, open("data/v13_sens.json", "w"), indent=1); print("saved")
