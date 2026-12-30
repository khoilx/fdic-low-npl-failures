"""v13b: pooled real-time learner for 2007-13 (all 1986-92 origins + 2007-13 origins up to o-4), and top2_na diagnostics.
Same common sample as fdic_main.py. Output: data/v13_pool.json."""
import json, sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import fdic_main as M
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
A = pd.read_parquet("data/P07.parquet"); B = pd.read_parquet("data/P86.parquet")
feat = [c for c in A.columns if c.startswith("p_") and c in B.columns]
trB = B[~B.assist4]
A["gbm_pool"] = np.nan
for o in sorted(A.q.unique()):
    trA = A[(A.q <= o - 4) & ~A.assist4]
    tr = pd.concat([trB[feat + ["y4"]], trA[feat + ["y4"]]])
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[feat].fillna(50), tr.y4)
    idx = A.q == o; A.loc[idx, "gbm_pool"] = m.predict_proba(A.loc[idx, feat].fillna(50))[:, 1]
    print(o, len(trA), int(trA.y4.sum()), flush=True)
G = A[A[M.COMMON].notna().all(axis=1) | A.assist4].copy()
P = [c for c in G.columns if c.startswith("p_")]
srt = np.sort(G[P].to_numpy(), axis=1); nn = G[P].notna().sum(axis=1).to_numpy()
top2_na = np.array([np.nanmean(r[max(k - 2, 0):k]) if k else np.nan for r, k in zip(srt, nn)])
out = {"n_boot": NB, "features": feat, "top2_na_differs_share": round(float((np.abs(top2_na - G.top2.to_numpy()) > 1e-9).mean()), 4),
       "any_missing_share": round(float(G[P].isna().any(axis=1).mean()), 4)}
sc = ["composite", "equity", "zscore", "xgbm", "gbm_t", "logit_spl", "gbm_pool", "top2", "cnt90", "redflag"]
rf = ["gbm_pool", "composite", "zscore"]
surv = G.y4 == 0; low = G.low; cap = G.eq_ta >= 0.03
out["main"] = M.design(G, low, surv, NB, 7101, scores=sc, refs=rf)
out["cap_ge3"] = M.design(G, low & cap, surv & cap, NB, 7102, scores=sc, refs=rf)
out["matched"] = M.design(G, low, surv & (G.p_npl < 75), NB, 7103, scores=sc, refs=rf)
out["capture"] = M.capture(G, scores=sc); out["capture_cap_ge3"] = M.capture(G, scores=sc, mask=cap)
json.dump(out, open("data/v13_pool.json", "w"), indent=1)
print(out["top2_na_differs_share"], out["any_missing_share"], out["main"]["auc"], out["main"]["vs_gbm_pool"]["top2"], out["cap_ge3"]["vs_gbm_pool"]["top2"])
