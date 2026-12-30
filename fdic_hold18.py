"""v18 out-of-period holdout: failures 2015-2026, origins 2014Q4-2025Q3, every screen fixed in advance (no parameter is
re-estimated on this period except the boosting benchmark, which is trained only on the two earlier waves).
Output: data/v18_hold.json."""
import json, sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import fdic_panel as FP, fdic_main as M
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
a = pd.read_parquet("data/fin_2005_2014.parquet"); a = a[a.REPDTE.astype(str) >= "20120101"]
C = pd.read_parquet("data/class.parquet"); a = a.merge(C[["CERT", "REPDTE", "BKCLASS"]].drop_duplicates(["CERT", "REPDTE"]), on=["CERT", "REPDTE"], how="left")
b = pd.read_parquet("data/fin_2015_2018_2025.parquet"); c = pd.read_parquet("data/fin_2019_2024.parquet")
X = pd.concat([a, b, c], ignore_index=True); X = X.drop(columns=[k for k in ("ID",) if k in X]).drop_duplicates(["CERT", "REPDTE"])
X.to_parquet("data/fin_2012_2026.parquet")
O = [p for p in pd.period_range("2014Q4", "2025Q3", freq="Q")]
D, feat = FP.build("data/fin_2012_2026.parquet", pd.Period("2012Q1", "Q"), O, drop_rule=False)
D = D[D.q.isin(O)].copy()
P = [c for c in D.columns if c.startswith("p_")]
D["pm2"] = np.sqrt(np.nanmean((D[P].to_numpy() / 100) ** 2, axis=1))
pr = lambda s: D.groupby("q")[s].rank(pct=True)
D["hyb_z_top2"] = (pr("zscore") + pr("top2")) / 2; D["hyb_z_eq"] = (pr("zscore") + pr("equity")) / 2
D["hyb_z_sq"] = (pr("zscore") + pr("pm2")) / 2
# boosting trained on both earlier waves only (frozen)
A = pd.read_parquet("data/P07.parquet"); B = pd.read_parquet("data/P86.parquet")
cf = [f for f in feat if f in A.columns and f in B.columns]
tr = pd.concat([A[~A.assist4][cf + ["y4"]], B[~B.assist4][cf + ["y4"]]])
D["gbm_hist"] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cf].fillna(50), tr.y4).predict_proba(D[cf].fillna(50))[:, 1]
D["low"] = (D.y4 == 1) & (D.p_npl < 75)
SC = ["composite", "equity", "zscore", "top2", "pm2", "hyb_z_top2", "hyb_z_eq", "hyb_z_sq", "gbm_hist"]
M.COMMON = SC
D = D[D[SC].notna().all(axis=1) | D.assist4]
surv = D.y4 == 0; cap = D.eq_ta >= 0.03
out = {"n_boot": NB, "origins": [str(O[0]), str(O[-1])], "n_origins": len(O), "obs": int((~D.assist4).sum())}
F = D[(D.y4 == 1) & ~D.assist4]
out["fail_banks"] = int(F.CERT.nunique()); out["fail_obs"] = len(F)
out["low_banks"] = int(F[F.low].CERT.nunique()); out["low_obs"] = int(F.low.sum())
out["low_cap_banks"] = int(F[F.low & cap].CERT.nunique())
rf = ["zscore", "hyb_z_eq", "top2"]
for k, (p, n, s) in {"all_fail": (D.y4 == 1, surv, 1), "low": (D.low, surv, 2), "low_cap_ge3": (D.low & cap, surv & cap, 3)}.items():
    if p.sum() == 0: continue
    out[k] = M.design(D, p, n, NB, 18000 + s, scores=SC, refs=rf); print(k, out[k]["n_pos_banks"], out[k]["auc"], flush=True)
# last report before failure: within-quarter rank percent (illustration, per bank)
last = F.sort_values("q").groupby("CERT").tail(1)
rk = {s: D.groupby("q")[s].rank(ascending=False, pct=True) * 100 for s in SC}
out["last_top_pct_median"] = {s: round(float(rk[s].loc[last.index].median()), 1) for s in SC}
out["last_in_top5"] = {s: int((rk[s].loc[last.index] <= 5).sum()) for s in SC}
out["last_in_top10"] = {s: int((rk[s].loc[last.index] <= 10).sum()) for s in SC}
out["last_n"] = len(last); out["last_lownpl"] = int(last.low.sum())
out["fail_years"] = {str(k): int(v) for k, v in last.fq.dt.year.value_counts().sort_index().items()}
json.dump(out, open("data/v18_hold.json", "w"), indent=1, default=float); print(json.dumps({k: v for k, v in out.items() if k not in ("all_fail", "low", "low_cap_ge3")}))
