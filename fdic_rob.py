import pandas as pd, numpy as np, json
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
G = pd.read_parquet("data/G.parquet"); rng = np.random.default_rng(3)
SIGN = ["eq_ta","t1lev","npl","pd30","nco","ore","res","roa","nim","liq","bro","ltd","core","oa"]
AQ = ["npl","pd30","nco","ore","res"]
G["comp_noAQ"] = G[["p_"+c for c in SIGN if c not in AQ]].mean(axis=1)
G["comp_noNPL"] = G[["p_"+c for c in SIGN if c != "npl"]].mean(axis=1)
G["camels_noA"] = G[["c_C","c_E","c_L"]].mean(axis=1)
G["comp_oneC"] = G[["p_"+c for c in SIGN if c != "t1lev"]].mean(axis=1)
feat = ["p_"+c for c in SIGN]
# GBM failure model, expanding window (compensatory-agnostic flexible learner)
out = []
for o, g in G.groupby("q"):
    tr = G[G.q <= o - 4]
    if tr.y4.sum() >= 10:
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0, class_weight="balanced").fit(tr[feat].fillna(50), tr.y4)
        G.loc[g.index, "gbm"] = m.predict_proba(g[feat].fillna(50))[:, 1]
        trl = tr[(tr.y4 == 0) | (tr.p_npl < 75)]        # logit trained on low-NPL failure profile
        if (trl.y4 == 1).sum() >= 10:
            G.loc[g.index, "logit_low"] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(trl[feat].fillna(50), trl.y4).predict_proba(g[feat].fillna(50))[:, 1]
SC = ["composite","comp_noNPL","comp_noAQ","comp_oneC","camels","camels_noA","logit","logit_low","gbm","zscore","equity","weakest","weakest_noC","redflag","iforest"]
G["low_ok_fail"] = (G.y4 == 1) & (G.p_npl < 75)
G["thick_fail"] = (G.y4 == 1) & (G.p_eq_ta < 75)              # failures whose capital looked normal
G["prof_fail"] = (G.y4 == 1) & (G.p_roa < 75)                 # failures whose earnings looked normal
designs = {
 "lowNPL_vs_all": (G.low_ok_fail, G.y4 == 0),
 "lowNPL_vs_lowNPLsurv": (G.low_ok_fail, (G.y4 == 0) & (G.p_npl < 75)),     # placebo-matched negatives
 "lowEQUITY_vs_all": (G.thick_fail, G.y4 == 0),
 "lowROAok_vs_all": (G.prof_fail, G.y4 == 0)}
res = {}; banks = G.CERT.unique()
for nm, (pos, neg) in designs.items():
    sub = G[pos | neg]; y = pos[sub.index].astype(int)
    r = {"n_pos_obs": int(y.sum()), "n_pos_banks": int(sub[y == 1].CERT.nunique())}
    # pooled AUC on within-origin percentiles, bank-clustered bootstrap (resample banks)
    P = {s: sub.groupby("q")[s].rank(pct=True) for s in SC}
    base = {s: roc_auc_score(y[P[s].notna()], P[s][P[s].notna()]) for s in SC}
    cert = sub.CERT.to_numpy(); ub = np.unique(cert); idx = {b: np.where(cert == b)[0] for b in ub}
    posb = np.unique(cert[y.to_numpy() == 1]); negb = np.setdiff1d(ub, posb)
    bs = {s: [] for s in SC}
    for _ in range(300):
        pick = np.r_[rng.choice(posb, len(posb)), rng.choice(negb, min(len(negb), 3000))]
        ii = np.concatenate([idx[b] for b in pick]); yy = y.to_numpy()[ii]
        for s in SC:
            v = P[s].to_numpy()[ii]; ok = ~np.isnan(v)
            bs[s].append(roc_auc_score(yy[ok], v[ok]))
    for s in SC:
        r[s] = round(base[s], 3)
        if s != "composite":
            dd = np.array(bs[s]) - np.array(bs["composite"]); r[s + "-comp"] = (round(base[s] - base["composite"], 3), round(float(np.percentile(dd, 2.5)), 3), round(float(np.percentile(dd, 97.5)), 3))
        if s not in ("weakest",):
            dw = np.array(bs["weakest"]) - np.array(bs[s]); r["weakest-" + s] = (round(base["weakest"] - base[s], 3), round(float(np.percentile(dw, 2.5)), 3), round(float(np.percentile(dw, 97.5)), 3))
    res[nm] = r; print(nm, {k: v for k, v in r.items() if not isinstance(v, tuple)})
# operating cost: precision at top 5% and combined screen composite + weakest-link override (weakest >= 99th pct)
cost = {}
for o, g in G.groupby("q"):
    n = len(g); k = int(round(.05 * n))
    for s in ["composite", "weakest", "redflag", "iforest"]:
        top = g[s].rank(ascending=False, method="first") <= k
        cost.setdefault(s, []).append((g.y4[top].mean(), g.low_ok_fail[top].sum() / max(1, g.low_ok_fail.sum()) if g.low_ok_fail.sum() else np.nan))
    ovr = g.weakest.rank(pct=True) >= .99
    comb = ovr.astype(float) * 1000 + g.composite.rank(pct=True)
    top = comb.rank(ascending=False, method="first") <= k
    cost.setdefault("composite+WLoverride", []).append((g.y4[top].mean(), g.low_ok_fail[top].sum() / max(1, g.low_ok_fail.sum()) if g.low_ok_fail.sum() else np.nan))
res["cost"] = {s: dict(precision5=round(float(np.nanmean([a for a, b in v])), 3), lowNPL_recall5=round(float(np.nanmean([b for a, b in v])), 3)) for s, v in cost.items()}
res["base_rate"] = round(float(G.y4.mean()), 4)
res["missing_share"] = round(float(G[feat].isna().mean().mean()), 4)
# distribution of low-NPL positives by origin
res["lowNPL_by_origin"] = G[G.low_ok_fail].groupby(G.q.astype(str)).size().to_dict()
print(res["cost"], res["base_rate"], res["missing_share"]); print(res["lowNPL_by_origin"])
json.dump(res, open("data/rob.json", "w"), indent=1, default=str)
for nm in res:
    if nm in designs: print(nm, {k: v for k, v in res[nm].items() if isinstance(v, tuple) and k.startswith("weakest-") or k in ("redflag-comp","comp_noAQ-comp","comp_noNPL-comp","iforest-comp")})
