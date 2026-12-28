import pandas as pd, numpy as np, json, sys
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
G = pd.read_parquet("data/G.parquet"); rng = np.random.default_rng(2026)
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SIGN = ["eq_ta","t1lev","npl","pd30","nco","ore","res","roa","nim","liq","bro","ltd","core","oa"]
feat = ["p_"+c for c in SIGN]; Pm = G[feat]
G["comp_noNPL"] = G[["p_"+c for c in SIGN if c != "npl"]].mean(axis=1)
G["sqmean"] = ((Pm/100)**2).mean(axis=1)                       # tail-weighted compensatory
G["cnt90"] = (Pm >= 90).sum(axis=1) + G.composite/1000           # count of extreme ratios
G["top2"] = np.sort(Pm.fillna(50).to_numpy(), axis=1)[:, -2:].mean(axis=1)   # mean of two worst
for c in ["bro", "core", "roa", "eq_ta"]: G["only_"+c] = G["p_"+c]
# supervised: expanding, unweighted; logit with redflag as extra feature
F2 = feat + ["redflag"]
for o, g in G.groupby("q"):
    tr = G[G.q <= o - 4]
    if tr.y4.sum() >= 10:
        G.loc[g.index, "logit_nb"] = LogisticRegression(max_iter=3000).fit(tr[feat].fillna(50), tr.y4).predict_proba(g[feat].fillna(50))[:, 1]
        G.loc[g.index, "gbm"] = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(tr[feat].fillna(50), tr.y4).predict_proba(g[feat].fillna(50))[:, 1]
        G.loc[g.index, "logit_rf"] = LogisticRegression(max_iter=3000).fit(tr[F2].fillna(50), tr.y4).predict_proba(g[F2].fillna(50))[:, 1]
# out-of-time models: trained once on origins 2008Q1-2010Q4 (outcomes known by 2011Q4), scored on 2011Q4-2012Q4
# and a back-cast check trained on 2009Q1-2012Q4 scored on 2006Q4-2008Q4 (not real-time; ample-data upper bound)
def fitpred(trm, tem, nm):
    tr, te = G[trm], G[tem]
    m1 = LogisticRegression(max_iter=3000).fit(tr[feat].fillna(50), tr.y4)
    m2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[feat].fillna(50), tr.y4)
    G.loc[te.index, nm+"_logit"] = m1.predict_proba(te[feat].fillna(50))[:, 1]
    G.loc[te.index, nm+"_gbm"] = m2.predict_proba(te[feat].fillna(50))[:, 1]
q = G.q
fitpred((q >= pd.Period("2008Q1","Q")) & (q <= pd.Period("2010Q4","Q")), q >= pd.Period("2011Q4","Q"), "oot")
fitpred(q >= pd.Period("2009Q1","Q"), q <= pd.Period("2008Q4","Q"), "back")
G["low_ok_fail"] = (G.y4 == 1) & (G.p_npl < 75)

def auc(y, v):
    ok = ~np.isnan(v); y, v = y[ok], v[ok]; n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(v); return (r[y == 1].sum() - n1*(n1+1)/2) / (n1*n0)
def analyse(pos, neg, SC, nb, mask=None):
    keep = pos | neg
    if mask is not None: keep &= mask
    sub = G[keep]; y = pos[sub.index].to_numpy().astype(int)
    P = {s: sub.groupby("q")[s].rank(pct=True).to_numpy() for s in SC}
    out = {"n_pos_obs": int(y.sum()), "n_pos_banks": int(sub.CERT[y == 1].nunique())}
    base = {s: auc(y, P[s]) for s in SC}
    cert = sub.CERT.to_numpy(); ub, inv = np.unique(cert, return_inverse=True)
    order = np.argsort(inv); starts = np.searchsorted(inv[order], np.arange(len(ub)))
    ends = np.r_[starts[1:], len(inv)]; idx = [order[a:b] for a, b in zip(starts, ends)]
    posb = np.unique(inv[y == 1]); negb = np.setdiff1d(np.arange(len(ub)), posb)
    bs = {s: np.empty(nb) for s in SC}
    for i in range(nb):
        pick = np.r_[rng.choice(posb, len(posb)), rng.choice(negb, len(negb))]
        ii = np.concatenate([idx[b] for b in pick]); yy = y[ii]
        for s in SC: bs[s][i] = auc(yy, P[s][ii])
    for s in SC:
        out[s] = round(base[s], 3)
        if s != "composite":
            dd = bs[s] - bs["composite"]
            p = min(1.0, 2*min((dd <= 0).mean(), (dd >= 0).mean()))
            out[s+"-comp"] = [round(base[s]-base["composite"], 3), round(float(np.percentile(dd, 2.5)), 3), round(float(np.percentile(dd, 97.5)), 3), round(p, 4)]
        if s not in ("redflag", "composite"):
            dd = bs["redflag"] - bs[s]
            out["redflag-"+s] = [round(base["redflag"]-base[s], 3), round(float(np.percentile(dd, 2.5)), 3), round(float(np.percentile(dd, 97.5)), 3)]
    return out
def holm(d, keys):
    ps = sorted([(d[k][3], k) for k in keys]); m = len(ps); adj = {}; run = 0
    for i, (p, k) in enumerate(ps): run = max(run, min(1, (m-i)*p)); adj[k] = round(run, 4)
    return adj
NB4 = max(40, NB//4)
res = {"seed": 2026, "n_boot": NB, "neg_cap_banks": "none"}
SC = ["composite","comp_noNPL","camels","logit","logit_nb","logit_rf","gbm","zscore","sqmean","cnt90","top2","only_bro","only_core","only_roa","only_eq_ta","weakest","redflag","iforest"]
designs = {"lowNPL_vs_all": (G.low_ok_fail, G.y4 == 0), "lowNPL_vs_lowNPLsurv": (G.low_ok_fail, (G.y4 == 0) & (G.p_npl < 75)),
           "lowNPL50_vs_all": ((G.y4 == 1) & (G.p_npl < 50), G.y4 == 0), "all_fail_vs_all": (G.y4 == 1, G.y4 == 0)}
for nm, (pos, neg) in designs.items():
    r = analyse(pos, neg, SC, NB if nm.startswith("lowNPL_") else NB4)
    r["holm"] = holm(r, [s+"-comp" for s in SC if s != "composite"]); res[nm] = r
    print(nm, r["n_pos_banks"], {s: r[s] for s in SC}, flush=True)
# out-of-time windows (same positives restricted to the test windows)
for nm, m, SCo in [("oot_2011Q4_2012Q4", G.q >= pd.Period("2011Q4","Q"), ["composite","oot_logit","oot_gbm","logit_nb","weakest","redflag","sqmean"]),
                   ("back_2006Q4_2008Q4", G.q <= pd.Period("2008Q4","Q"), ["composite","back_logit","back_gbm","logit_nb","weakest","redflag","sqmean"])]:
    for tg, pos in (("lowNPL", G.low_ok_fail), ("all", G.y4 == 1)):
        res[nm+"|"+tg] = analyse(pos, G.y4 == 0, SCo, NB4, mask=m); print(nm, tg, res[nm+"|"+tg], flush=True)
# leave-one-year-out (origin year), primary design
loyo = {}
for yr in range(2007, 2013):
    m = G.q.dt.year != yr
    r = analyse(G.low_ok_fail, G.y4 == 0, ["composite","redflag","weakest","sqmean","logit"], max(40, NB//6), mask=m)
    loyo[yr] = {k: r[k] for k in ["n_pos_banks","composite","redflag","redflag-comp","weakest-comp","sqmean-comp"]}; print(yr, loyo[yr], flush=True)
res["loyo"] = loyo
# placebo outcome: non-failure exit (bank leaves the call-report panel within 4 quarters, not failed, before 2014Q1)
X = pd.read_parquet("data/fin_2005_2014.parquet", columns=["CERT","REPDTE"]); X["q"] = pd.to_datetime(X.REPDTE.astype(str)).dt.to_period("Q")
last = X.groupby("CERT").q.max(); G["lastq"] = G.CERT.map(last); failed = G.groupby("CERT").y4.transform("max") > 0
fq_any = pd.read_parquet("data/failures.parquet"); fcert = set(fq_any.CERT)
G["exit4"] = (~G.CERT.isin(fcert)) & (G.lastq > G.q) & (G.lastq <= G.q + 4) & (G.lastq < pd.Period("2014Q4","Q"))
G["exit_lowNPL"] = G.exit4 & (G.p_npl < 75)
res["placebo_exit_all"] = analyse(G.exit4, (G.y4 == 0) & ~G.exit4 & ~G.CERT.isin(fcert), ["composite","redflag","weakest","sqmean","logit"], NB4)
res["placebo_exit_lowNPL"] = analyse(G.exit_lowNPL, (G.y4 == 0) & ~G.exit4 & ~G.CERT.isin(fcert), ["composite","redflag","weakest","sqmean","logit"], NB4)
print("placebo", res["placebo_exit_all"], res["placebo_exit_lowNPL"], flush=True)
# pooled top-5% screen with bank-clustered CIs
rows = []
for o, g in G.groupby("q"):
    k = int(round(.05*len(g)))
    for s in ["composite","logit","logit_nb","sqmean","cnt90","weakest","redflag","iforest"]:
        top = (g[s].rank(ascending=False, method="first") <= k)
        rows.append(pd.DataFrame({"s": s, "CERT": g.CERT, "flag": top, "fail": g.y4, "low": g.low_ok_fail}))
TT = pd.concat(rows); TT["hit"] = TT.flag & (TT.fail == 1); TT["lowhit"] = TT.flag & TT.low
cost = {}
for s, d in TT.groupby("s"):
    B = d.groupby("CERT")[["flag","hit","low","lowhit"]].sum().to_numpy(float); nB = len(B)
    est = B.sum(0); bsr = []
    for _ in range(NB//2):
        b = B[rng.integers(0, nB, nB)].sum(0); bsr.append((b[1]/b[0], b[3]/max(b[2], 1)))
    bsr = np.array(bsr)
    cost[s] = dict(flags=int(est[0]), fail_hits=int(est[1]), precision=round(est[1]/est[0], 3), prec_ci=[round(x, 3) for x in np.percentile(bsr[:, 0], [2.5, 97.5])],
                   lowNPL_pos=int(est[2]), lowNPL_hits=int(est[3]), lowNPL_recall=round(est[3]/est[2], 3), rec_ci=[round(x, 3) for x in np.percentile(bsr[:, 1], [2.5, 97.5])])
res["cost_pooled"] = cost; print(cost)
json.dump(res, open("data/v5_w2.json", "w"), indent=1, default=str)
