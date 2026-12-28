# Added after the pre-specified plan (secondary): cross-wave forward test and override screens
import pandas as pd, numpy as np, json
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
rng = np.random.default_rng(77); NB = 1000
A = pd.read_parquet("data/G90.parquet"); B = pd.read_parquet("data/G.parquet")
SIGN = ["eq_ta","t1lev","npl","nco","ore","res","roa","nim","liq","bro","ltd","core","oa"]; feat = ["p_"+c for c in SIGN]   # pd30 unavailable before 1991
for G in (A, B):
    Pm = G[["p_"+c for c in SIGN + (["pd30"] if "p_pd30" in G else [])]]
    G["cnt90"] = (Pm >= 90).sum(axis=1) + G.composite/1000; G["top2"] = np.sort(Pm.fillna(50).to_numpy(), axis=1)[:, -2:].mean(axis=1)
    G["low"] = (G.y4 == 1) & (G.p_npl < 75)
def fit(tr, te, nm):
    te[nm+"_logit"] = LogisticRegression(max_iter=3000).fit(tr[feat].fillna(50), tr.y4).predict_proba(te[feat].fillna(50))[:, 1]
    te[nm+"_gbm"] = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(tr[feat].fillna(50), tr.y4).predict_proba(te[feat].fillna(50))[:, 1]
fit(A, B, "x"); fit(B, A, "x")
def auc(y, v):
    ok = ~np.isnan(v); y, v = y[ok], v[ok]; n1 = y.sum(); n0 = len(y) - n1; r = rankdata(v); return (r[y == 1].sum() - n1*(n1+1)/2) / (n1*n0)
def analyse(G, pos, neg, SC, ref, nb):
    sub = G[pos | neg]; y = pos[sub.index].to_numpy().astype(int)
    P = {s: sub.groupby("q")[s].rank(pct=True).to_numpy() for s in SC}; base = {s: auc(y, P[s]) for s in SC}
    cert = sub.CERT.to_numpy(); ub, inv = np.unique(cert, return_inverse=True)
    order = np.argsort(inv); st = np.searchsorted(inv[order], np.arange(len(ub))); en = np.r_[st[1:], len(inv)]
    idx = [order[a:b] for a, b in zip(st, en)]; posb = np.unique(inv[y == 1]); negb = np.setdiff1d(np.arange(len(ub)), posb)
    bs = {s: np.empty(nb) for s in SC}
    for i in range(nb):
        ii = np.concatenate([idx[b] for b in np.r_[rng.choice(posb, len(posb)), rng.choice(negb, len(negb))]])
        for s in SC: bs[s][i] = auc(y[ii], P[s][ii])
    o = {s: round(base[s], 3) for s in SC}
    for s in SC:
        if s != ref: dd = bs[s] - bs[ref]; o[s+"-"+ref] = [round(base[s]-base[ref], 3), round(float(np.percentile(dd, 2.5)), 3), round(float(np.percentile(dd, 97.5)), 3)]
    return o
SC = ["x_gbm", "x_logit", "composite", "cnt90", "top2", "redflag", "weakest"]
res = {"train86_test06_low": analyse(B, B.low, B.y4 == 0, SC, "x_gbm", NB), "train06_test86_low": analyse(A, A.low, A.y4 == 0, SC, "x_gbm", NB),
       "train86_test06_all": analyse(B, B.y4 == 1, B.y4 == 0, SC, "x_gbm", NB // 4), "train06_test86_all": analyse(A, A.y4 == 1, A.y4 == 0, SC, "x_gbm", NB // 4)}
print(res, flush=True)
# override screens: composite (or cross-trained boosting) with banks at/above the 99th pct of weakest-link, or with >=3 percentiles >=90, moved to the top
def cost(G):
    rows = []
    for o, g in G.groupby("q"):
        k = int(round(.05 * len(g))); r = lambda v: v.rank(ascending=False, method="first") <= k
        cand = {"composite": g.composite, "weakest": g.weakest, "composite+WL99": (g.weakest.rank(pct=True) >= .99) * 1000 + g.composite.rank(pct=True),
                "composite+CNT3": ((g.cnt90 // 1) >= 3) * 1000 + g.composite.rank(pct=True), "x_gbm": g.x_gbm, "x_gbm+WL99": (g.weakest.rank(pct=True) >= .99) * 1000 + g.x_gbm.rank(pct=True)}
        for s, v in cand.items(): rows.append(pd.DataFrame({"s": s, "CERT": g.CERT, "flag": r(v), "fail": g.y4, "low": g.low}))
    TT = pd.concat(rows); TT["hit"] = TT.flag & (TT.fail == 1); TT["lowhit"] = TT.flag & TT.low; out = {}
    for s, d in TT.groupby("s"):
        M = d.groupby("CERT")[["flag", "hit", "low", "lowhit"]].sum().to_numpy(float); e = M.sum(0); bb = []
        for _ in range(1000): b = M[rng.integers(0, len(M), len(M))].sum(0); bb.append((b[1]/b[0], b[3]/b[2]))
        bb = np.array(bb)
        out[s] = dict(flags=int(e[0]), precision=round(e[1]/e[0], 3), prec_ci=[round(x, 3) for x in np.percentile(bb[:, 0], [2.5, 97.5])], lowNPL_hits=int(e[3]), lowNPL_pos=int(e[2]),
                      recall=round(e[3]/e[2], 3), rec_ci=[round(x, 3) for x in np.percentile(bb[:, 1], [2.5, 97.5])])
    return out
res["cost06"] = cost(B); res["cost86"] = cost(A); print(res["cost06"], res["cost86"])
json.dump(res, open("data/cross.json", "w"), indent=1)
