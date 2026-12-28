import pandas as pd, numpy as np, json
from scipy.stats import rankdata
G = pd.read_parquet("data/G.parquet"); rng = np.random.default_rng(2027); NB = 2000
SIGN = ["eq_ta","t1lev","npl","pd30","nco","ore","res","roa","nim","liq","bro","ltd","core","oa"]; Pm = G[["p_"+c for c in SIGN]]
G["redflag_nt"] = Pm.max(axis=1); G["cnt90"] = (Pm >= 90).sum(axis=1) + G.composite/1000; G["cnt90_nt"] = (Pm >= 90).sum(axis=1).astype(float)
G["top2"] = np.sort(Pm.fillna(50).to_numpy(), axis=1)[:, -2:].mean(axis=1)
G["low_ok_fail"] = (G.y4 == 1) & (G.p_npl < 75)
def auc(y, v):
    ok = ~np.isnan(v); y, v = y[ok], v[ok]; n1 = y.sum(); n0 = len(y) - n1
    r = rankdata(v); return (r[y == 1].sum() - n1*(n1+1)/2) / (n1*n0)
def analyse(pos, neg, SC, nb):
    sub = G[pos | neg]; y = pos[sub.index].to_numpy().astype(int)
    P = {s: sub.groupby("q")[s].rank(pct=True).to_numpy() for s in SC}   # ties get average ranks
    base = {s: auc(y, P[s]) for s in SC}
    cert = sub.CERT.to_numpy(); ub, inv = np.unique(cert, return_inverse=True)
    order = np.argsort(inv); st = np.searchsorted(inv[order], np.arange(len(ub))); en = np.r_[st[1:], len(inv)]
    idx = [order[a:b] for a, b in zip(st, en)]; posb = np.unique(inv[y == 1]); negb = np.setdiff1d(np.arange(len(ub)), posb)
    bs = {s: np.empty(nb) for s in SC}
    for i in range(nb):
        ii = np.concatenate([idx[b] for b in np.r_[rng.choice(posb, len(posb)), rng.choice(negb, len(negb))]])
        for s in SC: bs[s][i] = auc(y[ii], P[s][ii])
    out = {s: round(base[s], 3) for s in SC}
    for s in SC[1:]:
        dd = bs[s] - bs["composite"]; out[s+"-comp"] = [round(base[s]-base["composite"], 3), round(float(np.percentile(dd, 2.5)), 3), round(float(np.percentile(dd, 97.5)), 3)]
    return out, {s: bs[s] - bs["composite"] for s in SC[1:]}, {s: base[s]-base["composite"] for s in SC[1:]}
SC = ["composite", "redflag", "redflag_nt", "cnt90", "cnt90_nt", "top2"]
res = {}
res["tie_main"], ddF, bF = analyse(G.low_ok_fail, G.y4 == 0, SC, NB); print(res["tie_main"], flush=True)
res["tie_matched"], _, _ = analyse(G.low_ok_fail, (G.y4 == 0) & (G.p_npl < 75), SC, NB); print(res["tie_matched"], flush=True)
X = pd.read_parquet("data/fin_2005_2014.parquet", columns=["CERT","REPDTE"]); X["q"] = pd.to_datetime(X.REPDTE.astype(str)).dt.to_period("Q")
G["lastq"] = G.CERT.map(X.groupby("CERT").q.max()); fcert = set(pd.read_parquet("data/failures.parquet").CERT)
G["exit4"] = (~G.CERT.isin(fcert)) & (G.lastq > G.q) & (G.lastq <= G.q + 4) & (G.lastq < pd.Period("2014Q4","Q"))
negE = (G.y4 == 0) & ~G.exit4 & ~G.CERT.isin(fcert)
SCp = ["composite", "redflag", "cnt90", "top2", "weakest"]
_, ddF2, bF2 = analyse(G.low_ok_fail, G.y4 == 0, SCp, NB)
res["placebo_lowNPL_exit"], ddE, bE = analyse(G.exit4 & (G.p_npl < 75), negE, SCp, NB)
did = {}
for s in SCp[1:]:
    d = ddF2[s] - ddE[s]; did[s] = [round(bF2[s]-bE[s], 3), round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]
res["placebo_did"] = did; print(res["placebo_lowNPL_exit"], did)
res["lowNPL_by_origin"] = G[G.low_ok_fail].groupby(G.q.astype(str)).size().to_dict()
json.dump(res, open("data/v5_w2add.json", "w"), indent=1)
