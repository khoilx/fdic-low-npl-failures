# 1986-1992 confirmation: same ratios, scores and evaluation as fdic_an.py / fdic_v3.py / fdic_v4add.py (see prereg_v5_1986_1992.md)
import pandas as pd, numpy as np, json
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(1990); NB = 2000
X = pd.read_parquet("data/fin_1984_1995.parquet"); F = pd.read_parquet("data/failures.parquet")
X["q"] = pd.to_datetime(X.REPDTE.astype(str)).dt.to_period("Q"); F["fq"] = pd.to_datetime(F.FAILDATE).dt.to_period("Q")
F = F.sort_values("fq"); F = F[F.fq >= pd.Period("1984Q1", "Q")].drop_duplicates("CERT")
X = X.merge(F[["CERT", "fq"]], on="CERT", how="left"); X = X[(X.fq.isna()) | (X.q < X.fq)]; X = X[X.ASSET > 0].copy()
d = lambda a, b: a / X[b].replace(0, np.nan); L = X.LNLSGR.replace(0, np.nan); qn = X.q.dt.quarter
R = pd.DataFrame({"eq_ta": d(X.EQ, "ASSET"), "t1lev": X.RBC1AAJ.where(X.RBC1AAJ != 0), "npl": X.NCLNLS / L, "pd30": X.P3LNLS / L, "nco": X.NTLNLS / L * 4 / qn,
 "ore": d(X.ORE, "ASSET"), "res": X.LNATRES / L, "roa": X.ROA, "nim": X.NIMY, "liq": (X.CHBAL + X.SC) / X.ASSET, "bro": d(X.BRO, "DEP"),
 "ltd": d(X.LNLSGR, "DEP"), "core": d(X.COREDEP, "ASSET"), "oa": d(X.OA, "ASSET")}).replace([np.inf, -np.inf], np.nan)
SIGN = {"eq_ta": -1, "t1lev": -1, "npl": 1, "pd30": 1, "nco": 1, "ore": 1, "res": 1, "roa": -1, "nim": -1, "liq": -1, "bro": 1, "ltd": 1, "core": -1, "oa": 1}
COMP = {"C": ["eq_ta", "t1lev"], "A": ["npl", "pd30", "nco", "ore", "res"], "E": ["roa", "nim"], "L": ["liq", "bro", "ltd", "core"]}
D = pd.concat([X[["CERT", "q", "fq", "ASSET"]].reset_index(drop=True), R.reset_index(drop=True)], axis=1)
D = D[D.q >= pd.Period("1985Q1", "Q")]
ORIG = [pd.Period(f"{y}Q{k}", "Q") for y in range(1986, 1993) for k in (1, 2, 3, 4)][3:]
avail = D[D.q.isin(ORIG)].groupby("q")[list(SIGN)].apply(lambda g: g.notna().mean())
dropped = [c for c in SIGN if (avail[c] < 0.5).any()]; print("availability min by ratio", avail.min().round(2).to_dict(), "dropped", dropped, flush=True)
SG = {c: s for c, s in SIGN.items() if c not in dropped}; CP = {k: [c for c in v if c in SG] for k, v in COMP.items()}; CP = {k: v for k, v in CP.items() if v}
for c, s in SG.items(): D["p_" + c] = (s * D[c]).groupby(D.q).rank(pct=True) * 100
for k, cs in CP.items(): D["c_" + k] = D[["p_" + c for c in cs]].mean(axis=1)
feat = ["p_" + c for c in SG]; Pm = D[feat]
D["composite"] = Pm.mean(axis=1); D["camels"] = D[["c_" + k for k in CP]].mean(axis=1); D["weakest"] = D[["c_" + k for k in CP]].max(axis=1)
D["redflag"] = Pm.max(axis=1) + D.composite / 1000; D["cnt90"] = (Pm >= 90).sum(axis=1) + D.composite / 1000
D["top2"] = np.sort(Pm.fillna(50).to_numpy(), axis=1)[:, -2:].mean(axis=1); D["sqmean"] = ((Pm / 100) ** 2).mean(axis=1)
D["y4"] = ((D.fq > D.q) & (D.fq <= D.q + 4)).astype(int)
out = []
for o in ORIG:
    g = D[D.q == o].copy(); g = g[g[feat].notna().sum(axis=1) >= max(5, len(feat) - 4)]
    Z = g[feat].fillna(50).to_numpy(); g["iforest"] = -IsolationForest(n_estimators=300, random_state=42).fit(Z).score_samples(Z)
    tr = D[(D.q <= o - 4) & (D.q >= pd.Period("1985Q1", "Q"))]
    g["logit_nb"] = LogisticRegression(max_iter=3000).fit(tr[feat].fillna(50), tr.y4).predict_proba(Z)[:, 1] if tr.y4.sum() >= 10 else np.nan
    out.append(g)
G = pd.concat(out, ignore_index=True); G["low"] = (G.y4 == 1) & (G.p_npl < 75); G.to_parquet("data/G90_t1na.parquet")
def auc(y, v):
    ok = ~np.isnan(v); y, v = y[ok], v[ok]; n1 = y.sum(); n0 = len(y) - n1
    r = rankdata(v); return (r[y == 1].sum() - n1*(n1+1)/2) / (n1*n0)
def analyse(pos, neg, SC, nb):
    sub = G[pos | neg]; y = pos[sub.index].to_numpy().astype(int)
    P = {s: sub.groupby("q")[s].rank(pct=True).to_numpy() for s in SC}; base = {s: auc(y, P[s]) for s in SC}
    cert = sub.CERT.to_numpy(); ub, inv = np.unique(cert, return_inverse=True)
    order = np.argsort(inv); st = np.searchsorted(inv[order], np.arange(len(ub))); en = np.r_[st[1:], len(inv)]
    idx = [order[a:b] for a, b in zip(st, en)]; posb = np.unique(inv[y == 1]); negb = np.setdiff1d(np.arange(len(ub)), posb)
    bs = {s: np.empty(nb) for s in SC}
    for i in range(nb):
        ii = np.concatenate([idx[b] for b in np.r_[rng.choice(posb, len(posb)), rng.choice(negb, len(negb))]])
        for s in SC: bs[s][i] = auc(y[ii], P[s][ii])
    o = {"n_pos_obs": int(y.sum()), "n_pos_banks": int(sub.CERT[y == 1].nunique())}
    for s in SC:
        o[s] = round(base[s], 3)
        if s != "composite":
            dd = bs[s] - bs["composite"]; p = min(1.0, 2*min((dd <= 0).mean(), (dd >= 0).mean()))
            o[s+"-comp"] = [round(base[s]-base["composite"], 3), round(float(np.percentile(dd, 2.5)), 3), round(float(np.percentile(dd, 97.5)), 3), round(p, 4)]
    return o, {s: bs[s] - bs["composite"] for s in SC if s != "composite"}, {s: base[s] - base["composite"] for s in SC if s != "composite"}
res = {"dropped_ratios": dropped, "n_banks": int(G.CERT.nunique()), "n_obs": len(G), "fails": int(G[G.y4 == 1].CERT.nunique()),
       "low_banks": int(G[G.low].CERT.nunique()), "low_obs": int(G.low.sum()), "base_rate": round(float(G.y4.mean()), 4),
       "low_by_year": G[G.low].groupby(G.q.dt.year).size().to_dict(), "banks_per_origin": [int(G.groupby("q").size().min()), int(G.groupby("q").size().max())]}
SC = ["composite", "redflag", "cnt90", "top2", "sqmean", "camels", "weakest", "iforest", "logit_nb"]
res["main"], ddF, bF = analyse(G.low, G.y4 == 0, SC, NB)
ps = sorted([(res["main"][k+"-comp"][3], k) for k in ["redflag", "cnt90", "top2"]]); run = 0; res["holm_H1_H3"] = {}
for i, (p, k) in enumerate(ps): run = max(run, min(1, (3-i)*p)); res["holm_H1_H3"][k] = round(run, 4)
print("main", res["main"], res["holm_H1_H3"], flush=True)
res["matched"], _, _ = analyse(G.low, (G.y4 == 0) & (G.p_npl < 75), SC, NB // 4)
res["low50"], _, _ = analyse((G.y4 == 1) & (G.p_npl < 50), G.y4 == 0, SC, NB // 4)
res["all"], _, _ = analyse(G.y4 == 1, G.y4 == 0, SC, NB // 4); print("matched", res["matched"], "\nall", res["all"], flush=True)
# placebo: non-failure exits within 4 quarters (panel ends 1995Q4)
last = X.groupby("CERT").q.max(); G["lastq"] = G.CERT.map(last); fc = set(F.CERT)
G["exit4"] = (~G.CERT.isin(fc)) & (G.lastq > G.q) & (G.lastq <= G.q + 4) & (G.lastq < pd.Period("1995Q4", "Q"))
negE = (G.y4 == 0) & ~G.exit4 & ~G.CERT.isin(fc); SCp = ["composite", "redflag", "cnt90", "top2", "weakest"]
_, dF, bF2 = analyse(G.low, G.y4 == 0, SCp, NB // 4)
res["placebo_low_exit"], dE, bE = analyse(G.exit4 & (G.p_npl < 75), negE, SCp, NB // 4)
res["placebo_did"] = {s: [round(bF2[s]-bE[s], 3), round(float(np.percentile(dF[s]-dE[s], 2.5)), 3), round(float(np.percentile(dF[s]-dE[s], 97.5)), 3)] for s in SCp[1:]}
print("placebo", res["placebo_low_exit"], res["placebo_did"], flush=True)
rows = []
for o, g in G.groupby("q"):
    k = int(round(.05 * len(g)))
    for s in ["composite", "logit_nb", "cnt90", "weakest", "redflag", "top2"]:
        rows.append(pd.DataFrame({"s": s, "CERT": g.CERT, "flag": g[s].rank(ascending=False, method="first") <= k, "fail": g.y4, "low": g.low}))
TT = pd.concat(rows); TT["hit"] = TT.flag & (TT.fail == 1); TT["lowhit"] = TT.flag & TT.low; cost = {}
for s, dd in TT.groupby("s"):
    B = dd.groupby("CERT")[["flag", "hit", "low", "lowhit"]].sum().to_numpy(float); est = B.sum(0); bsr = []
    for _ in range(1000): b = B[rng.integers(0, len(B), len(B))].sum(0); bsr.append((b[1]/b[0], b[3]/max(b[2], 1)))
    bsr = np.array(bsr)
    cost[s] = dict(flags=int(est[0]), fail_hits=int(est[1]), precision=round(est[1]/est[0], 3), prec_ci=[round(x, 3) for x in np.percentile(bsr[:, 0], [2.5, 97.5])],
                   lowNPL_pos=int(est[2]), lowNPL_hits=int(est[3]), lowNPL_recall=round(est[3]/est[2], 3), rec_ci=[round(x, 3) for x in np.percentile(bsr[:, 1], [2.5, 97.5])])
res["cost"] = cost; print(cost)
lo, hi = pd.Period("1986Q4", "Q"), pd.Period("1992Q4", "Q")
res["median_ratios"] = {nm: G[m][list(SG)].median().round(4).to_dict() for nm, m in [("fail_high", (G.y4 == 1) & ~G.low), ("fail_low", G.low), ("surv", G.y4 == 0)]}
json.dump(res, open("data/res90_t1na.json", "w"), indent=1, default=str)
