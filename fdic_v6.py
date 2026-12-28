# v6 additions (post-plan, secondary): CAMELS as benchmark, uncapped symmetric check, Tier 1 excluded, two-worst top-5% for 2007-13, per-origin AUC spread
import pandas as pd, numpy as np, json
from scipy.stats import rankdata
rng = np.random.default_rng(606); NB = 1000
A = pd.read_parquet("data/G90.parquet"); B = pd.read_parquet("data/G.parquet")
def add(G, ratios):
    Pm = G[["p_"+c for c in ratios]]
    G["cnt90"] = (Pm >= 90).sum(axis=1) + G.composite/1000; G["top2"] = np.sort(Pm.fillna(50).to_numpy(), axis=1)[:, -2:].mean(axis=1)
    G["low"] = (G.y4 == 1) & (G.p_npl < 75)
R6 = ["eq_ta","t1lev","npl","pd30","nco","ore","res","roa","nim","liq","bro","ltd","core","oa"]; R9 = [c for c in R6 if c != "pd30"]
add(B, R6); add(A, R9)
# Tier 1 excluded entirely (1986-92)
R9x = [c for c in R9 if c != "t1lev"]; Pm = A[["p_"+c for c in R9x]]
A["composite_x"] = Pm.mean(axis=1); A["redflag_x"] = Pm.max(axis=1) + A.composite_x/1000; A["cnt90_x"] = (Pm >= 90).sum(axis=1) + A.composite_x/1000
A["top2_x"] = np.sort(Pm.fillna(50).to_numpy(), axis=1)[:, -2:].mean(axis=1)
A["weakest_x"] = pd.concat([A.p_eq_ta, A.c_A, A.c_E, A.c_L], axis=1).max(axis=1)
def auc(y, v):
    ok = ~np.isnan(v); y, v = y[ok], v[ok]; n1 = y.sum(); n0 = len(y) - n1; r = rankdata(v); return (r[y == 1].sum() - n1*(n1+1)/2) / (n1*n0)
def analyse(G, pos, neg, SC, ref, nb=NB):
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
        if s != ref: dd = bs[s] - bs[ref]; o[s+"-"+ref] = [round(base[s]-base[ref], 3), round(float(np.percentile(dd, 2.5)), 3), round(float(np.percentile(dd, 97.5)), 3)]
    return o
res = {}
SCc = ["camels", "composite", "redflag", "cnt90", "top2", "weakest"]
res["camels_ref_06_main"] = analyse(B, B.low, B.y4 == 0, SCc, "camels")
res["camels_ref_86_main"] = analyse(A, A.low, A.y4 == 0, SCc, "camels")
res["camels_ref_86_matched"] = analyse(A, A.low, (A.y4 == 0) & (A.p_npl < 75), SCc, "camels", 500)
print(res, flush=True)
SCs = ["composite", "redflag", "cnt90", "top2", "weakest"]
res["sym_06_normalROA"] = analyse(B, (B.y4 == 1) & (B.p_roa < 75), B.y4 == 0, SCs, "composite")
res["sym_06_normalEQ"] = analyse(B, (B.y4 == 1) & (B.p_eq_ta < 75), B.y4 == 0, SCs, "composite")
SCx = ["composite_x", "redflag_x", "cnt90_x", "top2_x", "weakest_x"]
res["noT1_86_main"] = analyse(A, A.low, A.y4 == 0, SCx, "composite_x")
res["noT1_86_matched"] = analyse(A, A.low, (A.y4 == 0) & (A.p_npl < 75), SCx, "composite_x", 500)
X = pd.read_parquet("data/fin_1984_1995.parquet", columns=["CERT", "REPDTE", "RBC1AAJ"]); X["q"] = pd.to_datetime(X.REPDTE.astype(str)).dt.to_period("Q")
A2 = A.merge(X[["CERT", "q", "RBC1AAJ"]], on=["CERT", "q"], how="left")
res["t1zero"] = {"bank_origins": int((A2.RBC1AAJ.fillna(0) == 0).sum()), "share": round(float((A2.RBC1AAJ.fillna(0) == 0).mean()), 3),
                 "low_fail_obs": int(((A2.RBC1AAJ.fillna(0) == 0) & A2.low).sum()), "low_fail_share": round(float(((A2.RBC1AAJ.fillna(0) == 0) & A2.low).sum() / A2.low.sum()), 3)}
# top-5% two-worst for 2007-13
rows = []
for o, g in B.groupby("q"):
    k = int(round(.05 * len(g))); top = g.top2.rank(ascending=False, method="first") <= k
    rows.append(pd.DataFrame({"CERT": g.CERT, "flag": top, "hit": top & (g.y4 == 1), "low": g.low, "lowhit": top & g.low}))
M = pd.concat(rows).groupby("CERT")[["flag", "hit", "low", "lowhit"]].sum().to_numpy(float); e = M.sum(0); bb = []
for _ in range(1000): b = M[rng.integers(0, len(M), len(M))].sum(0); bb.append((b[1]/b[0], b[3]/b[2]))
bb = np.array(bb)
res["top2_cost06"] = dict(flags=int(e[0]), precision=round(e[1]/e[0], 3), prec_ci=[round(x, 3) for x in np.percentile(bb[:, 0], [2.5, 97.5])], lowNPL_hits=int(e[3]), lowNPL_pos=int(e[2]), recall=round(e[3]/e[2], 3))
# per-origin AUC spread (low-NPL vs all survivors), origins with >= 5 low-NPL failures
for nm, G in (("06", B), ("86", A)):
    out = {}
    for s in SCc:
        v = [auc(((g.low)[(g.low) | (g.y4 == 0)]).to_numpy().astype(int), g.loc[(g.low) | (g.y4 == 0), s].to_numpy()) for o, g in G.groupby("q") if g.low.sum() >= 5]
        out[s] = dict(n_origins=len(v), median=round(float(np.median(v)), 3), min=round(float(np.min(v)), 3), max=round(float(np.max(v)), 3))
    res["per_origin_"+nm] = out
print({k: v for k, v in res.items() if not k.startswith("camels")})
json.dump(res, open("data/v6.json", "w"), indent=1)
