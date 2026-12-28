import pandas as pd, numpy as np, json
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(1)
X = pd.read_parquet("data/fin_2005_2014.parquet"); F = pd.read_parquet("data/failures.parquet")
X["q"] = pd.to_datetime(X.REPDTE).dt.to_period("Q"); F["fq"] = pd.to_datetime(F.FAILDATE).dt.to_period("Q")
F = F.sort_values("fq").drop_duplicates("CERT"); X = X.merge(F[["CERT", "fq"]], on="CERT", how="left")
X = X[(X.fq.isna()) | (X.q < X.fq)]                      # drop quarters at/after failure
X = X[X.ASSET > 0].copy()
d = lambda a, b: a / X[b].replace(0, np.nan)
L = X.LNLSGR.replace(0, np.nan); qn = X.q.dt.quarter
R = pd.DataFrame({
 "eq_ta": d(X.EQ, "ASSET"), "t1lev": X.RBC1AAJ,
 "npl": X.NCLNLS / L, "pd30": X.P3LNLS / L, "nco": X.NTLNLS / L * 4 / qn, "ore": d(X.ORE, "ASSET"), "res": X.LNATRES / L,
 "roa": X.ROA, "nim": X.NIMY,
 "liq": (X.CHBAL + X.SC) / X.ASSET, "bro": d(X.BRO, "DEP"), "ltd": d(X.LNLSGR, "DEP"), "core": d(X.COREDEP, "ASSET"),
 "oa": d(X.OA, "ASSET")})
SIGN = {"eq_ta": -1, "t1lev": -1, "npl": 1, "pd30": 1, "nco": 1, "ore": 1, "res": 1, "roa": -1, "nim": -1, "liq": -1, "bro": 1, "ltd": 1, "core": -1, "oa": 1}
COMP = {"C": ["eq_ta", "t1lev"], "A": ["npl", "pd30", "nco", "ore", "res"], "E": ["roa", "nim"], "L": ["liq", "bro", "ltd", "core"]}
HARD = ["npl", "pd30", "nco", "res"]
R = R.replace([np.inf, -np.inf], np.nan)
D = pd.concat([X[["CERT", "q", "fq", "ASSET"]].reset_index(drop=True), R.reset_index(drop=True)], axis=1)
D = D[D.q >= pd.Period("2006Q1", "Q")]
for c, s in SIGN.items(): D["p_" + c] = (s * D[c]).groupby(D.q).rank(pct=True) * 100
for k, cs in COMP.items(): D["c_" + k] = D[["p_" + c for c in cs]].mean(axis=1)
D["composite"] = D[["p_" + c for c in SIGN]].mean(axis=1)
D["camels"] = D[["c_" + k for k in COMP]].mean(axis=1)
D["weakest"] = D[["c_" + k for k in COMP]].max(axis=1)
D["weakest_noC"] = D[["c_A", "c_E", "c_L"]].max(axis=1)
D["redflag"] = D[["p_" + c for c in SIGN]].max(axis=1) + D["composite"] / 1000
D["equity"] = D["p_eq_ta"]
D = D.sort_values(["CERT", "q"])
roa_sd = D.groupby("CERT").roa.transform(lambda s: s.rolling(8, min_periods=4).std())
D["zscore"] = -((D.roa + 100 * D.eq_ta) / roa_sd.replace(0, np.nan))
D["y4"] = ((D.fq > D.q) & (D.fq <= D.q + 4)).astype(int)
ORIG = [pd.Period(f"{y}Q{k}", "Q") for y in range(2006, 2013) for k in (1, 2, 3, 4)][3:]   # 2006Q4..2012Q4 = 25
feat = ["p_" + c for c in SIGN]
out = []
for o in ORIG:
    g = D[D.q == o].copy(); g = g[g[feat].notna().sum(axis=1) >= 10]
    Z = g[feat].fillna(50).to_numpy()
    g["iforest"] = -IsolationForest(n_estimators=300, random_state=42).fit(Z).score_samples(Z)
    # displacement: soft (oa) pct minus OLS fit on hard pcts
    H = g[["p_" + c for c in HARD]].fillna(50).to_numpy(); A1 = np.c_[np.ones(len(H)), H]
    beta = np.linalg.lstsq(A1, g.p_oa.fillna(50).to_numpy(), rcond=None)[0]; g["disp"] = g.p_oa.fillna(50) - A1 @ beta
    # supervised compensatory: logit on all origins whose 4q outcome is known by o (q <= o-4), expanding
    tr = D[(D.q <= o - 4) & (D.q >= pd.Period("2006Q1", "Q"))].dropna(subset=["y4"])
    Xt = tr[feat].fillna(50).to_numpy(); yt = tr.y4.to_numpy()
    g["logit"] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xt, yt).predict_proba(Z)[:, 1] if yt.sum() >= 10 else np.nan
    g["masked"] = (g.y4 == 1) & (g.p_npl < 75)
    g["masked50"] = (g.y4 == 1) & (g.p_npl < 50)
    out.append(g)
G = pd.concat(out, ignore_index=True); G.to_parquet("data/G.parquet")
S = ["composite", "camels", "logit", "zscore", "iforest", "equity", "weakest", "weakest_noC", "redflag", "disp"]
rows = []
for o, g in G.groupby("q"):
    n = len(g); k = int(round(0.05 * n))
    for tgt in ("all", "masked", "masked50"):
        pos = g.y4 == 1 if tgt == "all" else g[tgt]
        sub = g[pos | (g.y4 == 0)]; yy = pos[sub.index]
        if yy.sum() < 1: continue
        for s in S:
            v = sub[s]
            if v.isna().all(): continue
            ok = v.notna(); a = roc_auc_score(yy[ok], v[ok]) if yy[ok].nunique() == 2 else np.nan
            top = v[ok].rank(ascending=False, method="first") <= k
            rec = yy[ok][top].sum() / yy[ok].sum()          # recall within top 5%
            rows.append(dict(q=str(o), tgt=tgt, score=s, auc=a, recall5=rec, npos=int(yy.sum()), n=n))
T = pd.DataFrame(rows); T.to_parquet("data/T.parquet")
summ = T.groupby(["tgt", "score"]).agg(auc=("auc", "mean"), recall5=("recall5", "mean"), npos=("npos", "sum")).round(3)
print(summ)
# block bootstrap differences vs composite and camels
res = {}
origins = sorted(T.q.unique()); nO = len(origins); Lb = 4
for tgt in ("all", "masked", "masked50"):
    P = T[T.tgt == tgt].pivot(index="q", columns="score", values="auc")
    Rc = T[T.tgt == tgt].pivot(index="q", columns="score", values="recall5")
    for s in ["weakest", "equity", "redflag", "disp", "iforest", "logit", "zscore", "weakest_noC"]:
        for base in ("composite", "camels"):
            for nm, M in (("auc", P), ("recall5", Rc)):
                dd = (M[s] - M[base]).dropna(); oo = list(dd.index); m = len(oo); bs = []
                for _ in range(2000):
                    st = rng.integers(0, m - Lb + 1, size=int(np.ceil(m / Lb))); pick = [oo[x + j] for x in st for j in range(Lb)][:m]; bs.append(dd.loc[pick].mean())
                res[f"{tgt}|{nm}|{s}-{base}"] = (round(float(dd.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3))
json.dump(dict(summ=summ.reset_index().to_dict("records"), diff=res, n_banks=int(G.CERT.nunique()), n_obs=len(G), fails=int(G[G.y4 == 1].CERT.nunique()), masked=int(G[G.masked].CERT.nunique()), masked50=int(G[G.masked50].CERT.nunique())), open("data/res.json", "w"), indent=1)
for k, v in res.items():
    if "composite" in k: print(k, v)
print(G.CERT.nunique(), len(G), G[G.y4 == 1].CERT.nunique(), G[G.masked].CERT.nunique(), G[G.masked50].CERT.nunique())
