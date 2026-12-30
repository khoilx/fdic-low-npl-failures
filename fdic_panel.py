"""Build the bank-quarter panels for both failure waves (v10).

Changes relative to fdic_an.py / fdic_90.py:
- outcome = FDIC resolution type FAILURE only; observations with an ASSISTANCE event within the next 4 quarters are removed
  (open-bank assistance, e.g. 2008-09 Citigroup and Bank of America subsidiaries, is not a failure);
- charter class (BKCLASS, quarterly) attached: thrift = SA, SB, SI or SL, commercial = N, NM or SM;
- supervised benchmarks: unweighted logit, logit with splines and pairwise interactions, gradient boosting tuned on a
  time split, all expanding-window (trained only on origins whose 4-quarter outcome is known), plus cross-wave boosting.
Usage: python fdic_panel.py            -> data/P07.parquet, data/P86.parquet
"""
import itertools, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler, PolynomialFeatures, FunctionTransformer
from sklearn.compose import ColumnTransformer

SIGN = {"eq_ta": -1, "t1lev": -1, "npl": 1, "pd30": 1, "nco": 1, "ore": 1, "res": 1, "roa": -1, "nim": -1,
        "liq": -1, "bro": 1, "ltd": 1, "core": -1, "oa": 1}
COMP = {"C": ["eq_ta", "t1lev"], "A": ["npl", "pd30", "nco", "ore", "res"], "E": ["roa", "nim"],
        "L": ["liq", "bro", "ltd", "core"]}
THRIFT, COMMERCIAL = {"SA", "SB", "SI", "SL"}, {"N", "NM", "SM"}


def events():
    F = pd.read_parquet("data/failures.parquet").dropna(subset=["CERT"])
    F["eq"] = pd.to_datetime(F.FAILDATE).dt.to_period("Q")
    fail = F[F.RESTYPE == "FAILURE"].groupby("CERT").eq.min()
    assist = F[F.RESTYPE == "ASSISTANCE"].groupby("CERT").eq.apply(list)
    return fail, assist


def ratios(X):
    d = lambda a, b: a / X[b].replace(0, np.nan)
    L = X.LNLSGR.replace(0, np.nan); qn = X.q.dt.quarter
    return pd.DataFrame({
        "eq_ta": d(X.EQ, "ASSET"), "t1lev": X.RBC1AAJ, "npl": X.NCLNLS / L, "pd30": X.P3LNLS / L,
        "nco": X.NTLNLS / L * 4 / qn, "ore": d(X.ORE, "ASSET"), "res": X.LNATRES / L, "roa": X.ROA, "nim": X.NIMY,
        "liq": (X.CHBAL + X.SC) / X.ASSET, "bro": d(X.BRO, "DEP"), "ltd": d(X.LNLSGR, "DEP"),
        "core": d(X.COREDEP, "ASSET"), "oa": d(X.OA, "ASSET")}).replace([np.inf, -np.inf], np.nan)


def build(fin, start, origins, cls=None, drop_rule=True):
    X = pd.read_parquet(fin)
    X["q"] = pd.to_datetime(X.REPDTE.astype(str)).dt.to_period("Q")
    if cls is not None and "BKCLASS" not in X:
        C = pd.read_parquet(cls); C["q"] = pd.to_datetime(C.REPDTE.astype(str)).dt.to_period("Q")
        X = X.merge(C[["CERT", "q", "BKCLASS"]].drop_duplicates(["CERT", "q"]), on=["CERT", "q"], how="left")
    fail, assist = events()
    X["fq"] = X.CERT.map(fail)
    X = X[(X.fq.isna()) | (X.q < X.fq)]
    X = X[X.ASSET > 0].copy()
    R = ratios(X)
    D = pd.concat([X[["CERT", "q", "fq", "ASSET", "BKCLASS"]].reset_index(drop=True), R.reset_index(drop=True)], axis=1)
    D = D[D.q >= start].copy()
    # assistance within the next 4 quarters (and not failed first)
    aq = D.CERT.map(assist)
    D["assist4"] = [any(o < a <= o + 4 for a in A) if isinstance(A, list) else False for o, A in zip(D.q, aq)]
    D["y4"] = ((D.fq > D.q) & (D.fq <= D.q + 4)).astype(int)
    D.loc[D.y4 == 1, "assist4"] = False
    sg = dict(SIGN)
    if drop_rule:   # plan rule: drop a ratio unavailable for >50% of banks in any origin
        av = D[D.q.isin(origins)].groupby("q")[list(SIGN)].apply(lambda g: g.notna().mean())
        for c in SIGN:
            if (av[c] < 0.5).any(): sg.pop(c)
    cp = {k: [c for c in v if c in sg] for k, v in COMP.items()}
    for c, s in sg.items(): D["p_" + c] = (s * D[c]).groupby(D.q).rank(pct=True) * 100
    for k, cs in cp.items(): D["c_" + k] = D[["p_" + c for c in cs]].mean(axis=1)
    feat = ["p_" + c for c in sg]; Pm = D[feat]
    D["composite"] = Pm.mean(axis=1)
    D["camels"] = D[["c_" + k for k in cp]].mean(axis=1)
    D["weakest"] = D[["c_" + k for k in cp]].max(axis=1)
    D["redflag"] = Pm.max(axis=1) + D.composite / 1000
    D["cnt90"] = (Pm >= 90).sum(axis=1) + D.composite / 1000
    D["top2"] = np.sort(Pm.fillna(50).to_numpy(), axis=1)[:, -2:].mean(axis=1)
    D["sqmean"] = ((Pm / 100) ** 2).mean(axis=1)
    D["equity"] = D.p_eq_ta
    D["tier1"] = D.p_t1lev
    D["worst_ratio"] = Pm.fillna(-1).idxmax(axis=1).str[2:]
    D = D.sort_values(["CERT", "q"])
    sd = D.groupby("CERT").roa.transform(lambda s: s.rolling(8, min_periods=4).std())
    D["zscore"] = -((D.roa + 100 * D.eq_ta) / sd.replace(0, np.nan))
    D["thrift"] = D.BKCLASS.isin(THRIFT); D["commercial"] = D.BKCLASS.isin(COMMERCIAL)
    D["eqpct"] = 100 * D.eq_ta
    return D, feat


def spline_logit(feat, C):
    n = len(feat)
    ct = ColumnTransformer([("spl", SplineTransformer(n_knots=4, degree=3), list(range(n))),
                            ("int", PolynomialFeatures(2, interaction_only=True, include_bias=False), list(range(n)))])
    return make_pipeline(FunctionTransformer(lambda z: z / 100), ct, StandardScaler(), LogisticRegression(C=C, max_iter=3000))


GBM_GRID = [dict(max_depth=d, learning_rate=lr, max_iter=it, min_samples_leaf=ml)
            for d, lr, it, ml in [(3, 0.05, 200, 100), (3, 0.1, 400, 200), (6, 0.05, 300, 100), (None, 0.03, 300, 400)]]
SPL_C = [0.01, 0.1, 1.0]


def auc(y, v):
    ok = ~np.isnan(v); y, v = y[ok], v[ok]; n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(v); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def supervised(D, feat, origins, min_ratios):
    D = D[~D.assist4].copy()
    out, tune = [], []
    for o in origins:
        g = D[D.q == o].copy(); g = g[g[feat].notna().sum(axis=1) >= min_ratios]
        Z = g[feat].fillna(50).to_numpy()
        g["iforest"] = -IsolationForest(n_estimators=300, random_state=42).fit(Z).score_samples(Z)
        tr = D[D.q <= o - 4]; Xt, yt = tr[feat].fillna(50).to_numpy(), tr.y4.to_numpy()
        sub = (yt == 1) | (np.random.default_rng(7).random(len(yt)) < 0.3)   # spline logit: all failures + 30% of survivors
        if yt.sum() >= 10:
            g["logit"] = LogisticRegression(max_iter=3000).fit(Xt, yt).predict_proba(Z)[:, 1]
            # tuning on a time split: fit on origins <= o-8, validate on o-7..o-4 (all failures), refit on <= o-4
            fit_m, val_m = (tr.q <= o - 8).to_numpy(), (tr.q > o - 8).to_numpy()
            can = yt[fit_m].sum() >= 10 and yt[val_m].sum() >= 5
            best_g, best_c = GBM_GRID[0], 0.1
            if can:
                sc = [auc(yt[val_m], HistGradientBoostingClassifier(random_state=0, **p).fit(Xt[fit_m], yt[fit_m])
                          .predict_proba(Xt[val_m])[:, 1]) for p in GBM_GRID]
                best_g = GBM_GRID[int(np.nanargmax(sc))]
                fs = fit_m & sub
                sc2 = [auc(yt[val_m], spline_logit(feat, c).fit(Xt[fs], yt[fs]).predict_proba(Xt[val_m])[:, 1]) for c in SPL_C]
                best_c = SPL_C[int(np.nanargmax(sc2))]
            g["gbm_t"] = HistGradientBoostingClassifier(random_state=0, **best_g).fit(Xt, yt).predict_proba(Z)[:, 1]
            g["logit_spl"] = spline_logit(feat, best_c).fit(Xt[sub], yt[sub]).predict_proba(Z)[:, 1]
            tune.append({"origin": str(o), "gbm": GBM_GRID.index(best_g), "C": best_c, "tuned": bool(can)})
        out.append(g)
        print(o, len(g), int(g.y4.sum()), flush=True)
    return pd.concat(out, ignore_index=True), tune


if __name__ == "__main__":
    import json
    O07 = [pd.Period(f"{y}Q{k}", "Q") for y in range(2006, 2013) for k in (1, 2, 3, 4)][3:]
    O86 = [pd.Period(f"{y}Q{k}", "Q") for y in range(1986, 1993) for k in (1, 2, 3, 4)][3:]
    A, fa = build("data/fin_2005_2014.parquet", pd.Period("2006Q1", "Q"), O07, cls="data/class.parquet", drop_rule=False)
    B, fb = build("data/fin_1984_1995.parquet", pd.Period("1985Q1", "Q"), O86, cls="data/class.parquet")
    print("features A", fa, "B", fb)
    GA, ta = supervised(A, fa, O07, 10)
    GB, tb = supervised(B, fb, O86, max(5, len(fb) - 4))
    # cross-wave boosting: trained on all origins of the other wave (fixed configuration), scored here
    common = [f for f in fa if f in fb]
    m_b = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    trB = B[(~B.assist4) & (B.q <= O86[-1])]; trA = A[(~A.assist4) & (A.q <= O07[-1])]
    GA["xgbm"] = m_b.fit(trB[common].fillna(50), trB.y4).predict_proba(GA[common].fillna(50))[:, 1]
    GB["xgbm"] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(
        trA[common].fillna(50), trA.y4).predict_proba(GB[common].fillna(50))[:, 1]
    for G in (GA, GB):
        G["low"] = (G.y4 == 1) & (G.p_npl < 75)
        cert_t1 = G.groupby("CERT").t1lev.apply(lambda s: bool((s.fillna(0) > 0).all()))
        G["t1_always"] = G.CERT.map(cert_t1)
    GA.to_parquet("data/P07.parquet"); GB.to_parquet("data/P86.parquet")
    with open("data/panel_meta.json", "w") as fh: json.dump({"tuning07": ta, "tuning86": tb, "features07": fa, "features86": fb}, fh, indent=1)
    print("done")
