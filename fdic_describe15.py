"""Descriptive statistics for the v10 manuscript: median ratios by group, capital and charter profile, distress concentration.
Writes data/desc15.json."""
import json, sys, numpy as np, pandas as pd
sys.argv = sys.argv[:1]
RAT = {"eq_ta": 100, "t1lev": 1, "npl": 100, "roa": 1, "nim": 1, "bro": 100, "ltd": 100, "core": 100, "liq": 100, "ore": 100}
out = {}
for w in ("07", "86"):
    G = pd.read_parquet(f"data/P{w}.parquet"); import fdic_main as M; G = G[~G.assist4 & G[M.COMMON].notna().all(axis=1)]
    P = [c for c in G.columns if c.startswith("p_")]
    grp = {"fail_high": (G.y4 == 1) & (G.p_npl >= 75), "fail_low": G.low, "surv": G.y4 == 0}
    med = {g: {r: round(float(G.loc[m, r].median() * k), 2) for r, k in RAT.items()} for g, m in grp.items()}
    n = {g: int(m.sum()) for g, m in grp.items()}
    cap = G.eq_ta >= 0.03
    def conc(m):
        L = G[m]; X = L[P].fillna(50).to_numpy(); s = np.sort(X, axis=1)
        return {"obs": int(m.sum()), "banks": int(L.CERT.nunique()), "eq_pct_ge90": round(float((L.p_eq_ta >= 90).mean()), 3),
                "n_ext90": round(float((X >= 90).sum(1).mean()), 2), "gap_top2_vs_mean": round(float((s[:, -2:].mean(1) - X.mean(1)).mean()), 1),
                "thrift": round(float(L.thrift.mean()), 3), "eq_median": round(float(100 * L.eq_ta.median()), 2)}
    out[w] = {"median": med, "n": n, "n_banks": int(G.CERT.nunique()), "n_obs": int(len(G)), "fail_banks": int(G[G.y4 == 1].CERT.nunique()),
              "base_rate": round(float(G.y4.mean()), 4), "per_origin": [int(G.groupby("q").size().min()), int(G.groupby("q").size().max())],
              "conc_low": conc(G.low), "conc_low_cap": conc(G.low & cap), "conc_low_undercap": conc(G.low & ~cap),
              "low_by_year": {str(k): int(v) for k, v in G[G.low].groupby(G.q.dt.year).size().items()}}
    print(w, json.dumps(out[w]), flush=True)
json.dump(out, open("data/desc15.json", "w"), indent=1)
