"""2023-2025 failures (illustration, not a test): where each failing bank ranked on each screen at its last
call report before failure, among all banks in that quarter. Writes data/c2023.json."""
import json, numpy as np, pandas as pd
from fdic_panel import ratios, SIGN, COMP

X = pd.read_parquet("data/fin_2019_2024.parquet")
X["q"] = pd.to_datetime(X.REPDTE.astype(str)).dt.to_period("Q"); X = X[X.ASSET > 0].copy()
F = pd.read_parquet("data/failures.parquet").dropna(subset=["CERT"])
F["fq"] = pd.to_datetime(F.FAILDATE).dt.to_period("Q")
F = F[(F.RESTYPE == "FAILURE") & (F.fq >= pd.Period("2023Q1", "Q"))]
R = ratios(X); D = pd.concat([X[["CERT", "q", "ASSET", "BKCLASS"]].reset_index(drop=True), R.reset_index(drop=True)], axis=1)
for c, s in SIGN.items(): D["p_" + c] = (s * D[c]).groupby(D.q).rank(pct=True) * 100
feat = ["p_" + c for c in SIGN]; Pm = D[feat]
for k, cs in COMP.items(): D["c_" + k] = D[["p_" + c for c in cs]].mean(axis=1)
D["composite"] = Pm.mean(axis=1); D["camels"] = D[["c_" + k for k in COMP]].mean(axis=1)
D["weakest"] = D[["c_" + k for k in COMP]].max(axis=1); D["redflag"] = Pm.max(axis=1) + D.composite / 1000
D["cnt90"] = (Pm >= 90).sum(axis=1) + D.composite / 1000
D["top2"] = np.sort(Pm.fillna(50).to_numpy(), axis=1)[:, -2:].mean(axis=1); D["equity"] = D.p_eq_ta
S = ["composite", "camels", "equity", "weakest", "redflag", "cnt90", "top2"]
for s in S: D["r_" + s] = D.groupby("q")[s].rank(ascending=False, method="min")
D["n_q"] = D.groupby("q").CERT.transform("count")
out = []
for _, f in F.sort_values("fq").iterrows():
    g = D[(D.CERT == f.CERT) & (D.q < f.fq)].sort_values("q")
    g = g[g.q >= f.fq - 4]
    if g.empty: continue
    r = g.iloc[-1]
    worst = Pm.loc[r.name].sort_values(ascending=False).head(2)
    out.append({"name": f.NAME, "cert": int(f.CERT), "fail_q": str(f.fq), "report_q": str(r.q), "assets_bn": round(r.ASSET / 1e6, 1),
                "charter": r.BKCLASS, "npl_pct": round(float(r.p_npl), 1), "eq_ta_pct": round(100 * float(r.eq_ta), 2),
                "n_banks": int(r.n_q), "worst2": {k[2:]: round(float(v), 1) for k, v in worst.items()},
                "top_pct": {s: round(100 * float(r["r_" + s]) / int(r.n_q), 1) for s in S}})
    print(out[-1], flush=True)
json.dump(out, open("data/c2023.json", "w"), indent=1)
