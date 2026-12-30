"""v16 mechanism check for P5: a mixed population of failing banks. A share f carries capital-led distress (capital ratio hit with half
the budget plus m-1 other ratios), the rest carry distress in m varying non-capital ratios. Compares the capital ratio, the two-worst score,
the mean of squared percentiles and their equal-weight rank hybrids. Writes data/sim16.json."""
import json, numpy as np
from scipy.stats import rankdata
K, RHO, N0, N1, REPS, D, M_ = 13, 0.3, 20000, 400, 20, 3.0, 3
def auc(y, v):
    r = rankdata(v); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def one(rng, f):
    C = np.full((K, K), RHO); np.fill_diagonal(C, 1); Z = rng.standard_normal((N0 + N1, K)) @ np.linalg.cholesky(C).T
    for i in range(N0, N0 + N1):
        if rng.random() < f:
            Z[i, 0] += D * np.sqrt(0.5); j = rng.choice(np.arange(1, K), M_ - 1, replace=False); Z[i, j] += D * np.sqrt(0.5 / (M_ - 1))
        else:
            j = rng.choice(np.arange(1, K), M_, replace=False); Z[i, j] += D / np.sqrt(M_)
    P = np.apply_along_axis(lambda c: rankdata(c) / len(c) * 100, 0, Z); s = np.sort(P, axis=1)
    rk = lambda v: rankdata(v) / len(v)
    S = {"composite": P.mean(1), "equity": P[:, 0], "pm2": ((P / 100) ** 2).mean(1), "top2": s[:, -2:].mean(1)}
    S["hyb_eq_top2"] = rk(S["equity"]) + rk(S["top2"]); S["hyb_eq_pm2"] = rk(S["equity"]) + rk(S["pm2"])
    y = np.r_[np.zeros(N0), np.ones(N1)].astype(int); return {k: auc(y, v) for k, v in S.items()}
rng = np.random.default_rng(16); out = {"K": K, "rho": RHO, "D": D, "m": M_, "reps": REPS, "grid": []}
for f in (0.0, 0.25, 0.5, 0.75, 1.0):
    rs = [one(rng, f) for _ in range(REPS)]; row = {"f": f, **{k: round(float(np.mean([r[k] for r in rs])), 4) for k in rs[0]}}
    out["grid"].append(row); print(row, flush=True)
json.dump(out, open("data/sim16.json", "w"), indent=1)
