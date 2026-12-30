"""Mechanism simulation (v10): when does a worst-ratio screen beat an average, and when does one ratio suffice?

K ratios, latent standard normal with common correlation rho. A failing bank carries a fixed distress budget D
(Euclidean shift in latent units) spread equally over m ratios:
  - 'random' regime: the m ratios differ across failing banks (distress can show up anywhere);
  - 'capital' regime: ratio 1 (capital) is always among the m ratios and carries a share s of the budget.
Scores are computed on within-sample percentiles, as in the empirical analysis. Writes data/sim.json.
"""
import json, numpy as np
from scipy.stats import rankdata

K, RHO, N0, N1, REPS = 13, 0.3, 20000, 400, 20


def auc(y, v):
    r = rankdata(v); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def scores(P):
    s = np.sort(P, axis=1)
    return {"composite": P.mean(1), "top2": s[:, -2:].mean(1), "redflag": s[:, -1] + P.mean(1) / 1000,
            "cnt90": (P >= 90).sum(1) + P.mean(1) / 1000, "equity": P[:, 0]}


def one(rng, D, m, regime, share=0.5):
    C = np.full((K, K), RHO); np.fill_diagonal(C, 1); Lc = np.linalg.cholesky(C)
    Z = rng.standard_normal((N0 + N1, K)) @ Lc.T
    for i in range(N0, N0 + N1):
        if regime == "random":
            j = rng.choice(K, m, replace=False); Z[i, j] += D / np.sqrt(m)
        else:   # capital always hit with share s of squared budget; rest spread over m-1 other ratios
            Z[i, 0] += D * np.sqrt(share) if m > 1 else D
            if m > 1:
                j = rng.choice(np.arange(1, K), m - 1, replace=False); Z[i, j] += D * np.sqrt((1 - share) / (m - 1))
    P = np.apply_along_axis(lambda c: rankdata(c) / len(c) * 100, 0, Z)
    y = np.r_[np.zeros(N0), np.ones(N1)].astype(int)
    return {k: auc(y, v) for k, v in scores(P).items()}


if __name__ == "__main__":
    rng = np.random.default_rng(11); out = {"K": K, "rho": RHO, "N0": N0, "N1": N1, "reps": REPS, "grid": []}
    for regime in ("random", "capital"):
        for D in (2.0, 3.0):
            for m in (1, 2, 3, 4, 6, 9, 13):
                rs = [one(rng, D, m, regime) for _ in range(REPS)]
                row = {"regime": regime, "D": D, "m": m, **{k: round(float(np.mean([r[k] for r in rs])), 4) for k in rs[0]}}
                out["grid"].append(row); print(row, flush=True)
    json.dump(out, open("data/sim.json", "w"), indent=1)
