"""Mechanism simulation, part 2 (v11): can a learner trained on failures recover the worst-ratio rule, and how many
failures does it need? Same data-generating process as fdic_sim.py ('random' regime, D = 3). For each m, a logit with
splines and pairwise interactions and gradient boosting are trained on n_fail failures and 20,000 survivors and scored
on an independent test sample. Writes data/sim2.json."""
import json, numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from fdic_sim import K, RHO, auc, scores
from fdic_panel import spline_logit


def sample(rng, n0, n1, D, m):
    C = np.full((K, K), RHO); np.fill_diagonal(C, 1); Lc = np.linalg.cholesky(C)
    Z = rng.standard_normal((n0 + n1, K)) @ Lc.T
    for i in range(n0, n0 + n1):
        j = rng.choice(K, m, replace=False); Z[i, j] += D / np.sqrt(m)
    P = np.apply_along_axis(lambda c: rankdata(c) / len(c) * 100, 0, Z)
    return P, np.r_[np.zeros(n0), np.ones(n1)].astype(int)


if __name__ == "__main__":
    rng = np.random.default_rng(12); out = {"D": 3.0, "N0_train": 20000, "test": [20000, 400], "reps": 5, "grid": []}
    feat = [f"x{i}" for i in range(K)]
    for m in (2, 3, 6, 13):
        for nf in (25, 100, 400, 1600):
            acc = {k: [] for k in ("composite", "top2", "cnt90", "spline_logit", "boosting")}
            for _ in range(out["reps"]):
                Ptr, ytr = sample(rng, 20000, nf, 3.0, m); Pte, yte = sample(rng, 20000, 400, 3.0, m)
                sc = scores(Pte)
                for k in ("composite", "top2", "cnt90"): acc[k].append(auc(yte, sc[k]))
                acc["spline_logit"].append(auc(yte, spline_logit(feat, 0.1).fit(Ptr, ytr).predict_proba(Pte)[:, 1]))
                acc["boosting"].append(auc(yte, HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
                                           .fit(Ptr, ytr).predict_proba(Pte)[:, 1]))
            row = {"m": m, "n_fail_train": nf, **{k: round(float(np.mean(v)), 4) for k, v in acc.items()}}
            out["grid"].append(row); print(row, flush=True)
    json.dump(out, open("data/sim2.json", "w"), indent=1)
