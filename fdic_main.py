"""Main evaluation (v10): pooled within-origin AUC with bank-clustered bootstrap, top-5% capture, subgroups.
Reads data/P07.parquet, data/P86.parquet; writes data/v10.json.
Usage: python fdic_main.py [n_boot]   (default 2000)
"""
import json, sys, numpy as np, pandas as pd

NB = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SC = ["composite", "camels", "equity", "tier1", "zscore", "logit", "logit_spl", "gbm_t", "xgbm", "iforest",
      "sqmean", "weakest", "redflag", "cnt90", "top2"]
WR = ["redflag", "cnt90", "top2", "weakest"]          # worst-ratio family
REFS = ["composite", "camels", "equity", "zscore", "logit_spl", "gbm_t", "xgbm"]


class Boot:
    """Bank-clustered bootstrap of pooled AUC via multiplicity weights (failing and surviving banks resampled separately)."""
    def __init__(self, sub, y, scores, nb, seed):
        self.y = y.astype(float); self.nb = nb
        cert = sub.CERT.to_numpy(); ub, self.inv = np.unique(cert, return_inverse=True)
        posb = np.unique(self.inv[y == 1]); isp = np.zeros(len(ub), bool); isp[posb] = True
        rng = np.random.default_rng(seed)
        self.W = np.empty((nb, len(ub)))
        for i in range(nb):
            w = np.zeros(len(ub))
            w[isp] = rng.multinomial(isp.sum(), np.full(isp.sum(), 1 / isp.sum()))
            w[~isp] = rng.multinomial((~isp).sum(), np.full((~isp).sum(), 1 / (~isp).sum()))
            self.W[i] = w
        self.g = {}
        for s in scores:   # within-origin percentile of the score, then tie groups
            v = sub.groupby("q")[s].rank(pct=True).to_numpy()
            ok = ~np.isnan(v); u, gi = np.unique(v[ok], return_inverse=True)
            self.g[s] = (ok, gi, len(u))
        self.ones = np.ones(len(ub))

    def auc_w(self, s, w):
        ok, gi, k = self.g[s]; wo = w[self.inv][ok]; yo = self.y[ok]
        w1 = np.bincount(gi, wo * yo, k); w0 = np.bincount(gi, wo * (1 - yo), k)
        c0 = np.cumsum(w0) - w0
        return float((w1 * (c0 + 0.5 * w0)).sum() / (w1.sum() * w0.sum()))

    def run(self, scores):
        base = {s: self.auc_w(s, self.ones) for s in scores}
        bs = {s: np.array([self.auc_w(s, w) for w in self.W]) for s in scores}
        return base, bs


def diff(base, bs, a, b):
    d = bs[a] - bs[b]; p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return [round(base[a] - base[b], 3), round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3), p]


def holm(ps):
    order = sorted(ps, key=ps.get); m = len(order); out, run = {}, 0
    for i, k in enumerate(order): run = max(run, min(1, (m - i) * ps[k])); out[k] = run
    return out


def design(G, pos, neg, nb, seed, scores=SC, refs=REFS, pairs=()):
    keep = (pos | neg) & ~G.assist4 & G[COMMON].notna().all(axis=1)   # common sample: every score defined
    sub = G[keep]; y = pos[sub.index].to_numpy().astype(int)
    B = Boot(sub, y, scores, nb, seed); base, bs = B.run(scores)
    r = {"n_pos_obs": int(y.sum()), "n_pos_banks": int(sub.CERT[y == 1].nunique()), "n_neg_banks": int(sub.CERT[y == 0].nunique()),
         "auc": {s: round(base[s], 3) for s in scores}}
    for ref in refs:
        if ref in scores:
            r["vs_" + ref] = {s: diff(base, bs, s, ref) for s in scores if s != ref}
    for a, b in pairs:
        if a in scores and b in scores: r[f"{a}-{b}"] = diff(base, bs, a, b)
    return r


def capture(G, k=0.05, scores=SC, mask=None):
    """Top k per origin among all banks in the common sample (assistance observations removed); pooled."""
    G = G[~G.assist4 & G[COMMON].notna().all(axis=1)]; out = {}
    tgt = G.low if mask is None else (G.low & mask)
    for s in scores:
        if G[s].notna().mean() < 0.5: continue
        flag = G.groupby("q")[s].rank(ascending=False, method="first") <= G.groupby("q")[s].transform("count") * k
        out[s] = {"flags": int(flag.sum()), "fail_hits": int((flag & (G.y4 == 1)).sum()),
                  "precision": round(float((flag & (G.y4 == 1)).sum() / flag.sum()), 3),
                  "low_pos": int(tgt.sum()), "low_hits": int((flag & tgt).sum())}
    return out


def describe(G):
    L = G[G.low & ~G.assist4]; S = G[(G.y4 == 0) & ~G.assist4]
    wr = L.worst_ratio.value_counts(normalize=True).round(3).to_dict()
    n_ext = (L[[c for c in G.columns if c.startswith("p_")]] >= 90).sum(axis=1)
    return {"low_obs": len(L), "low_banks": int(L.CERT.nunique()), "fail_banks": int(G[G.y4 == 1].CERT.nunique()),
            "surv_banks": int(S.CERT.nunique()), "obs": int((~G.assist4).sum()),
            "low_eq_neg": round(float((L.eq_ta < 0).mean()), 3), "low_eq_lt3": round(float((L.eq_ta < 0.03).mean()), 3),
            "low_eq_median_pct": round(float(L.eqpct.median()), 2), "surv_eq_median_pct": round(float(S.eqpct.median()), 2),
            "low_thrift_share_banks": round(float(L.groupby("CERT").thrift.first().mean()), 3),
            "surv_thrift_share_obs": round(float(S.thrift.mean()), 3),
            "low_t1_zero_share": round(float((L.t1lev.fillna(0) <= 0).mean()), 3),
            "low_t1_zero_thrift_share": round(float(L[L.t1lev.fillna(0) <= 0].thrift.mean()), 3),
            "worst_ratio_low": wr, "low_n_ext90_mean": round(float(n_ext.mean()), 2),
            "low_n_ext90_share1": round(float((n_ext <= 1).mean()), 3)}


COMMON = SC


if __name__ == "__main__":
    res = {"n_boot": NB}
    for w, seed in (("07", 2026), ("86", 1990)):
        G = pd.read_parquet(f"data/P{w}.parquet")
        n0 = len(G); G = G[G[COMMON].notna().all(axis=1) | G.assist4].copy()
        R0 = {"common_dropped_obs": n0 - len(G), "common_origins": [str(G.q.min()), str(G.q.max())], "common_n_origins": int(G.q.nunique())}
        surv = G.y4 == 0; low = G.low; R = {"describe": describe(G), "common": R0}
        cap = G.eq_ta >= 0.03
        R["main"] = design(G, low, surv, NB, seed, pairs=[("top2", "equity"), ("weakest", "equity"), ("cnt90", "equity")])
        R["matched"] = design(G, low, surv & (G.p_npl < 75), NB, seed + 1)
        R["all_fail"] = design(G, G.y4 == 1, surv, NB // 4, seed + 2)
        R["median_npl"] = design(G, (G.y4 == 1) & (G.p_npl < 50), surv, NB // 4, seed + 3)
        # capital strata: failing bank's own equity/assets at origin; survivors in the same stratum
        R["cap_ge3"] = design(G, low & cap, surv & cap, NB, seed + 4)
        R["cap_lt3"] = design(G, low & ~cap, surv & ~cap, NB // 2, seed + 5)
        R["cap_ge3_vs_all"] = design(G, low & cap, surv, NB // 2, seed + 6)
        for t in (5, 6, 8):
            c = G.eq_ta >= t / 100
            R[f"cap_ge{t}"] = design(G, low & c, surv & c, NB // 4, seed + 10 + t, scores=["composite", "equity", "camels", "weakest", "redflag", "cnt90", "top2", "gbm_t"], refs=["composite", "equity"])
        # charter: commercial banks vs thrifts, each against survivors of the same charter
        R["commercial"] = design(G, low & G.commercial, surv & G.commercial, NB, seed + 7)
        R["thrift"] = design(G, low & G.thrift, surv & G.thrift, NB // 2, seed + 8)
        R["t1_always"] = design(G, low & G.t1_always, surv & G.t1_always, NB, seed + 9)
        for kk in (0.10, 0.20): R[f"capture{int(kk*100)}"] = capture(G, kk); R[f"capture{int(kk*100)}_cap_ge3"] = capture(G, kk, mask=cap)
        R["capture"] = capture(G); R["capture_cap_ge3"] = capture(G, mask=cap); R["capture_commercial"] = capture(G, mask=G.commercial)
        # leave-one-origin-year-out, main design, key differences
        loyo = {}
        for yr in sorted(G.q.dt.year.unique()):
            m = G.q.dt.year != yr
            r = design(G[m], low[m], surv[m], 200, seed + yr, scores=["composite", "equity", "camels", "top2", "cnt90", "redflag", "weakest"], refs=["composite", "equity"])
            loyo[int(yr)] = {"auc": r["auc"], "vs_composite": r["vs_composite"], "vs_equity": r["vs_equity"]}
        R["loyo"] = loyo
        # Holm over the planned family (H1-H3 against the composite, main design)
        R["holm_H"] = holm({k: R["main"]["vs_composite"][k][3] for k in ("redflag", "cnt90", "top2")})
        res[w] = R
        print(w, json.dumps({k: R[k]["auc"] if isinstance(R[k], dict) and "auc" in R[k] else None for k in R}), flush=True)
    json.dump(res, open("data/v10.json", "w"), indent=1, default=float)
    print("done")
