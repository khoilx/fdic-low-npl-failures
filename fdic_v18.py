"""v18: one unified run. Same common sample with assistance rows removed before ranking; every score (power means, OWA,
two-worst, Z-score hybrids, learners) evaluated on one bootstrap draw per design (NB = 2000, bank-clustered); Holm over the
full family of tail-weighted scores and hybrids against the Z-score; origin-block bootstrap for the key differences; bootstrap
intervals for bank-level top-5% counts. Output: data/v18.json."""
import json, sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import fdic_main as M
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
MODE = sys.argv[2] if len(sys.argv) > 2 else "all"   # prep | WAVE:PART | merge
import os; os.makedirs("data/v18_parts", exist_ok=True)
RS = [1.5, 2, 3, 4, 6, 8, 16]
def wauc(v, y, w):
    """pooled AUC of within-origin percentiles v with row weights w (ties counted half)."""
    ok = ~np.isnan(v); u, gi = np.unique(v[ok], return_inverse=True); k = len(u); wo = w[ok]; yo = y[ok]
    w1 = np.bincount(gi, wo * yo, k); w0 = np.bincount(gi, wo * (1 - yo), k); c0 = np.cumsum(w0) - w0
    return float((w1 * (c0 + 0.5 * w0)).sum() / (w1.sum() * w0.sum()))

def block(G, pos, neg, pairs, nb, seed):
    """origin-block bootstrap: resample origin quarters with replacement (keeps common shocks within a quarter together)."""
    keep = pos | neg; sub = G[keep]; y = pos[sub.index].to_numpy().astype(float)
    qs = np.sort(sub.q.unique()); qi = np.searchsorted(qs, sub.q.to_numpy()); rng = np.random.default_rng(seed)
    V = {s: sub.groupby("q")[s].rank(pct=True).to_numpy() for p in pairs for s in p}
    QW = [np.bincount(rng.integers(0, len(qs), len(qs)), minlength=len(qs)).astype(float) for _ in range(nb)]   # per-origin weights only
    out = {}
    for a, b in pairs:
        base = wauc(V[a], y, np.ones(len(y))) - wauc(V[b], y, np.ones(len(y)))
        d = np.array([wauc(V[a], y, q[qi]) - wauc(V[b], y, q[qi]) for q in QW])
        out[f"{a}-{b}"] = [round(base, 3), round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3),
                           min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))]
    return out

def bankcount(G, low, cap, scores, nb, seed):
    """distinct low-NPL failing banks flagged in the top 5% at least once; percentile CI by resampling failing banks."""
    flags = {s: G.groupby("q")[s].rank(ascending=False, method="first") <= G.groupby("q")[s].transform("count") * 0.05 for s in scores}
    out = {}
    for lab, m in (("all", low), ("cap", low & cap)):
        banks = np.sort(G.loc[m, "CERT"].unique()); hit = {s: np.isin(banks, G.loc[m & flags[s], "CERT"].unique()) for s in scores}
        rng = np.random.default_rng(seed); idx = [rng.integers(0, len(banks), len(banks)) for _ in range(nb)]
        r = {"n_banks": len(banks)}
        for s in scores:
            bs = np.array([hit[s][i].sum() for i in idx]); r[s] = [int(hit[s].sum()), int(np.percentile(bs, 2.5)), int(np.percentile(bs, 97.5))]
        for s in scores:
            if s == "zscore": continue
            d = np.array([(hit[s][i].astype(int) - hit["zscore"][i]).sum() for i in idx])
            r[f"{s}-zscore"] = [int(hit[s].sum() - hit["zscore"].sum()), int(np.percentile(d, 2.5)), int(np.percentile(d, 97.5))]
        out[lab] = r
    # cost side: top 5% flags per origin are the same number for every score; report all-failure precision
    out["precision"] = {s: round(float((flags[s] & (G.y4 == 1)).sum() / flags[s].sum()), 4) for s in scores}
    out["flags"] = int(flags[scores[0]].sum())
    return out


def prepare(w, G0):
    G = G0[G0[M.COMMON].notna().all(axis=1) & ~G0.assist4].copy(); G["assist4"] = False
    P = [c for c in G.columns if c.startswith("p_")]; X = G[P].to_numpy() / 100
    for r in RS: G[f"pm{r}"] = np.nanmean(X ** r, axis=1) ** (1 / r)
    srt = -np.sort(-np.nan_to_num(X, nan=-1), axis=1); nn = (~np.isnan(X)).sum(axis=1)
    def owa(wf):
        v = np.empty(len(G))
        for i, (row, k) in enumerate(zip(srt, nn)):
            wt = wf(np.arange(1, k + 1), k); v[i] = (row[:k] * wt).sum() / wt.sum()
        return v
    G["owa_lin"] = owa(lambda j, k: (k + 1 - j).astype(float)); G["owa_geo"] = owa(lambda j, k: 0.7 ** (j - 1))
    NC = [c for c in P if c not in ("p_eq_ta", "p_t1lev")]
    G["top2_nc"] = np.sort(G[NC].fillna(50).to_numpy(), axis=1)[:, -2:].mean(axis=1)
    pr = lambda s: G.groupby("q")[s].rank(pct=True)
    G["hyb_z_top2"] = (pr("zscore") + pr("top2")) / 2; G["hyb_z_sq"] = (pr("zscore") + pr("pm2")) / 2
    G["hyb_z_eq"] = (pr("zscore") + pr("equity")) / 2; G["hyb_z_top2nc"] = (pr("zscore") + pr("top2_nc")) / 2
    G["hyb_z_eq_top2"] = (pr("zscore") + pr("equity") + pr("top2")) / 3
    TAIL = [f"pm{r}" for r in RS] + ["owa_lin", "owa_geo", "top2"]
    HYB = ["hyb_z_top2", "hyb_z_sq", "hyb_z_eq", "hyb_z_top2nc", "hyb_z_eq_top2"]
    sc = ["composite", "equity", "zscore", "camels", "logit_spl", "xgbm", "cnt90", "redflag", "top2_nc"] + TAIL + HYB + (["gbm_pool"] if w == "07" else [])
    rf = ["composite", "zscore", "top2", "equity", "hyb_z_eq", "xgbm"] + (["gbm_pool"] if w == "07" else [])
    return G

SEED = {"07": 18007, "86": 18086}
def lists(w):
    TAIL = [f"pm{r}" for r in RS] + ["owa_lin", "owa_geo", "top2"]
    HYB = ["hyb_z_top2", "hyb_z_sq", "hyb_z_eq", "hyb_z_top2nc", "hyb_z_eq_top2"]
    sc = ["composite", "equity", "zscore", "camels", "logit_spl", "xgbm", "cnt90", "redflag", "top2_nc"] + TAIL + HYB + (["gbm_pool"] if w == "07" else [])
    rf = ["composite", "zscore", "top2", "equity", "hyb_z_eq", "xgbm"] + (["gbm_pool"] if w == "07" else [])
    return sc, rf
if MODE == "prep":
    A = pd.read_parquet("data/P07.parquet"); B = pd.read_parquet("data/P86.parquet")
    feat = [c for c in A.columns if c.startswith("p_") and c in B.columns]
    trB = B[~B.assist4]; A["gbm_pool"] = np.nan
    for o in sorted(A.q.unique()):
        trA = A[(A.q <= o - 4) & ~A.assist4]; tr = pd.concat([trB[feat + ["y4"]], trA[feat + ["y4"]]])
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[feat].fillna(50), tr.y4)
        idx = A.q == o; A.loc[idx, "gbm_pool"] = m.predict_proba(A.loc[idx, feat].fillna(50))[:, 1]
    for w, G0 in (("07", A), ("86", B)): prepare(w, G0).to_parquet(f"data/v18_G{w}.parquet"); print("prep", w, flush=True)
elif MODE != "merge":
    w, part = MODE.split(":"); G = pd.read_parquet(f"data/v18_G{w}.parquet"); seed = SEED[w]; sc, rf = lists(w)
    surv = G.y4 == 0; low = G.low; cap = G.eq_ta >= 0.03; crf = G.BKCLASS.isin(["N", "NM", "SM", "SB", "SI"])
    DES = {"main": (low, surv, NB), "cap_ge3": (low & cap, surv & cap, NB), "callrep": (low & crf, surv & crf, NB),
           "callrep_cap_ge3": (low & crf & cap, surv & crf & cap, NB), "cap_lt3": (low & ~cap, surv & ~cap, NB // 4), "all_fail": (G.y4 == 1, surv, NB // 4)}
    R = {}
    if part in DES:
        p, n, nb = DES[part]; i = list(DES).index(part)
        R[part] = M.design(G, p, n, nb, seed + i, scores=sc, refs=rf)
    else:   # extras
        KP = [("hyb_z_top2", "zscore"), ("hyb_z_top2", "hyb_z_eq"), ("hyb_z_top2", "top2"), ("pm2", "composite"), ("pm2", "zscore"), ("hyb_z_top2nc", "zscore")]
        R["block_main"] = block(G, low, surv, KP, NB, seed + 50); R["block_cap_ge3"] = block(G, low & cap, surv & cap, KP, NB, seed + 51)
        for k in (0.05, 0.10):
            R[f"capture{int(k*100)}"] = M.capture(G, k, scores=sc); R[f"capture{int(k*100)}_cap_ge3"] = M.capture(G, k, scores=sc, mask=cap)
        R["bank"] = bankcount(G, low, cap, ["zscore", "equity", "top2", "pm2", "hyb_z_top2", "hyb_z_eq", "composite"], NB, seed + 60)
    json.dump(R, open(f"data/v18_parts/{w}_{part}.json", "w"), default=float); print("done", MODE, flush=True)
else:
    import glob
    out = {"n_boot": NB, "r": RS, "07": {}, "86": {}}
    for f in glob.glob("data/v18_parts/*.json"):
        w = os.path.basename(f)[:2]; out[w].update(json.load(open(f)))
    # Holm:     every tail-weighted score and every hybrid against the Z-score, four low-NPL designs, both waves
    ps = {f"{w}:{d}:{s}": out[w][d]["vs_zscore"][s][3] for w in ("07", "86") for d in ("main", "cap_ge3", "callrep", "callrep_cap_ge3")
          for s in ["pm1.5", "pm2", "pm3", "pm4", "pm6", "pm8", "pm16", "owa_lin", "owa_geo", "top2", "hyb_z_top2", "hyb_z_sq", "hyb_z_eq", "hyb_z_top2nc", "hyb_z_eq_top2"]}
    from scipy.stats import norm
    def pn(v):   # normal-approximation p from the bootstrap percentile interval (resolves below 1/NB)
        se = max((v[2] - v[1]) / 3.92, 1e-6); return float(2 * norm.sf(abs(v[0]) / se))
    psn = {k: pn(out[k.split(":")[0]][k.split(":")[1]]["vs_zscore"][k.split(":")[2]]) for k in ps}
    out["holm_vs_z_norm"] = M.holm(psn); out["p_vs_z_norm"] = psn
    out["holm_vs_z"] = M.holm(ps); out["holm_m"] = len(ps); out["holm_floor"] = len(ps) * 2 / NB
    ps2 = {f"{w}:{d}:{s}": out[w][d]["vs_composite"][s][3] for w in ("07", "86") for d in ("main", "cap_ge3")
           for s in ["pm1.5", "pm2", "pm3", "pm4", "pm6", "pm8", "pm16", "owa_lin", "owa_geo", "top2"]}
    out["holm_vs_comp"] = M.holm(ps2); out["holm2_m"] = len(ps2)
    json.dump(out, open("data/v18.json", "w"), indent=1, default=float); print("saved")
