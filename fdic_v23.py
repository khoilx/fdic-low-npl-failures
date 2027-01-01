"""Controls for the capital-anchored combinations and the analyses committed in the plan. On the cached unified-run sample (data/v18_G*.parquet):
- Z-score + plain average (composite) and Z-score + CAMELS composite as controls for the tail-weighted hybrid;
- the fifteenth score (Z-score + equity + two-worst) reported;
- direct test against the tuned spline logit;
- Z-score with negative capital ranked riskiest (zfix), and the hybrid rebuilt on it;
- plan commitments: median-NPL failures, and a placebo outcome (non-failure exit within four quarters).
Usage: python fdic_v23.py NB WAVE:PART | merge  -> data/v23_parts/*.json, data/v23.json"""
import json, os, sys, glob, numpy as np, pandas as pd
import fdic_main as M
NB = int(sys.argv[1]); MODE = sys.argv[2]; os.makedirs("data/v23_parts", exist_ok=True)
FIN = {"07": "data/fin_2005_2014.parquet", "86": "data/fin_1984_1995.parquet"}; END = {"07": "2014Q4", "86": "1995Q4"}
SC = ["composite", "camels", "equity", "zscore", "zfix", "top2", "logit_spl", "hyb_z_top2", "hyb_z_comp", "hyb_z_camels", "hyb_z_eq", "hyb_z_eq_top2", "hyb_zfix_top2", "hyb_zfix_eq"]
RF = ["zscore", "zfix", "hyb_z_comp", "hyb_z_camels", "hyb_z_eq", "logit_spl", "composite"]
if MODE != "merge":
    w, part = MODE.split(":"); G = pd.read_parquet(f"data/v18_G{w}.parquet")
    num = G.roa + 100 * G.eq_ta
    # negative numerator: rank above every positive-numerator bank, more negative = riskier
    G["zfix"] = np.where(num < 0, 1e6 - num, G.zscore)
    pr = lambda s: G.groupby("q")[s].rank(pct=True)
    G["hyb_z_comp"] = (pr("zscore") + pr("composite")) / 2; G["hyb_z_camels"] = (pr("zscore") + pr("camels")) / 2
    G["hyb_zfix_top2"] = (pr("zfix") + pr("top2")) / 2; G["hyb_zfix_eq"] = (pr("zfix") + pr("equity")) / 2
    M.COMMON = SC
    surv = G.y4 == 0; low = G.low; cap = G.eq_ta >= 0.03
    X = pd.read_parquet(FIN[w], columns=["CERT", "REPDTE"]); X["q"] = pd.to_datetime(X.REPDTE.astype(str)).dt.to_period("Q")
    lastq = X.groupby("CERT").q.max(); G["lastq"] = G.CERT.map(lastq)
    failed = G.fq.notna()
    G["exit4"] = ~failed & (G.lastq > G.q) & (G.lastq <= G.q + 4) & (G.lastq < pd.Period(END[w], "Q"))
    clean = surv & ~G.exit4 & ~failed
    DES = {"main": (low, surv), "cap_ge3": (low & cap, surv & cap), "median_npl": ((G.y4 == 1) & (G.p_npl < 50), surv),
           "exit_low": (G.exit4 & (G.p_npl < 75), clean), "exit_low_cap": (G.exit4 & (G.p_npl < 75) & cap, clean & cap),
           "eq_nonneg": (low & (G.eq_ta >= 0), surv & (G.eq_ta >= 0))}
    p, n = DES[part]
    R = {part: M.design(G, p, n, NB, 23000 + list(DES).index(part) + (0 if w == "07" else 50), scores=SC, refs=RF,
                        pairs=[("top2", "composite"), ("hyb_z_top2", "zscore"), ("hyb_z_top2", "hyb_z_comp")])}
    R[part]["corr_z_zfix"] = round(float(G[["zscore", "zfix"]].corr("spearman").iloc[0, 1]), 3)
    R[part]["share_neg_num_low"] = round(float((num[low] < 0).mean()), 3)
    json.dump(R, open(f"data/v23_parts/{w}_{part}.json", "w"), default=float); print("done", MODE, flush=True)
else:
    out = {"n_boot": NB, "07": {}, "86": {}}
    for f in glob.glob("data/v23_parts/*.json"): out[os.path.basename(f)[:2]].update(json.load(open(f)))
    json.dump(out, open("data/v23.json", "w"), indent=1, default=float); print("saved")
