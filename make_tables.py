"""Build every table of the manuscript from the result files in results_published/ (or data/ with --data).
Writes output/tables/Table_*.csv and output/tables/tables.md. Usage: python make_tables.py [--data]"""
import sys, os, json, csv, re
os.makedirs("output/tables", exist_ok=True)
D = "data" if "--data" in sys.argv else "results_published"
_open = open
def open(p, *a, **k):
    if isinstance(p, str) and p.startswith("data/") and p.endswith(".json"): p = os.path.join(D, p[5:])
    return _open(p, *a, **k)
MD = []
def T(cap, rows, note, first=2600, now=False):
    num = re.match(r"Table (\w+)\.", cap).group(1)
    with _open(f"output/tables/Table_{num}.csv", "w", newline="", encoding="utf-8-sig") as fh: csv.writer(fh).writerows(rows)
    MD.append(f"### {cap}\n\n| " + " | ".join(rows[0]) + " |\n|" + "---|" * len(rows[0]) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows[1:]) + f"\n\n{note}\n")
def P(*a, **k): pass
H1 = H2 = FIG = P
DEFER = []; APPX = []
V18P = "data/v18.json"
V = json.load(open("data/v10.json")); DS = json.load(open("data/desc10.json")); CH = json.load(open("data/v11_charter.json"))
AS = json.load(open("data/assist.json")); SIM = json.load(open("data/sim.json")); S2 = json.load(open("data/sim2.json"))
C23 = json.load(open("data/c2023.json")); NB = V["n_boot"]; META = json.load(open("data/panel_meta.json")); SN = json.load(open("data/v13_sens.json")); PL = json.load(open("data/v13_pool.json"))
TL = json.load(open("data/v15_tail.json")); TA, TB = TL["07"], TL["86"]; D15 = json.load(open("data/desc15.json"))
H = json.load(open("data/v16_hyb.json")); HA, HB = H["07"], H["86"]; S16 = {g["f"]: g for g in json.load(open("data/sim16.json"))["grid"]}
X18 = json.load(open(V18P)); XA, XB = X18["07"], X18["86"]; TA, TB = XA, XB; TL = X18; HO = json.load(open("data/v18_hold.json")); Y = json.load(open("data/v23.json")); YA, YB = Y["07"], Y["86"]
def yf(Yw, des, s, ref="zscore"): return fm(Yw[des]["vs_" + ref][s])
def yp(Yw, des, a, b): return fm(Yw[des][f"{a}-{b}"])
def xf(Xw, des, s, ref="zscore"): return fm(Xw[des]["vs_" + ref][s])
def bf(Xw, des, k): return fm(Xw["block_" + des][k])
def bc(Xw, grp, s): v = Xw["bank"][grp][s]; return f"{v[0]} [{v[1]}, {v[2]}]"
def sd_(x): return "0" if x == 0 else (f"+{x}" if x > 0 else f"−{-x}")
def bd(Xw, grp, s): v = Xw["bank"][grp][s + "-zscore"]; return f"{sd_(v[0])} [{sd_(v[1])}, {sd_(v[2])}]"
hz = X18["holm_vs_z_norm"]; hz_max = lambda des, s: max(hz[f"{w}:{des}:{s}"] for w in ("07", "86"))
def hpn(x): return "< 0.001" if x < 0.001 else f"= {x:.3f}"
HY = ("hyb_z_eq", "hyb_z_sq", "hyb_z_top2")
hmax = max(H["holm_hyb_vs_z"][f"{w}:{d_}:hyb_z_top2"] for w in ("07", "86") for d_ in ("main", "cap_ge3", "callrep", "callrep_cap_ge3"))
loA = min(v["vs_zscore"][0] for v in HA["loyo"].values()); hiA = max(v["vs_zscore"][0] for v in HA["loyo"].values())
loB = min(v["vs_zscore"][0] for v in HB["loyo"].values()); hiB = max(v["vs_zscore"][0] for v in HB["loyo"].values())
def hf(Hw, des, s, ref="zscore"): return fm(Hw[des]["vs_" + ref][s])
def tf(Rw, des, s, ref): return fm(Rw[des]["vs_" + ref][s])
def ta(Rw, des, s): return f3(Rw[des]["auc"][s])
tA = sum(x["tuned"] for x in META["tuning07"]); tB = sum(x["tuned"] for x in META["tuning86"]); untA = [x["origin"] for x in META["tuning07"] if not x["tuned"]]
A, B = V["07"], V["86"]; DA, DB = DS["07"], DS["86"]
f3 = lambda x: f"{x:.3f}"; sg = lambda x: ("+" if x >= 5e-4 else ("−" if x <= -5e-4 else "")) + f"{abs(x):.3f}"
def au(R, des, s): return f3(R[des]["auc"][s])
def fm(v): m, lo, hi = v[:3]; return f"{sg(m)} [{sg(lo)}, {sg(hi)}]"
def df(R, des, s, ref="composite"): return fm(R[des]["vs_" + ref][s])
def dc(w, des, s, ref="composite"): return fm(CH[w][des]["vs_" + ref][s])
def hp(x): return "< 0.003" if x < 0.003 else f"= {x:.3f}"
pct = lambda x: f"{100 * x:.0f}%"
sim = {(g["regime"], g["D"], g["m"]): g for g in SIM["grid"]}
s2 = {(g["m"], g["n_fail_train"]): g for g in S2["grid"]}
LAB = {"composite": "Ratio composite", "camels": "CAMELS composite", "zscore": "Bank Z-score", "logit": "Logit (linear)",
       "logit_spl": "Spline logit, tuned", "gbm_t": "Gradient boosting, tuned", "xgbm": "Boosting trained on the other wave",
       "iforest": "Isolation Forest", "equity": "Equity ratio only", "tier1": "Tier 1 leverage only", "sqmean": "Mean of squared percentiles",
       "weakest": "Weakest-link rating", "redflag": "Red-flag maximum", "cnt90": "Count of percentiles ≥ 90", "top2": "Mean of two worst percentiles",
       "pm2": "Mean of squared percentiles", "owa_geo": "OWA, geometric weights", "owa_lin": "OWA, linear weights", "gbm_pool": "Boosting, pooled waves",
       "hyb_z_eq": "Z-score + equity", "hyb_z_sq": "Z-score + squared", "hyb_z_top2": "Z-score + two-worst",
       "hyb_z_top2nc": "Z-score + two-worst, non-capital", "hyb_z_comp": "Z-score + ratio composite", "hyb_z_camels": "Z-score + CAMELS composite", "hyb_z_eq_top2": "Z-score + equity + two-worst", "gbm_hist": "Boosting trained on both waves"}
for _r in (1.5, 3, 4, 6, 8, 16): LAB[f"pm{_r}"] = f"Power mean, r = {_r}"
nA, nB = A["common"]["common_n_origins"], B["common"]["common_n_origins"]
lo_A = min(v['vs_composite']['top2'][0] for v in A['loyo'].values()); hi_A = max(v['vs_composite']['top2'][0] for v in A['loyo'].values())
lo_B = min(v['vs_composite']['top2'][0] for v in B['loyo'].values()); hi_B = max(v['vs_composite']['top2'][0] for v in B['loyo'].values())
ca, cb = D15["07"]["conc_low"], D15["86"]["conc_low"]; kA, kB = D15["07"]["conc_low_cap"], D15["86"]["conc_low_cap"]
def cp(R, s, k="capture"): c = R[k][s]; return c["low_hits"]

# ---------------------------------------------------------------- front matter

# ---------------------------------------------------------------- 1. Introduction

# ---------------------------------------------------------------- 2. Mechanism
g13 = sim[("random", 3.0, 13)]; g3 = sim[("random", 3.0, 3)]; c6 = sim[("capital", 3.0, 6)]
a25, a100, a400, a1600 = s2[(3, 25)], s2[(3, 100)], s2[(3, 400)], s2[(3, 1600)]


# ---------------------------------------------------------------- 3. Data and methods

# ---------------------------------------------------------------- 4. Who are the low-NPL failures
ma, mb = D15["07"]["median"], D15["86"]["median"]
rows = [["Median at the origin", "2007–13: failed, high NPL", "2007–13: failed, low NPL", "2007–13: survivors", "1986–92: failed, high NPL", "1986–92: failed, low NPL", "1986–92: survivors"]]
for lab, k in [("Equity / assets (%)", "eq_ta"), ("Tier 1 leverage (%)", "t1lev"), ("Noncurrent loans / loans (%)", "npl"), ("Return on assets (%)", "roa"),
               ("Net interest margin (%)", "nim"), ("Brokered / total deposits (%)", "bro"), ("Loans / deposits (%)", "ltd"), ("Core deposits / assets (%)", "core"), ("Cash and securities / assets (%)", "liq")]:
    rows.append([lab] + [f"{m[g][k]:.2f}" for m in (ma, mb) for g in ("fail_high", "fail_low", "surv")])
rows.append(["Low-NPL failures: equity < 3% / negative (% of obs.)", "", f"{pct(A['describe']['low_eq_lt3'])} / {pct(A['describe']['low_eq_neg'])}", "", "", f"{pct(B['describe']['low_eq_lt3'])} / {pct(B['describe']['low_eq_neg'])}", ""])
rows.append(["Low-NPL failures: thrift share / equity in worst decile (% of obs.)", "", f"{pct(ca['thrift'])} / {pct(ca['eq_pct_ge90'])}", "", "", f"{pct(cb['thrift'])} / {pct(cb['eq_pct_ge90'])}", ""])
rows.append(["Bank-origin observations"] + [f"{D15[w]['n'][g]:,}" for w in ("07", "86") for g in ("fail_high", "fail_low", "surv")])
T("Table 1. Median ratios at the origin by outcome group in the two waves.", rows,
  "Note: ratios in percent. Low NPL = noncurrent-loan ratio below the 75th percentile at the origin; failure groups contain banks that fail (FDIC resolution type FAILURE) within four quarters; observations followed by an assistance transaction are excluded. All medians and shares are computed on the common evaluation sample used for every score (Section 3.3). Thrift = charter classes SA, SB, SI and SL. Tier 1 leverage is zero or missing for many savings associations before 1990 (Appendix A.2). Source: FDIC BankFind Suite; authors' calculations.", first=2400)

# ---------------------------------------------------------------- 5. Results
order = ["composite", "camels", "zscore", "logit", "logit_spl", "gbm_t", "xgbm", "iforest", "equity", "tier1", "sqmean", "weakest", "redflag", "cnt90", "top2"]
rows = [["Score", "2007–13: all failures", "2007–13: low NPL vs all", "2007–13: low NPL vs low-NPL survivors", "1986–92: all failures", "1986–92: low NPL vs all", "1986–92: low NPL vs low-NPL survivors"]]
for s in order:
    rows.append([LAB[s]] + [au(R, des, s) for R in (A, B) for des in ("all_fail", "main", "matched")])
rows.append(["Failing bank-origins (banks)"] + [f"{R[des]['n_pos_obs']:,} ({R[des]['n_pos_banks']:,})" for R in (A, B) for des in ("all_fail", "main", "matched")])
T("Table 2. Pooled AUC by score, design and wave, common evaluation sample.", rows,
  f"Note: AUC on within-origin percentiles pooled over {nA} origins (2007–13, from 2008Q1) and {nB} origins (1986–92); every score is evaluated on the same bank-origins, which include 487 of the 491 failing institutions of 2007–2013 and 1,845 of the 1,849 of 1986–1992 (the others lack a bank-origin on which every score is defined). Learners are re-estimated at each origin on earlier origins with known outcomes; boosting trained on the other wave uses the thirteen ratios available in both waves. Differences and intervals are in Tables A1 and A2.", first=2900)
rows = [["Score", "vs ratio composite", "vs CAMELS composite", "vs equity only", "vs Bank Z-score", "vs spline logit, tuned", "vs boosting, tuned", "vs boosting, other wave"]]
for R, w in ((A, "2007–13"), (B, "1986–92")):
    for s in ("top2", "cnt90", "redflag", "weakest"):
        rows.append([f"{w}: {LAB[s]}"] + [df(R, "main", s, ref) for ref in ("composite", "camels", "equity", "zscore", "logit_spl", "gbm_t", "xgbm")])
T("Table A1. Differences in pooled AUC between worst-ratio scores and seven references, low-NPL failures against all survivors.", rows,
  f"Note: 95% bootstrap intervals, {NB:,} replications resampling failing and surviving banks, from the main evaluation run; the same comparisons in Table 4 and Section 5.5 come from the unified run of Section 5.5 and can differ by 0.001 in an interval bound; common evaluation sample. Holm-adjusted p for the planned differences from the ratio composite: 2007–13 two-worst {hp(A['holm_H']['top2'])}, count {hp(A['holm_H']['cnt90'])}, red-flag {hp(A['holm_H']['redflag'])} (exploratory in this wave); 1986–92 (H1–H3) all {hp(max(B['holm_H'].values()))}. Other intervals are unadjusted.", first=2200)
rows = [["Stratum (failing bank-origins / banks)", "Composite AUC", "Equity-only AUC", "Two-worst − composite", "Count − composite", "Two-worst − equity only", "Two-worst − Z-score"]]
STR = [("cap_ge3", "Equity ≥ 3%"), ("cap_ge5", "Equity ≥ 5%"), ("cap_ge8", "Equity ≥ 8%"), ("cap_lt3", "Equity < 3%"), ("commercial", "Commercial banks"), ("thrift", "Thrifts"), ("t1_always", "Tier 1 always reported")]
for R, w in ((A, "2007–13"), (B, "1986–92")):
    for k, lab in STR:
        r = R[k]; zc = df(R, k, "top2", "zscore") if "vs_zscore" in r and "top2" in r["vs_zscore"] else "—"
        rows.append([f"{w}: {lab} ({r['n_pos_obs']:,} / {r['n_pos_banks']})", au(R, k, "composite"), au(R, k, "equity"), df(R, k, "top2"), df(R, k, "cnt90"), df(R, k, "top2", "equity"), zc])
for w, lab in (("07", "2007–13"), ("86", "1986–92")):
    for k, nm in (("callrep", "Call-report filers"), ("callrep_cap_ge3", "Call-report filers, equity ≥ 3%")):
        r = CH[w][k]; rows.append([f"{lab}: {nm} ({r['n_pos_obs']:,} / {r['n_pos_banks']})", f3(r['auc']['composite']), f3(r['auc']['equity']), dc(w, k, "top2"), dc(w, k, "cnt90"), dc(w, k, "top2", "equity"), dc(w, k, "top2", "zscore")])
T("Table A2. Low-NPL failures against survivors in the same stratum.", rows,
  f"Note: strata are defined by the bank's own equity to assets or FDIC charter class at the origin; survivors are drawn from the same stratum; common evaluation sample. Thrifts = classes SA, SB, SI, SL; call-report filers = commercial and savings banks (N, NM, SM, SB, SI). 95% bootstrap intervals: {NB:,} replications for equity ≥ 3%, commercial banks and Tier 1 always reported; {NB//2:,} for equity < 3%, thrifts and call-report filers; {NB//4} for equity ≥ 5% and ≥ 8% (no Z-score column computed). Within the equity < 3% strata a composite AUC below 0.5 means that the failing banks look better than equally undercapitalised survivors on the remaining ratios. The 2007–13 thrift stratum contains only {A['thrift']['n_pos_banks']} failing banks.", first=3000)
SCR = ("composite", "camels", "zscore", "logit_spl", "xgbm", "gbm_pool", "equity", "redflag", "cnt90", "top2", "pm2", "owa_geo", "hyb_z_eq", "hyb_z_sq", "hyb_z_top2")
for _s in ("composite", "zscore", "top2", "equity"):
    for _w in ("07", "86"): assert X18[_w]["capture5"][_s]["low_hits"] == V[_w]["capture"][_s]["low_hits"], _s
def tc(Tw, s, k):
    return str(Tw[k][s]["low_hits"]) if s in Tw[k] else "—"
rows = [["Screen", "2007–13: all, top 5%", "2007–13: all, top 10%", "2007–13: equity ≥ 3%, top 5%", "2007–13: equity ≥ 3%, top 10%", "2007–13: precision, top 5%",
         "1986–92: all, top 5%", "1986–92: all, top 10%", "1986–92: equity ≥ 3%, top 5%", "1986–92: equity ≥ 3%, top 10%", "1986–92: precision, top 5%"]]
for s_ in SCR:
    rows.append([LAB[s_]] + [x for Tw in (TA, TB) for x in [tc(Tw, s_, k) for k in ("capture5", "capture10", "capture5_cap_ge3", "capture10_cap_ge3")] + [f3(Tw["capture5"][s_]["precision"]) if s_ in Tw["capture5"] else "—"]])
T("Table 3. Low-NPL failure observations captured among the highest-ranked banks at each origin.", rows,
  f"Note: counts of low-NPL failure observations among the 5% and 10% highest-ranked banks at each origin, pooled over the common evaluation sample (totals: {TA['capture5']['composite']['low_pos']} in 2007–13 and {TB['capture5']['composite']['low_pos']:,} in 1986–92; with equity ≥ 3%, {TA['capture5_cap_ge3']['composite']['low_pos']} and {TB['capture5_cap_ge3']['composite']['low_pos']}). All banks are ranked; the equity ≥ 3% columns count capitalised low-NPL failures among the same flags. Precision = share of flagged bank-origins that fail within four quarters (all failures). The pooled-waves learner exists only for 2007–13. Tail-weighted and hybrid scores were specified after the main analyses (Section 5.5).", first=2300)
TS = ["composite", "pm1.5", "pm2", "pm3", "pm4", "pm6", "pm8", "pm16", "owa_lin", "owa_geo", "top2", "equity", "zscore", "hyb_z_eq", "hyb_z_sq", "hyb_z_top2", "hyb_z_top2nc"]
XD = [(XA, "main"), (XA, "cap_ge3"), (XB, "main"), (XB, "cap_ge3")]
rows = [["Score", "2007–13: all low-NPL failures", "2007–13: equity ≥ 3%", "1986–92: all low-NPL failures", "1986–92: equity ≥ 3%"]]
for s_ in TS: rows.append([LAB[s_] if s_ != "composite" else "Ratio composite (r = 1)"] + [ta(Xw, d_, s_) for Xw, d_ in XD])
for s_ in ("pm2", "top2", "hyb_z_eq", "hyb_z_sq", "hyb_z_top2", "hyb_z_top2nc"): rows.append([f"Difference from Z-score: {LAB[s_]}"] + [xf(Xw, d_, s_) for Xw, d_ in XD])
rows.append(["Same, origin-block bootstrap: Z-score + two-worst"] + [bf(Xw, d_, "hyb_z_top2-zscore") for Xw, d_ in XD])
rows.append(["Difference from two-worst: Z-score + two-worst"] + [xf(Xw, d_, "hyb_z_top2", "top2") for Xw, d_ in XD])
rows.append(["Difference from Z-score + equity: Z-score + two-worst"] + [xf(Xw, d_, "hyb_z_top2", "hyb_z_eq") for Xw, d_ in XD])
rows.append(["Failing bank-origins (banks)"] + [f"{Xw[d_]['n_pos_obs']:,} ({Xw[d_]['n_pos_banks']})" for Xw, d_ in XD])
T("Table 4. Tail-weighted and hybrid scores: pooled AUC and differences from the Bank Z-score, low-NPL failures against survivors in the same stratum.", rows,
  f"Note: power mean M_r = (mean of (p/100)^r)^(1/r) over a bank's reported percentiles; OWA = ordered weighted average of the ranked percentiles; hybrids average the within-origin ranks of the Z-score and of the named score with equal weights; non-capital = two-worst score computed without equity and Tier 1 leverage. All scores were specified after the main analyses and have no fitted parameters; ranks are computed among the bank-quarters retained for evaluation. All entries come from one bootstrap run: 95% intervals from {X18['n_boot']:,} replications resampling failing and surviving banks; the origin-block row resamples whole origin quarters ({X18['n_boot']:,} replications). Intervals are unadjusted; Holm-adjusted p-values over {X18['holm_m']} comparisons with the Z-score (fifteen tail-weighted and hybrid scores, four designs, two waves) are given in the text. Common evaluation sample.", first=3000)
hz86 = max(hz[f"86:{d_}:hyb_z_top2"] for d_ in ("main", "cap_ge3", "callrep", "callrep_cap_ge3")); hz07 = min(hz[f"07:{d_}:hyb_z_top2"] for d_ in ("main", "cap_ge3", "callrep", "callrep_cap_ge3"))
CS = ["zscore", "hyb_z_eq", "hyb_z_comp", "hyb_z_camels", "hyb_z_top2", "hyb_z_eq_top2", "logit_spl"]
YD = [(YA, "main"), (YA, "cap_ge3"), (YB, "main"), (YB, "cap_ge3")]
rows = [["Score", "2007–13: all low-NPL failures", "2007–13: equity ≥ 3%", "1986–92: all low-NPL failures", "1986–92: equity ≥ 3%"]]
for s_ in CS: rows.append([LAB[s_]] + [f3(Yw[d_]["auc"][s_]) for Yw, d_ in YD])
for s_ in ("hyb_z_comp", "hyb_z_camels", "hyb_z_eq", "hyb_z_top2", "hyb_z_eq_top2"): rows.append([f"Difference from Z-score: {LAB[s_]}"] + [yf(Yw, d_, s_) for Yw, d_ in YD])
rows.append(["Z-score + two-worst minus Z-score + ratio composite"] + [yf(Yw, d_, "hyb_z_top2", "hyb_z_comp") for Yw, d_ in YD])
rows.append(["Z-score + two-worst minus Z-score + CAMELS composite"] + [yf(Yw, d_, "hyb_z_top2", "hyb_z_camels") for Yw, d_ in YD])
rows.append(["Z-score + two-worst minus spline logit"] + [yf(Yw, d_, "hyb_z_top2", "logit_spl") for Yw, d_ in YD])
T("Table 5. Capital-anchored combinations: pooled AUC and differences, low-NPL failures against survivors in the same stratum.", rows,
  f"Note: combinations average within-origin ranks with equal weights. 95% bootstrap intervals, {Y['n_boot']:,} bank-clustered replications in one run on the sample of Table 4; AUCs agree with Table 4. All combinations were specified after the main analyses; the ratio-composite and CAMELS controls were added at a late stage of the analysis. The spline logit and the equity ratio have the same AUC (0.752) among 2007–13 capitalised banks by coincidence: their within-origin rank correlation there is 0.44. Intervals for the same comparisons in Table 4 (2,000 replications, separate run) can differ by 0.001. Common evaluation sample.", first=3000)
def ahead(v, yes, no): return yes if v[1] > 0 else (no if v[2] >= 0 else "behind")
PD = [(YA, "median_npl", "2007–13: failures with NPL below the median"), (YB, "median_npl", "1986–92: failures with NPL below the median"),
      (YA, "exit_low", "2007–13: placebo, low-NPL non-failure exits"), (YB, "exit_low", "1986–92: placebo, low-NPL non-failure exits")]
rows = [["Design (bank-origins / banks)", "Composite AUC", "Z-score AUC", "Two-worst − composite", "Z-score + two-worst − Z-score", "Z-score + two-worst − Z-score + composite"]]
PD = [(YA, "main", "2007–13: low-NPL failures (main design)"), (YB, "main", "1986–92: low-NPL failures (main design)")] + PD
for Yw, d_, lab in PD:
    r = Yw[d_]; rows.append([f"{lab} ({r['n_pos_obs']:,} / {r['n_pos_banks']:,})", f3(r['auc']['composite']), f3(r['auc']['zscore']), yp(Yw, d_, 'top2', 'composite'), yp(Yw, d_, 'hyb_z_top2', 'zscore'), yp(Yw, d_, 'hyb_z_top2', 'hyb_z_comp')])
T("Table 6. Analyses committed in the 1986–1992 plan, with the main design for comparison, both waves, common evaluation sample.", rows,
  f"Note: placebo positives are banks that leave the call-report panel within four quarters without failing or receiving assistance (mostly mergers), with NPL below the 75th percentile; they are compared with banks that neither fail nor exit. Main-design rows come from this run and can differ by 0.001 in an interval bound from Tables 4 and A1. 95% bootstrap intervals, {Y['n_boot']:,} bank-clustered replications.", first=3000)
HS = ["composite", "equity", "zscore", "pm2", "top2", "hyb_z_eq", "hyb_z_top2", "gbm_hist"]
rows = [["Score", "All failures: AUC", "Low NPL: AUC", "Low NPL, equity ≥ 3%: AUC", "All failures: difference from Z-score", "Low NPL: difference from Z-score", "Last report in top 5% (banks)"]]
for s_ in HS:
    rows.append([LAB[s_], f3(HO["all_fail"]["auc"][s_]), f3(HO["low"]["auc"][s_]), f3(HO["low_cap_ge3"]["auc"][s_]),
                 "—" if s_ == "zscore" else fm(HO["all_fail"]["vs_zscore"][s_]), "—" if s_ == "zscore" else fm(HO["low"]["vs_zscore"][s_]), str(HO["last_in_top5"][s_])])
rows.append(["Failing bank-origins (banks)", f"{HO['all_fail']['n_pos_obs']} ({HO['all_fail']['n_pos_banks']})", f"{HO['low']['n_pos_obs']} ({HO['low']['n_pos_banks']})", f"{HO['low_cap_ge3']['n_pos_obs']} ({HO['low_cap_ge3']['n_pos_banks']})", "", "", f"of {HO['last_n']}"])
T("Table 7. Out-of-period check: failures of 2015–2026, origins 2014Q4–2025Q3.", rows,
  f"Note: all screens are computed exactly as in the two waves; boosting is trained once on all origins of both waves and not re-estimated. {HO['n_origins']} quarterly origins, {HO['obs']:,} bank-origins; survivors are all non-failing banks. 95% intervals from {HO['n_boot']:,} bank-clustered replications. Last column: failing banks whose last call report before failure ranks in the top 5% of all banks in that quarter. Failures by year: " + ", ".join(f"{k} {v}" for k, v in HO["fail_years"].items()) + ".", first=2600)
R_ = {r["cert"]: r for r in C23}; svb, sig, frb, pul = R_[24735], R_[57053], R_[59017], R_[28611]

# ---------------------------------------------------------------- 6. Discussion
rows = [["Share f of capital-led failures", "Ratio composite", "Capital ratio only", "Two-worst score", "Capital + two-worst hybrid"]]
for g in json.load(open("data/sim16.json"))["grid"]: rows.append([f"{g['f']:.2f}", f"{g['composite']:.3f}", f"{g['equity']:.3f}", f"{g['top2']:.3f}", f"{g['hyb_eq_top2']:.3f}"])
T("Table B1. Third simulation: AUC when a share f of failing banks has capital-led distress.", rows, "Note: K = 13 ratios, ρ = 0.3, distress length D = 3; capital-led failures put half the distress on capital and the rest on two other ratios, the others put it on three varying non-capital ratios; 20 runs per setting.", first=3000)
SA_, SB_ = SN["07"], SN["86"]
def sn(Rr, des, a, b): return fm(Rr[des]["vs_" + b][a])

_open("output/tables/tables.md", "w", encoding="utf-8").write("\n".join(MD)); print(len(MD), "tables written to output/tables/")
