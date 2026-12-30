"""Count observations removed because an FDIC ASSISTANCE event follows within 4 quarters (v10). Writes data/assist.json."""
import json, pandas as pd
from fdic_panel import build
O07 = [pd.Period(f"{y}Q{k}", "Q") for y in range(2006, 2013) for k in (1, 2, 3, 4)][3:]
O86 = [pd.Period(f"{y}Q{k}", "Q") for y in range(1986, 1993) for k in (1, 2, 3, 4)][3:]
out = {}
for w, fin, st, O, rule in (("07", "data/fin_2005_2014.parquet", "2006Q1", O07, False), ("86", "data/fin_1984_1995.parquet", "1985Q1", O86, True)):
    D, _ = build(fin, pd.Period(st, "Q"), O, cls="data/class.parquet", drop_rule=rule)
    D = D[D.q.isin(O)]; A = D[D.assist4]
    out[w] = {"obs": int(len(A)), "banks": int(A.CERT.nunique()), "low_npl_obs": int((A.p_npl < 75).sum()),
              "low_npl_banks": int(A[A.p_npl < 75].CERT.nunique())}
    print(w, out[w], flush=True)
json.dump(out, open("data/assist.json", "w"), indent=1)
