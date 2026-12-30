"""v11 additions: call-report filers (commercial and savings banks: N, NM, SM, SB, SI) vs savings associations (SA, SL),
on the common evaluation sample. Writes data/v11_charter.json."""
import json, pandas as pd
import fdic_main as M
SC = M.SC; out = {}
for w, seed in (("07", 4026), ("86", 3990)):
    G = pd.read_parquet(f"data/P{w}.parquet"); G = G[G[SC].notna().all(axis=1) | G.assist4].copy()
    surv = G.y4 == 0; cap = G.eq_ta >= 0.03
    cr = G.BKCLASS.isin({"N", "NM", "SM", "SB", "SI"}); sa = G.BKCLASS.isin({"SA", "SL"})
    out[w] = {"t1zero_low_callrep": round(float((G[G.low & cr].t1lev.fillna(0) <= 0).mean()), 3),
              "t1zero_low_sa": round(float((G[G.low & sa].t1lev.fillna(0) <= 0).mean()), 3),
              "low_banks_callrep": int(G[G.low & cr].CERT.nunique()), "low_banks_sa": int(G[G.low & sa].CERT.nunique())}
    for nm, m in (("callrep", cr), ("callrep_cap_ge3", cr & cap), ("sa", sa)):
        if (G.low & m).sum() >= 20:
            out[w][nm] = M.design(G, G.low & m, surv & m, 2000, seed, refs=["composite", "equity", "zscore"])
            print(w, nm, out[w][nm]["n_pos_banks"], {s: out[w][nm]["vs_composite"][s][:3] for s in ("top2", "cnt90", "equity")}, flush=True)
    print(w, {k: v for k, v in out[w].items() if not isinstance(v, dict)}, flush=True)
json.dump(out, open("data/v11_charter.json", "w"), indent=1, default=float)
