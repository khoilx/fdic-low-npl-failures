import json, urllib.request, time, pandas as pd, sys
OUT = "data/"
F = "CERT,REPDTE,ASSET,EQ,NCLNLS,P3LNLS,LNLSGR,LNATRES,NTLNLS,ELNATR,NETINC,ROA,NIMY,INTINC,OA,ORE,DEP,BRO,CHBAL,SC,EQV,RBCT1J,IDT1RWAJR,RBC1AAJ,LNRE,LNCI,LNCON,COREDEP,FREPP,OTHBOR"
def get(url):
    for i in range(5):
        try: return json.load(urllib.request.urlopen(url, timeout=120))
        except Exception as e: time.sleep(5)
    raise RuntimeError(url)
rows = []
for y in range(1984, 1996):
    for md in ("0331", "0630", "0930", "1231"):
        d = f"{y}{md}"; off = 0
        while True:
            js = get(f"https://api.fdic.gov/banks/financials?filters=REPDTE:{d}&fields={F}&limit=10000&offset={off}")
            rows += [r["data"] for r in js["data"]]; off += 10000
            if off >= js["meta"]["total"]: break
        print(d, len(rows), flush=True)
pd.DataFrame(rows).to_parquet(OUT + "fin_1984_1995.parquet")
