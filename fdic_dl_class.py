"""Download the quarterly FDIC charter class (BKCLASS) for both waves, and full call-report items for 2019-2024."""
import json, urllib.request, time, pandas as pd
OUT = "data/"
FULL = "CERT,REPDTE,ASSET,EQ,NCLNLS,P3LNLS,LNLSGR,LNATRES,NTLNLS,ELNATR,NETINC,ROA,NIMY,INTINC,OA,ORE,DEP,BRO,CHBAL,SC,EQV,RBCT1J,IDT1RWAJR,RBC1AAJ,LNRE,LNCI,LNCON,COREDEP,FREPP,OTHBOR,BKCLASS"
def get(url):
    for i in range(5):
        try: return json.load(urllib.request.urlopen(url, timeout=120))
        except Exception: time.sleep(5)
    raise RuntimeError(url)
from concurrent.futures import ThreadPoolExecutor
def one(d, fields):
    rows, off = [], 0
    while True:
        js = get(f"https://api.fdic.gov/banks/financials?filters=REPDTE:{d}&fields={fields}&limit=10000&offset={off}")
        rows += [r["data"] for r in js["data"]]; off += 10000
        if off >= js["meta"]["total"]: break
    print(d, len(rows), flush=True); return rows
def pull(years, fields):
    ds = [f"{y}{md}" for y in years for md in ("0331", "0630", "0930", "1231")]
    with ThreadPoolExecutor(8) as ex: parts = list(ex.map(lambda d: one(d, fields), ds))
    return pd.DataFrame([r for p in parts for r in p])
if __name__ == "__main__":
    pull(list(range(1984, 1996)) + list(range(2005, 2015)), "CERT,REPDTE,BKCLASS").to_parquet(OUT + "class.parquet")
    pull(range(2019, 2025), FULL).to_parquet(OUT + "fin_2019_2024.parquet")
    print("done")
