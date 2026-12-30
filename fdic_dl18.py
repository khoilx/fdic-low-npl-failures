"""v18: download full call-report items for 2015-2018 and 2025-2026 (out-of-period holdout), and refresh the failure list."""
import pandas as pd, json
from fdic_dl_class import FULL, pull, get   # noqa
X = pull(list(range(2015, 2019)) + [2025, 2026], FULL)
X = X[X.ASSET.notna()]; X.to_parquet("data/fin_2015_2018_2025.parquet")
js = get("https://api.fdic.gov/banks/failures?fields=CERT,NAME,FAILDATE,QBFASSET,RESTYPE,RESTYPE1&limit=10000")
pd.DataFrame([r["data"] for r in js["data"]]).to_parquet("data/failures18.parquet"); print("done", len(X))
