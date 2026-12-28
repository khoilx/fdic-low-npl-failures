# Averaging hides failing banks that look normal on loan quality: FDIC evidence from two failure waves

Code, data snapshot and results for the manuscript of the same topic (Bui & Luu, under review).
The study asks whether compensatory (averaging) early-warning scores under-rank failing US banks
whose non-performing loan ratio looks normal, and whether worst-ratio screens rank them higher.

- Discovery wave: 2007–2013 failures (call reports 2005–2014).
- Confirmation wave: 1986–1992 failures (call reports 1984–1995), analysed under the plan in
  `prereg_v5_1986_1992.md`, SHA-256 `370ccd905403eb023bf95b0d39df87f9c68ed84044948876d19007af287c704d`.

## Reproduce (Windows)

```
pip install -r requirements.txt     (Python 3.12)
run_all.bat                         all models, then compare with results_published\  (about 1.5–2 hours)
run_all.bat download                re-download the FDIC data first
```

On other systems run the scripts in the order below from the repository root, then `python verify.py`.
The log is written to `output\run_log.txt`.

## Data

Source: FDIC BankFind Suite API (https://api.fdic.gov/banks), public data.
`data/` holds the snapshot used in the manuscript (downloaded December 2026):

| File | Content | SHA-256 |
|---|---|---|
| `fin_2005_2014.parquet` | quarterly call-report items, 2005–2014 | `1f647be1b9cb0281b21cbaec6f68658a84430cda29604bc9fefab3ff3798ef9f` |
| `fin_1984_1995.parquet` | quarterly call-report items, 1984–1995 | `d071cb0b42251192b87274f4c24eeea6dcb40a3ee2767a0f6ae097a92c7b346c` |
| `failures.parquet` | FDIC failure list | `39068dd9e4cba054208b151dc9dae1e650fe3b41f961273ae9ade6d5774951d5` |

A fresh download (`run_all.bat download`) may differ slightly if the FDIC revises historical records;
with the snapshot, every result in `results_published/` is reproduced exactly.

## Pipeline

| Step | Script | Output (in `data/`) |
|---|---|---|
| 0 | `fdic_dl.py`, `fdic_dl90.py` (download only) | `fin_*.parquet`, `failures.parquet` |
| 1 | `fdic_an.py` – 2007–13 wave: 14 ratios, within-quarter percentiles, scores, Isolation Forest, expanding logit | `G.parquet`, `T.parquet`, `res.json` |
| 2 | `fdic_rob.py` – symmetric checks (normal ROA / equity), cost table | `rob.json` |
| 3 | `fdic_v3.py 2000` – main analysis, tail benchmarks, supervised models, back-cast, leave-one-year-out, placebo, top 5% | `v5_w2.json` |
| 4 | `fdic_v4add.py` – tie-break versions, placebo difference-in-differences | `v5_w2add.json` |
| 5 | `fdic_90.py` – 1986–92 confirmation | `G90.parquet`, `res90.json` |
| 6 | `fdic_90_t1na.py` – zero Tier 1 treated as missing | `G90_t1na.parquet`, `res90_t1na.json` |
| 7 | `fdic_cross.py` – models trained on one wave and scored on the other; override screens | `cross.json` |
| 8 | `fdic_v6.py` – CAMELS benchmark, Tier 1 excluded, per-origin spread | `v6.json` |
| 9 | `verify.py` – compares `data/*.json` with `results_published/` | |

`results_published/` also contains `res.json`, `v3.json`, `v4add.json` and `desc.json` from intermediate runs.

## Notes

- Random seeds are fixed in every script (bootstrap, Isolation Forest, boosting).
- The bootstrap resamples failing and surviving banks separately with 2,000 replications and no cap on survivors.
- Past-due loans (P3LNLS) are unavailable before 1991 and are dropped in the 1986–92 wave.
- Tier 1 leverage (RBC1AAJ) is reported as zero for about 18% of institutions before 1990; see steps 6 and 8.

## License

Code: MIT (see `LICENSE`). FDIC data are public.
