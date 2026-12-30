# When does averaging hide failing banks? Capital anchors and tail-weighted ratio scores: FDIC evidence from two failure waves

Code, data snapshot and results for the manuscript of the same topic (Bui & Luu, under review).
The study asks whether compensatory (averaging) early-warning scores under-rank failing US banks
whose non-performing loan ratio looks normal, and whether worst-ratio screens rank them higher.

- Discovery wave: 2007–2013 failures (call reports 2005–2014).
- Confirmation wave: 1986–1992 failures (call reports 1984–1995), analysed under the plan in
  `prereg_v5_1986_1992.md`, SHA-256 `370ccd905403eb023bf95b0d39df87f9c68ed84044948876d19007af287c704d`.

## Current manuscript (v25)

The current manuscript, "When Does Averaging Hide Failing Banks? Capital Anchors and Tail-Weighted Ratio Scores in
Two US Failure Waves", is produced by the pipeline in `run_all.bat`. The pipeline of the earlier manuscript version
(v8) is kept in `run_all_v8.bat` with its results in `results_published_v8/`.

```
pip install -r requirements.txt     (Python 3.12)
run_all.bat                         all models with the data snapshot, then compare with results_published\
run_all.bat download                re-download the FDIC data first
sh run_v18.sh                       unified 2,000-replication step on 4 cores (Linux/macOS; needs about 8 GB RAM)
```

`results_published/` holds the result files from which every number, table and figure of the v25 manuscript was
generated. They were produced by the scripts below with fixed seeds; an end-to-end rerun of the whole v25 pipeline
from a clean checkout has not yet been carried out, so `verify.py` is the check to run after reproducing.

## Data

Source: FDIC BankFind Suite API (https://api.fdic.gov/banks), public data, downloaded December 2026.

| File | Content | SHA-256 |
|---|---|---|
| `fin_2005_2014.parquet` | quarterly call-report items, 2005–2014 | `1f647be1b9cb0281b21cbaec6f68658a84430cda29604bc9fefab3ff3798ef9f` |
| `fin_1984_1995.parquet` | quarterly call-report items, 1984–1995 | `d071cb0b42251192b87274f4c24eeea6dcb40a3ee2767a0f6ae097a92c7b346c` |
| `fin_2015_2018_2025.parquet` | quarterly call-report items, 2015–2018 and 2025–2026 | `0d915c7b0a448a8b0d355c50d3882462eef11bb7567fa4425432c40fb03461ba` |
| `fin_2019_2024.parquet` | quarterly call-report items, 2019–2024 | `82d97d2b57fbfc5fc887c5d0a84d0495b98110cb03ada43ad654136be06f4f92` |
| `class.parquet` | quarterly FDIC charter class, 1984–1995 and 2005–2014 | `b35a8bab545ea777cf7ec4d753d47d1caeb38a010cbeb1ed16811d80a457e021` |
| `failures.parquet` | FDIC failure and assistance list | `39068dd9e4cba054208b151dc9dae1e650fe3b41f961273ae9ade6d5774951d5` |

A fresh download may differ slightly if the FDIC revises historical records.

## Pipeline (v25)

| Script | Content | Output (in `data/`) |
|---|---|---|
| `fdic_dl.py`, `fdic_dl90.py`, `fdic_dl_class.py`, `fdic_dl18.py` | downloads (only with `download`) | `fin_*.parquet`, `class.parquet`, `failures.parquet` |
| `fdic_panel.py` | panels for both waves: 14 ratios, percentiles, scores, real-time learners, assistance removed | `P07.parquet`, `P86.parquet`, `panel_meta.json` |
| `fdic_main.py 2000` | common-sample evaluation, bank-clustered bootstrap, strata, top-k capture | `v10.json` |
| `fdic_describe.py`, `fdic_describe15.py`, `fdic_assist.py`, `fdic_extra11.py` | descriptives, assistance counts, charter strata | `desc10.json`, `desc15.json`, `assist.json`, `v11_charter.json` |
| `fdic_sim.py`, `fdic_sim2.py`, `fdic_sim16.py` | mechanism, learner and mixed-channel simulations | `sim.json`, `sim2.json`, `sim16.json` |
| `fdic_sens13.py`, `fdic_pool13.py` | quarterly Z-score, missing ratios, Tier 1; pooled-waves learner | `v13_sens.json`, `v13_pool.json` |
| `fdic_tail15.py`, `fdic_tail16.py` | power means / OWA (figure); hybrid weights, year-drop, quarterly Z-score (1,000 replications) | `v15_tail.json`, `v16_hyb.json` |
| `fdic_v18.py` (`prep`, 14 parts, `merge`) | unified run: all tail-weighted and hybrid scores, 2,000 replications, Holm over 120 comparisons, origin-block bootstrap, bank-count intervals | `v18.json` |
| `fdic_v23.py 1000` (12 parts, `merge`; uses `data/v18_G*.parquet` from the v18 `prep` step) | Z-score + composite and + CAMELS controls, Z-score + equity + two-worst, negative-capital Z-score check, median-NPL failures, non-failure exit placebo | `v23.json` |
| `fdic_hold18.py 2000` | out-of-period check, failures 2015–2026 | `v18_hold.json` |
| `fdic_2023.py` | 2023–2025 failures at their last report | `c2023.json` |
| `fdic_figs.py`, `fdic_fig1d.py`, `fdic_fig5.py` | figures (Figure 1 as differences from the composite) | `output/*.png` |
| `verify.py [dir]` | compares `data/*.json` with `results_published/` (or the given folder) | |

## Notes

- Random seeds are fixed in every script (bootstrap, Isolation Forest, boosting).
- The bootstrap resamples failing and surviving banks separately; the origin-block bootstrap resamples whole quarters.
- Holm p-values in `v18.json` (`holm_vs_z_norm`) use a normal approximation to the bootstrap distribution.
- Past-due loans (P3LNLS) are unavailable before 1991 and are dropped in the 1986–92 wave.
- Tier 1 leverage (RBC1AAJ) is reported as zero for about 18% of institutions before 1990.

## Earlier pipeline (v8)

See `run_all_v8.bat`; scripts `fdic_an.py`, `fdic_rob.py`, `fdic_v3.py`, `fdic_v4add.py`, `fdic_90.py`,
`fdic_90_t1na.py`, `fdic_cross.py`, `fdic_v6.py`; results in `results_published_v8/`.

## License

Code: MIT (see `LICENSE`). FDIC data are public.
