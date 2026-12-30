@echo off
REM ============================================================
REM  Reproduce all results of the current manuscript (v25)
REM  Usage:
REM    run_all.bat            run all models with the data snapshot, compare with results_published\
REM    run_all.bat download   re-download the FDIC data first
REM  Sequential run takes many hours (several 2,000-replication bootstraps);
REM  on Linux/macOS, run_v18.sh runs the unified v18 step on 4 cores.
REM  The earlier pipeline (manuscript v8) is run_all_v8.bat.
REM ============================================================
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PY=python -W ignore
if not exist output mkdir output
set LOG=output\run_log.txt
echo Run started %date% %time% > %LOG%

if /i "%1"=="download" (
  call :STEP fdic_dl.py        "Download call reports 2005-2014 and failure list" || goto END
  call :STEP fdic_dl90.py      "Download call reports 1984-1995" || goto END
  call :STEP fdic_dl_class.py  "Download charter class and call reports 2019-2024" || goto END
  call :STEP fdic_dl18.py      "Download call reports 2015-2018 and 2025-2026" || goto END
)
call :STEP fdic_panel.py        "Panels for both waves, real-time learners       -> data\P07.parquet, P86.parquet" || goto END
call :STEP "fdic_main.py 2000"  "Main evaluation, 2,000 replications             -> data\v10.json" || goto END
call :STEP fdic_describe.py     "Descriptive statistics                          -> data\desc10.json" || goto END
call :STEP fdic_describe15.py   "Descriptives, common sample                     -> data\desc15.json" || goto END
call :STEP fdic_assist.py       "Assistance transactions                         -> data\assist.json" || goto END
call :STEP fdic_extra11.py      "Charter strata                                  -> data\v11_charter.json" || goto END
call :STEP fdic_sim.py          "Mechanism simulation                            -> data\sim.json" || goto END
call :STEP fdic_sim2.py         "Learner simulation                              -> data\sim2.json" || goto END
call :STEP fdic_sim16.py        "Mixed-channel simulation                        -> data\sim16.json" || goto END
call :STEP fdic_sens13.py       "Sensitivity checks                              -> data\v13_sens.json" || goto END
call :STEP fdic_pool13.py       "Pooled-waves learner                            -> data\v13_pool.json" || goto END
call :STEP fdic_tail15.py       "Tail-weighted scores (figure)                   -> data\v15_tail.json" || goto END
call :STEP fdic_tail16.py       "Hybrid robustness, 1,000 replications           -> data\v16_hyb.json" || goto END
call :STEP "fdic_v18.py 2000 prep" "Unified run: scores" || goto END
for %%P in (07:main 07:cap_ge3 07:callrep 07:callrep_cap_ge3 07:cap_lt3 07:all_fail 07:extra 86:main 86:cap_ge3 86:callrep 86:callrep_cap_ge3 86:cap_lt3 86:all_fail 86:extra) do (
  call :STEP "fdic_v18.py 2000 %%P" "Unified run, part %%P" || goto END
)
call :STEP "fdic_v18.py 2000 merge" "Unified run: merge and Holm        -> data\v18.json" || goto END
for %%P in (07:main 07:cap_ge3 07:median_npl 07:exit_low 07:exit_low_cap 07:eq_nonneg 86:main 86:cap_ge3 86:median_npl 86:exit_low 86:exit_low_cap 86:eq_nonneg) do (
  call :STEP "fdic_v23.py 1000 %%P" "Controls and plan analyses, part %%P" || goto END
)
call :STEP "fdic_v23.py 1000 merge" "Controls and plan analyses: merge   -> data\v23.json" || goto END
call :STEP "fdic_hold18.py 2000"    "Out-of-period check 2015-2026      -> data\v18_hold.json" || goto END
call :STEP fdic_2023.py         "2023-2025 failures                              -> data\c2023.json" || goto END
call :STEP fdic_figs.py         "Figures 2, B1, B2                               -> output\" || goto END
call :STEP fdic_fig1d.py        "Figure 1 (differences from the composite)       -> output\" || goto END
call :STEP fdic_fig5.py         "Figure 3                                        -> output\" || goto END

echo [verify] Comparing data\*.json with results_published\
%PY% verify.py results_published
if errorlevel 1 ( echo Some results differ from the published ones - see above & goto END )
echo Done. All results match results_published\.   Log: %LOG%
goto END

:STEP
echo [%time%] %~2
echo ==== %~1 ==== >> %LOG%
%PY% %~1 >> %LOG% 2>&1
if errorlevel 1 ( echo FAILED: %~1 - see %LOG% & exit /b 1 )
exit /b 0

:END
endlocal
