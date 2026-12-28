@echo off
REM ============================================================
REM  Reproduce all results (FDIC, two failure waves)
REM  Usage:
REM    run_all.bat            download FDIC data if missing, run all models, compare with results_published\
REM    run_all.bat download   force a fresh download first
REM  Full run takes about 1-2 hours (bootstrap 2,000 replications).
REM ============================================================
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PY=python -W ignore
if not exist output mkdir output
set LOG=output\run_log.txt
echo Run started %date% %time% > %LOG%

set DL=0
if /i "%1"=="download" set DL=1
if not exist data\fin_2005_2014.parquet set DL=1
if not exist data\fin_1984_1995.parquet set DL=1
if "%DL%"=="1" (
  call :STEP fdic_dl.py   "Download call reports 2005-2014 and failure list" || goto END
  call :STEP fdic_dl90.py "Download call reports 1984-1995" || goto END
)
if not exist data\fin_2005_2014.parquet ( echo Missing data\fin_2005_2014.parquet - run: run_all.bat download & goto END )
if not exist data\fin_1984_1995.parquet ( echo Missing data\fin_1984_1995.parquet - run: run_all.bat download & goto END )

call :STEP fdic_an.py      "2007-13 wave: ratios, scores, Isolation Forest, logit  -> data\G.parquet, res.json" || goto END
call :STEP fdic_rob.py     "2007-13 symmetric checks (normal ROA / equity)         -> data\rob.json" || goto END
call :STEP "fdic_v3.py 2000" "2007-13 main analysis, 2,000 bootstrap reps          -> data\v5_w2.json" || goto END
call :STEP fdic_v4add.py   "2007-13 tie-break and placebo DiD                     -> data\v5_w2add.json" || goto END
call :STEP fdic_90.py      "1986-92 confirmation (planned)                        -> data\G90.parquet, res90.json" || goto END
call :STEP fdic_90_t1na.py "1986-92 sensitivity, zero Tier 1 as missing           -> data\res90_t1na.json" || goto END
call :STEP fdic_cross.py   "Cross-wave models and override screens                -> data\cross.json" || goto END
call :STEP fdic_v6.py      "CAMELS benchmark, Tier 1 excluded, per-origin spread  -> data\v6.json" || goto END

echo [verify] Comparing data\*.json with results_published\
%PY% verify.py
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
