#!/bin/sh
# Reproduce all results of the current manuscript from the data snapshot (Linux/macOS/Git Bash).
# Bootstrap parts run on P cores (default 3; needs about 8 GB RAM). Then compares data/*.json with results_published/.
set -e
P=${P:-3}
PY="python -W ignore"
mkdir -p output
step() { echo "[$(date +%H:%M:%S)] $*"; $PY "$@" > /dev/null; }
step fdic_panel.py
step fdic_main.py 2000
step fdic_describe.py
step fdic_describe15.py
step fdic_assist.py
step fdic_extra11.py
step fdic_sim.py
step fdic_sim2.py
step fdic_sim16.py
step fdic_sens13.py
step fdic_pool13.py
step fdic_tail15.py
step fdic_tail16.py
step fdic_v18.py 2000 prep
printf '%s\n' 86:main 07:main 86:cap_ge3 86:callrep 07:cap_ge3 07:callrep 86:callrep_cap_ge3 07:callrep_cap_ge3 86:extra 07:extra 86:cap_lt3 07:cap_lt3 86:all_fail 07:all_fail \
  | xargs -P "$P" -I{} $PY fdic_v18.py 2000 {}
step fdic_v18.py 2000 merge
printf '%s\n' 86:main 07:main 86:cap_ge3 07:cap_ge3 86:median_npl 07:median_npl 86:exit_low 07:exit_low 86:exit_low_cap 07:exit_low_cap 86:eq_nonneg 07:eq_nonneg \
  | xargs -P "$P" -I{} $PY fdic_v23.py 1000 {}
step fdic_v23.py 1000 merge
step fdic_hold18.py 2000
step fdic_2023.py
step fdic_figs.py
step fdic_fig1d.py
step fdic_fig5.py
$PY verify.py results_published
$PY make_tables.py --data
