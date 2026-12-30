#!/bin/sh
# v18 unified run: prepare scores once, then 14 bootstrap parts on 4 cores, then merge
set -e
python -W ignore fdic_v18.py 2000 prep
printf '%s\n' 86:main 07:main 86:cap_ge3 86:callrep 07:cap_ge3 07:callrep 86:callrep_cap_ge3 07:callrep_cap_ge3 86:extra 07:extra 86:cap_lt3 07:cap_lt3 86:all_fail 07:all_fail \
  | xargs -P 4 -I{} python fdic_v18.py 2000 {}
python -W ignore fdic_v18.py 2000 merge
