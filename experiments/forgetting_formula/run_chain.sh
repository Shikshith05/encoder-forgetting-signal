#!/usr/bin/env bash
# Runs every step in order (resumable: each step skips finished work). Usage: bash run_chain.sh [first_step]
cd "$(dirname "$0")" || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
PY=/d/CAPSTONE/grid12/venv/Scripts/python
STEPS="s1_data s2_pairs s3_features s4_params s5_analysis"
start=${1:-s1_data}; go=0
for s in $STEPS; do
  [ "$s" = "$start" ] && go=1
  [ $go = 1 ] || continue
  echo "=== $s start $(date '+%F %T')" >> chain.log
  if ! "$PY" -u "$s.py" >> chain.log 2>&1; then
    echo "=== FAILED $s $(date '+%F %T')" >> chain.log; exit 1
  fi
  echo "=== $s done $(date '+%F %T')" >> chain.log
done
echo "=== CHAIN_DONE $(date '+%F %T')" >> chain.log
