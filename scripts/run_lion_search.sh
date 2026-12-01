#!/bin/bash
# Lion-SP: SEISMIC search with teacher and L2/L4 student queries (CPU only, can run while GPUs are busy).
# Usage:  nohup bash scripts/run_lion_search.sh > lion_search.log 2>&1 &
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
SUB=$DATA/msmarco_200000
for V in teacher L2 L4; do
  D=$DATA/lion_distill/enc/$V
  [ $V = teacher ] && D=$DATA/msmarco_200000_lion
  echo "######## SEISMIC search: $V queries ########"
  $DATA/env311/bin/python src/search/e2e_search.py --enc "$D" --sub "$SUB" --zip "$DATA/msmarco.zip" --n-postings 2000 \
    --n-time 500 --out lion_search_$V.json > lion_search_$V.log 2>&1 || { echo "search $V failed, see lion_search_$V.log"; continue; }
  grep -E '"exact"|cut=3,|cut=10,|cut=20,|cut=50,|cut=80,' lion_search_$V.log
done
echo "done"
