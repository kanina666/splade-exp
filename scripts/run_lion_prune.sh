#!/bin/bash
# Lion-SP: prune document vectors to top-N terms and run SEISMIC search (CPU only, can run alongside GPU jobs).
# Usage:  nohup bash scripts/run_lion_prune.sh > lion_prune.log 2>&1 &
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
SUB=$DATA/msmarco_200000
DOCS=$DATA/msmarco_200000_lion/docs.npz
PY=$DATA/env311/bin/python
for V in L2 teacher; do
  Q=$DATA/lion_distill/enc/L2/queries.npz
  [ $V = teacher ] && Q=$DATA/msmarco_200000_lion/queries.npz
  for N in 64 128 256 512; do
    OUT=$DATA/lion_prune/${V}_d$N
    echo "######## documents top-$N, $V queries ########"
    $PY src/data/prune_docs.py --docs "$DOCS" --queries "$Q" --top $N --out "$OUT" || { echo "pruning failed"; continue; }
    $PY src/search/e2e_search.py --enc "$OUT" --sub "$SUB" --zip "$DATA/msmarco.zip" --n-postings 2000 \
      --n-time 500 --out lion_prune_${V}_d$N.json > lion_prune_${V}_d$N.log 2>&1 \
      || { echo "search failed, see lion_prune_${V}_d$N.log"; continue; }
    grep -E '"exact"|cut=3,|cut=10,|cut=20,' lion_prune_${V}_d$N.log
  done
done
echo "done"
