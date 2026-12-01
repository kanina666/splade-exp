#!/bin/bash
# SEISMIC search on full MS MARCO (8.8M) over Lion-SP documents pruned to 512 terms, with teacher (Lion-SP-1B) and
# compressed student (2 layers + rank-256 head) queries. CPU only, ~200 GB RAM.
# Usage:  nohup bash scripts/run_lion_full_search.sh > lion_full_search.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
FULL=$DATA/lion_full; SUB=$DATA/msmarco_full
PY=$DATA/env311/bin/python
[ -f "$FULL/docs_top512.npz" ] || $PY src/data/merge_shards.py "$FULL/docs_top512" "$FULL/docs_top512.npz" || exit 1
for V in L2_r256 teacher; do
  D=$DATA/lion_full_search/$V; mkdir -p "$D"
  ln -sf "$FULL/docs_top512.npz" "$D/docs.npz"; ln -sf "$FULL/queries_$V.npz" "$D/queries.npz"
  echo "######## $V queries, top-512 documents ########"
  $PY src/search/e2e_search.py --enc "$D" --sub "$SUB" --zip "$DATA/msmarco.zip" --n-postings 4000 --n-time 500 \
    --build-threads 16 --out lion_full_search_$V.json > lion_full_search_$V.log 2>&1 || { echo "failed, see lion_full_search_$V.log"; continue; }
  grep -E '"exact"|cut=3,|cut=5,|cut=10,|cut=20,' lion_full_search_$V.log
done
echo "done"
