#!/bin/bash
# After run_full.sh (SPLADE): inference-free on full MS MARCO, then a repeated SPLADE measurement on an idle server
# (the first SPLADE measurement overlapped with inference-free encoding: 117% load drift).
# Usage:  nohup bash scripts/run_full_if.sh > full_if.log 2>&1 &
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
while pgrep -f "bash (.*/)?run_full\.sh" > /dev/null || pgrep -f "encode_large.py --kind if" > /dev/null; do
  echo "waiting for run_full.sh / inference-free encoding..."; sleep 300; done
SPLADE=0 bash scripts/run_full.sh
echo "######## SPLADE: repeated adaptive SEISMIC measurement ########"
$DATA/env311/bin/python experiments/negative/adaptive_seismic/seismic_adaptive_eval.py --docs "$DATA/msmarco_full_splade/docs.npz" \
  --queries "$DATA/msmarco_full_splade/queries.npz" --n-postings 4000 --block 50 \
  --out "$DATA/adapt_full_splade_r2.npz" > adaptive_full_splade_r2.txt 2>&1
grep -E "дрейф|drift|^ +0\.9" adaptive_full_splade_r2.txt
echo "done: adaptive_full_if.txt pareto_full_if.txt adaptive_full_splade_r2.txt"
