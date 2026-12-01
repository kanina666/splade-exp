#!/bin/bash
# Causal check "the headroom for adaptive search depends on how peaked query weights are" (about 1.5-2 hours).
# Waits for run_if.sh / run_speed.sh: timing measurements must not overlap.
# Usage (from the repository root):  nohup bash experiments/negative/adaptive_seismic/run_sharpen.sh > sharpen.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
X=experiments/negative/adaptive_seismic
# sharpen_eval.py imports seismic_adaptive_eval from its own directory
export PYTHONPATH="$PWD/src:$PWD/$X${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
SUB=$DATA/msmarco_200000
PY311=$DATA/env311/bin/python

while pgrep -f "bash (.*/)?run_(if|speed).sh" > /dev/null; do echo "waiting for run_if.sh / run_speed.sh..."; sleep 300; done
$PY311 -c "import seismic; assert hasattr(seismic.SeismicIndex, 'search_adaptive')" || {
  echo "the patched SEISMIC build (search_adaptive) is required"; exit 1; }

echo "######## inference-free: sharper (p > 1) and flatter (p < 1) weights ########"
$PY311 $X/sharpen_eval.py --enc "$DATA/msmarco_200000_if" --sub "$SUB" --zip "$DATA/msmarco.zip" --name if \
  --p 1 2 3 0.5 --out-root "$DATA/sharpen" > sharpen_if.log 2>&1
tail -12 sharpen_if.log | tee sharpen_if.txt

echo "######## SPLADE: flatter weights (p < 1) ########"
$PY311 $X/sharpen_eval.py --enc "$DATA/msmarco_200000_enc" --sub "$SUB" --zip "$DATA/msmarco.zip" --name splade \
  --p 1 0.5 0.3 --out-root "$DATA/sharpen" > sharpen_splade.log 2>&1
tail -11 sharpen_splade.log | tee sharpen_splade.txt
echo "done: sharpen_if.txt sharpen_splade.txt"
