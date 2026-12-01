#!/bin/bash
# Stage 0, not evaluated: query weight shape as a speed knob (inference-free, 200k subset).
# Part 1 (results without timing) starts immediately alongside other jobs (1 thread, ~15-30 min);
# part 2 (latency) waits for run_full.sh, run_full_if.sh and run_rerank.sh; then the analysis.
# Usage (from the repository root):  nohup bash experiments/exploratory/run_shape.sh > shape.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
X=experiments/exploratory
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
ENC=$DATA/msmarco_200000_if
OUT=$DATA/shape_if
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COMMON="--docs $ENC/docs.npz --queries $ENC/queries.npz --sub $DATA/msmarco_200000 --zip $DATA/msmarco.zip --out-dir $OUT"

echo "######## 1. results of all variants (no timing) ########"
[ -f "$OUT/cand.npz" ] || $DATA/env311/bin/python $X/shape_eval.py --stage cand $COMMON > shape_cand.log 2>&1 \
  || { echo "results failed, see shape_cand.log"; exit 1; }
while pgrep -f "bash (.*/)?run_(full|full_if|rerank)\.sh" > /dev/null; do echo "waiting for other measurements..."; sleep 300; done
echo "######## 2. latency (block interleaving) ########"
[ -f "$OUT/time.npz" ] || $DATA/env311/bin/python $X/shape_eval.py --stage time $COMMON > shape_time.log 2>&1 \
  || { echo "timing failed, see shape_time.log"; exit 1; }
grep -E "дрейф|пересчёта|drift|rescoring" shape_time.log
echo "######## 3. analysis ########"
$DATA/env/bin/python $X/shape_eval.py --stage analyze $COMMON --name "inference-free, 200k" --report shape_if.txt
echo "done: shape_if.txt"
