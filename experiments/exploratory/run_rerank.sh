#!/bin/bash
# Reranking hypothesis (inference-free, 200k subset), not evaluated: SEISMIC top-100 -> cross-encoder.
# Parts 1-2 (candidates without timing, cross-encoder scores on GPU) start immediately alongside other jobs;
# part 3 (latency) waits for run_full.sh and run_full_if.sh.
# Usage (from the repository root):  GPU=1 nohup bash experiments/exploratory/run_rerank.sh > rerank.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
X=experiments/exploratory
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-1}
ENC=$DATA/msmarco_200000_if
SUB=$DATA/msmarco_200000
OUT=$DATA/rerank_if
export HF_HOME=$DATA/hf OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
COMMON="--docs $ENC/docs.npz --queries $ENC/queries.npz --sub $SUB --zip $DATA/msmarco.zip --out-dir $OUT --k 100"

echo "######## 1. top-100 candidates (no timing) ########"
[ -f "$OUT/cand.npz" ] || $DATA/env311/bin/python $X/rerank_eval.py --stage cand $COMMON > rerank_cand.log 2>&1 \
  || { echo "candidates failed, see rerank_cand.log"; exit 1; }
echo "######## 2. cross-encoder (GPU) ########"
[ -f "$OUT/ce.npz" ] || CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU $DATA/env/bin/python $X/rerank_eval.py \
  --stage rerank $COMMON > rerank_ce.log 2>&1 || { echo "cross-encoder failed, see rerank_ce.log"; exit 1; }
tail -n 1 rerank_ce.log

while pgrep -f "bash (.*/)?run_full(_if)?\.sh" > /dev/null; do echo "waiting for full-corpus measurements..."; sleep 300; done
echo "######## 3. latency at k=100 (block interleaving) ########"
[ -f "$OUT/time.npz" ] || OMP_NUM_THREADS=1 $DATA/env311/bin/python $X/rerank_eval.py --stage time $COMMON > rerank_time.log 2>&1 \
  || { echo "timing failed, see rerank_time.log"; exit 1; }
grep -E "дрейф|drift" rerank_time.log
echo "######## 4. analysis ########"
$DATA/env/bin/python $X/rerank_eval.py --stage analyze $COMMON --name "inference-free, 200k" --report rerank_if.txt
echo "done: rerank_if.txt"
