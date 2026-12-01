#!/bin/bash
# Fast Lion-SP-1B query encoders for the fixed 200k index: waits for run_lion.sh to encode the corpus, then
# distillation data, per-token weight table, truncated students L4/L2/L8, evaluation.
# Before running, in the same shell:  export HF_TOKEN=<token>
# Usage:  GPU=1 nohup bash scripts/run_lion_night.sh > lion_night.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-1}
PY=$DATA/env_lion/bin/python
ENC=$DATA/msmarco_200000_lion
OUT=$DATA/lion_distill
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
C="--enc $ENC --sub $DATA/msmarco_200000 --zip $DATA/msmarco.zip --out $OUT --repo scaling-retriever"

while [ ! -f "$ENC/queries.npz" ] || pgrep -f "lion_check.py --stage encode" > /dev/null; do
  pgrep -f "bash (.*/)?run_lion\.sh" > /dev/null || [ -f "$ENC/queries.npz" ] || { echo "run_lion.sh is not running and the corpus is not encoded"; exit 1; }
  echo "waiting for Lion-SP corpus encoding..."; sleep 300; done

echo "######## 1. data: 100k train queries, teacher vectors, candidates ########"
[ -f "$OUT/cand.npy" ] || $PY src/distill/lion_distill.py --stage prep $C > lion_prep.log 2>&1 || { echo "prep failed, see lion_prep.log"; exit 1; }
tail -n 2 lion_prep.log
echo "######## 2. query weight table ########"
[ -f "$OUT/table_trained.npy" ] || $PY src/distill/lion_distill.py --stage table $C > lion_table.log 2>&1 || echo "table failed, see lion_table.log"
tail -n 2 lion_table.log
for K in 4 2 8; do
  echo "######## 3. student: first $K layers ########"
  [ -f "$OUT/student_L$K.pt" ] || $PY src/distill/lion_distill.py --stage student --layers $K $C > lion_student_L$K.log 2>&1 \
    || echo "student L$K failed, see lion_student_L$K.log"
  tail -n 1 lion_student_L$K.log
done
echo "######## 4. evaluation ########"
$PY src/distill/lion_distill.py --stage eval $C --eval-layers 2 4 8 --timing 2>&1 | tee lion_eval.log | tail -n 8
echo "done: lion_eval.log"
