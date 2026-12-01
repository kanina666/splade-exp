#!/bin/bash
# Lion-SP runs on A4000: teacher latency, L8 retraining, and compact student evaluation.
# Waits until one of the A4000 cards (1 or 2 in nvidia-smi) has less than 2 GB in use.
# Before running:  export HF_TOKEN=<token>
# Usage:  nohup bash scripts/run_lion_gpu.sh > lion_gpu.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
free_a4000() {
  nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader,nounits |
    awk -F', ' '$2 ~ /A4000/ && $3 < 2000 {print $1; exit}'
}
GPU=""
while [ -z "$GPU" ]; do GPU=$(free_a4000); [ -z "$GPU" ] && { echo "$(date +%H:%M) both A4000 busy, waiting..."; sleep 600; }; done
echo "$(date +%H:%M) A4000 number $GPU is free"
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$DATA/env_lion/bin/python
SUB=$DATA/msmarco_200000
ENC=$DATA/msmarco_200000_lion
C="--enc $ENC --sub $SUB --zip $DATA/msmarco.zip --out $DATA/lion_distill --repo scaling-retriever"

echo "######## 1. teacher query encoding latency ########"
$PY src/evaluation/lion_check.py --stage time --repo scaling-retriever --sub "$SUB" --zip "$DATA/msmarco.zip" --out-dir "$ENC" 2>&1 | grep -E "GPU|CPU|Error"
echo "######## 2. student L8 retrained (lr 5e-6) ########"
rm -f "$DATA/lion_distill/student_L8.pt"
$PY src/distill/lion_distill.py --stage student --layers 8 --lr 5e-6 $C > lion_student_L8.log 2>&1; tail -n 1 lion_student_L8.log
for V in "2 256 0" "2 0 32" "2 256 32" "4 256 32"; do
  set -- $V
  TAG="L$1"; [ "$2" != 0 ] && TAG="${TAG}_r$2"; [ "$3" != 0 ] && TAG="${TAG}_k$3"
  echo "######## 3. compact student $TAG ########"
  [ -f "$DATA/lion_distill/compact_$TAG.pt" ] || $PY src/distill/lion_compact.py --stage train --layers $1 --head-rank $2 --qtopk $3 \
    --tag $TAG $C > lion_compact_$TAG.log 2>&1 || echo "$TAG failed, see lion_compact_$TAG.log"
  tail -n 1 lion_compact_$TAG.log
done
echo "######## 4. evaluation of all query encoders ########"
$PY src/distill/lion_compact.py --stage eval $C 2>&1 | tee lion_compact_eval.log | tail -n 14
echo "done"
