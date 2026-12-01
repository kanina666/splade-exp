#!/bin/bash
# Lion-SP: teacher query encoding latency and SEISMIC search with teacher / L2 / L4 queries; finally the L8 student
# is retrained with a smaller learning rate (the previous run diverged).
# Before running, in the same shell:  export HF_TOKEN=<token>
# Usage:  GPU=1 nohup bash scripts/run_lion_time.sh > lion_time.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-1}
SUB=$DATA/msmarco_200000
ENC=$DATA/msmarco_200000_lion
OUT=$DATA/lion_distill
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
while pgrep -f "bash (.*/)?run_(full|full_if|rerank|shape|if3|lion|lion_night)\.sh" > /dev/null; do echo "waiting for other runs..."; sleep 300; done
nvidia-smi --query-gpu=index,memory.used --format=csv

echo "######## 1. teacher query encoding latency (GPU bf16, CPU fp32 1/4 threads) ########"
$DATA/env_lion/bin/python src/evaluation/lion_check.py --stage time --repo scaling-retriever --sub "$SUB" --zip "$DATA/msmarco.zip" \
  --out-dir "$ENC" 2>&1 | grep -E "GPU|CPU|Error"
for V in teacher L2 L4; do
  D=$OUT/enc/$V
  [ $V = teacher ] && D=$ENC
  echo "######## 2. SEISMIC search: $V queries ########"
  $DATA/env311/bin/python src/search/e2e_search.py --enc "$D" --sub "$SUB" --zip "$DATA/msmarco.zip" --n-postings 2000 \
    --n-time 500 --out lion_search_$V.json > lion_search_$V.log 2>&1 || { echo "search $V failed, see lion_search_$V.log"; continue; }
  grep -E '"exact"|cut=3,|cut=10,|cut=20,|cut=50,|cut=80,' lion_search_$V.log
done
echo "######## 3. student L8 retrained (lr 5e-6) ########"
rm -f "$OUT/student_L8.pt"
$DATA/env_lion/bin/python src/distill/lion_distill.py --stage student --layers 8 --lr 5e-6 --enc "$ENC" --sub "$SUB" \
  --zip "$DATA/msmarco.zip" --out "$OUT" --repo scaling-retriever > lion_student_L8.log 2>&1
tail -n 2 lion_student_L8.log
$DATA/env_lion/bin/python src/distill/lion_distill.py --stage eval --eval-layers 2 4 8 --timing --enc "$ENC" --sub "$SUB" \
  --zip "$DATA/msmarco.zip" --out "$OUT" --repo scaling-retriever 2>&1 | tail -n 8
echo "done"
