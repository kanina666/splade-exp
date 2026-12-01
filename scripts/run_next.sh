#!/bin/bash
# A. Adaptive depth (negative result): L0/L1/L2 oracle and L1-to-L2 gate.
# B. Fine-tune L2_r256 for 2,000 steps with topc, FLOPS, or no penalty (control).
# topc penalizes weight outside the top 10 terms. FLOPS is normalized by the teacher.
# Full MS MARCO: exact search with a paired test vs L2_r256 and interleaved SEISMIC timing
# against L2_r256 and the teacher. run_combo.sh reuses the FLOPS penalty.
# Steps are skipped when their result exists. Needs run_depth.sh, run_budget.sh and run_prf.sh results.
# Before running:  export HF_TOKEN=<token>
# Usage:  GPU=3 nohup bash scripts/run_next.sh > next.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-3}
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$DATA/env_lion/bin/python; PS=$DATA/env311/bin/python
LD=$DATA/lion_distill; FULL=$DATA/lion_full; OUT=$DATA/lion_cost_full; FD=$FULL/docs_top512.npz
C="--enc $DATA/msmarco_200000_lion --sub $DATA/msmarco_200000 --zip $DATA/msmarco.zip --out $LD --repo scaling-retriever"
FILTER="Warning|^Configuration|^Building|^Distributing|^Number|^Avg"
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; }
while [ "$(used)" -gt 2000 ]; do echo "$(date +%H:%M) GPU $GPU busy, waiting..."; sleep 600; done

echo "######## 1. L2_r256 queries for held-out train queries (for the gate) ########"
$PY src/evaluation/lion_eval_large.py --stage queries --sub $DATA/prf_val --out $DATA/lion_prf/val --distill $LD --variants L2_r256 2>&1 | grep -E "запросы|queries|Error"

echo "######## 2. fine-tuning L2_r256 with a search-cost penalty ########"
train() {
  local TAG=$1; shift
  [ -f "$LD/compact_$TAG.pt" ] || $PY src/distill/lion_compact.py --stage train --tag "$TAG" --layers 2 --head-rank 256 --qtopk 0 \
    --init compact_L2_r256 --steps 2000 "$@" $C > "cost_$TAG.log" 2>&1 || { echo "$TAG failed, see cost_$TAG.log"; return; }
  echo "-- $TAG"; grep -E "(шаг|step) (250|2000)," "cost_$TAG.log"
}
train L2_r256_ft
train L2_r256_topc05 --reg topc --w-reg 0.5
train L2_r256_topc2 --reg topc --w-reg 2
train L2_r256_flops01 --reg flops --w-reg 0.1
train L2_r256_flops03 --reg flops --w-reg 0.3
NEW=""
for T in L2_r256_ft L2_r256_topc05 L2_r256_topc2 L2_r256_flops01 L2_r256_flops03; do [ -f "$LD/compact_$T.json" ] && NEW="$NEW,$T"; done
NEW=${NEW#,}

echo "######## 3. full MS MARCO 8.8M, exact search ########"
mkdir -p $OUT
for V in teacher L2_r256; do ln -sf "$FULL/queries_$V.npz" "$OUT/queries_$V.npz"; done
$PY src/evaluation/lion_eval_large.py --stage queries --sub $DATA/msmarco_full --out $OUT --distill $LD --variants "$NEW" 2>&1 | grep -E "запросы|queries|Error"
$PY src/evaluation/lion_eval_large.py --stage rescore --sub $DATA/msmarco_full --out $OUT --docs-dir "$FD" --keep-label 512 \
  --variants "teacher,L2_r256,$NEW" 2>&1 | grep -E "часть|shard|Error"
$PY src/evaluation/lion_eval_large.py --stage merge --sub $DATA/msmarco_full --out $OUT --zip $DATA/msmarco.zip --name "MS MARCO 8.8M" --base L2_r256

echo "######## 4. adaptive depth: oracle and L1 -> L2 gate ########"
[ -f depth_oracle.json ] || $PS experiments/negative/adaptive_depth/depth_oracle.py --docs "$FD" --sub $DATA/msmarco_full --zip $DATA/msmarco.zip \
  --dev-dir $DATA/lion_depth_full --val-dir $DATA/lion_prf/val --val-pos $LD/pos_rows.npy --out depth_oracle.json 2>&1 | grep --line-buffered -vE "$FILTER"

echo "######## 5. SEISMIC timing: one index, interleaved ########"
Q="teacher=$OUT/queries_teacher.npz L2_r256=$OUT/queries_L2_r256.npz"
for V in ${NEW//,/ }; do Q="$Q $V=$OUT/queries_$V.npz"; done
[ -f cost_search_full.json ] || $PS src/search/e2e_search_multi.py --docs "$FD" --queries $Q --sub $DATA/msmarco_full --zip $DATA/msmarco.zip \
  --base L2_r256 --n-postings 4000 --n-time 1000 --build-threads 16 --configs 3:0.95,10:1.0 --no-exact \
  --out cost_search_full.json 2>&1 | grep --line-buffered -vE "$FILTER"
echo "done"
