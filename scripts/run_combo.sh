#!/bin/bash
# Count documents with scores near the top-10 cutoff to compare teacher and student queries.
# Fine-tune for 6,000 steps: L2_r256 (control), 25% MLP, and 25% MLP with a 0.3 FLOPS penalty.
#    Evaluation: 200k (encoding latency in one run), full MS MARCO (exact search, paired test vs L2_r256),
#    interleaved SEISMIC timing (together with L2_r256_flops03 and L2_r256_w25 from earlier runs).
# Steps are skipped when their result exists. Before running:  export HF_TOKEN=<token>
# Usage:  GPU=3 nohup bash scripts/run_combo.sh > combo.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-3}
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$DATA/env_lion/bin/python; PS=$DATA/env311/bin/python
LD=$DATA/lion_distill; FULL=$DATA/lion_full; OUT=$DATA/lion_combo_full; FD=$FULL/docs_top512.npz
CF=$DATA/lion_cost_full; WF=$DATA/lion_width_full
C="--enc $DATA/msmarco_200000_lion --sub $DATA/msmarco_200000 --zip $DATA/msmarco.zip --out $LD --repo scaling-retriever"
FILTER="Warning|^Configuration|^Building|^Distributing|^Number|^Avg"

echo "######## 1. diagnostic: scores near the threshold (CPU) ########"
V="teacher=$CF L2_r256=$CF L2_r256_ft=$CF L2_r256_flops01=$CF L2_r256_flops03=$CF L2_r256_topc05=$CF L2_r256_topc2=$CF"
V="$V L2_r256_w25=$WF L2_r256_w12=$WF L2=$FULL L4=$FULL L2_r256_bb_qrels=$DATA/lion_full_impl"
[ -f score_diag.json ] || $PS src/evaluation/score_diag.py --docs "$FD" --sample 200000 --variant $V --out score_diag.json 2>&1 | grep --line-buffered -v Warning

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; }
while [ "$(used)" -gt 2000 ]; do echo "$(date +%H:%M) GPU $GPU busy, waiting..."; sleep 600; done

echo "######## 2. fine-tuning for 6000 steps ########"
train() {
  local TAG=$1 INIT=$2; shift 2
  [ -f "$LD/compact_$TAG.pt" ] || $PY src/distill/lion_compact.py --stage train --tag "$TAG" --layers 2 --head-rank 256 --qtopk 0 \
    --init "$INIT" --steps 6000 "$@" $C > "combo_$TAG.log" 2>&1 || { echo "$TAG failed, see combo_$TAG.log"; return 1; }
  echo "-- $TAG"; grep -E "(шаг|step) (250|3000|6000)," "combo_$TAG.log"
}
train L2_r256_ft6k compact_L2_r256
train L2_r256_w25_6k compact_L2_r256_w25
train L2_r256_w25_flops03 compact_L2_r256_w25 --reg flops --w-reg 0.3
NEW=""
for T in L2_r256_ft6k L2_r256_w25_6k L2_r256_w25_flops03; do [ -f "$LD/compact_$T.json" ] && NEW="$NEW,$T"; done
NEW=${NEW#,}

echo "######## 3. 200k: exact search and encoding latency (one GPU, one run) ########"
[ -f combo_eval200k.log ] && grep -q '"L2_r256_w25_flops03"' combo_eval200k.log || $PY src/distill/lion_compact.py --stage eval $C > combo_eval200k.log 2>&1
grep -E '"variant": "(teacher|L2_r256|L2_r256_ft|L2_r256_ft6k|L2_r256_flops03|L2_r256_w25|L2_r256_w25_6k|L2_r256_w25_flops03)"' combo_eval200k.log

echo "######## 4. full MS MARCO 8.8M, exact search ########"
mkdir -p $OUT
for VV in teacher L2_r256; do ln -sf "$FULL/queries_$VV.npz" "$OUT/queries_$VV.npz"; done
$PY src/evaluation/lion_eval_large.py --stage queries --sub $DATA/msmarco_full --out $OUT --distill $LD --variants "$NEW" 2>&1 | grep -E "запросы|queries|Error"
$PY src/evaluation/lion_eval_large.py --stage rescore --sub $DATA/msmarco_full --out $OUT --docs-dir "$FD" --keep-label 512 \
  --variants "L2_r256,$NEW" 2>&1 | grep --line-buffered -E "часть|shard|Error"
$PY src/evaluation/lion_eval_large.py --stage merge --sub $DATA/msmarco_full --out $OUT --zip $DATA/msmarco.zip --name "MS MARCO 8.8M" --base L2_r256

echo "######## 5. SEISMIC timing: one index, interleaved ########"
Q="teacher=$OUT/queries_teacher.npz L2_r256=$OUT/queries_L2_r256.npz"
Q="$Q L2_r256_flops03=$CF/queries_L2_r256_flops03.npz L2_r256_w25=$WF/queries_L2_r256_w25.npz"
for VV in ${NEW//,/ }; do Q="$Q $VV=$OUT/queries_$VV.npz"; done
[ -f combo_search_full.json ] || $PS src/search/e2e_search_multi.py --docs "$FD" --queries $Q --sub $DATA/msmarco_full --zip $DATA/msmarco.zip \
  --base L2_r256 --n-postings 4000 --n-time 1000 --build-threads 16 --configs 3:0.95,10:1.0 --no-exact \
  --out combo_search_full.json 2>&1 | grep --line-buffered -vE "$FILTER"
echo "done"
