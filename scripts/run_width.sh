#!/bin/bash
#  A) Diagnostic (CPU): why teacher queries search faster: posting-list lengths of top-cut terms, teacher vs students.
#  B) Width instead of depth: the MLP of both L2_r256 layers is pruned in stages (8192 neurons -> 50% -> 25% -> 12.5%),
#     each stage fine-tuned with the same distillation (2000 steps, starting from the previous stage). Neurons are
#     ranked by mean |silu(gate x) * up x| over 2000 train queries. Evaluation: 200k (MRR + encoding latency),
#     full MS MARCO (exact search + paired test vs L2_r256), interleaved SEISMIC timing.
# Steps are skipped when their result exists. Before running:  export HF_TOKEN=<token>
# Usage:  GPU=3 nohup bash scripts/run_width.sh > width.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-3}
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$DATA/env_lion/bin/python; PS=$DATA/env311/bin/python
LD=$DATA/lion_distill; FULL=$DATA/lion_full; OUT=$DATA/lion_width_full; FD=$FULL/docs_top512.npz
C="--enc $DATA/msmarco_200000_lion --sub $DATA/msmarco_200000 --zip $DATA/msmarco.zip --out $LD --repo scaling-retriever"
FILTER="Warning|^Configuration|^Building|^Distributing|^Number|^Avg"

echo "######## A. diagnostic: posting-list lengths of top-cut terms (CPU) ########"
QD="teacher=$FULL/queries_teacher.npz L2_r256=$FULL/queries_L2_r256.npz"
for V in L4 L2 L1_r256 L0_r256 L2_r256_topc05 L2_r256_flops03 L2_r256_bb_qrels; do
  for D in $FULL $DATA/lion_depth_full $DATA/lion_cost_full $DATA/lion_full_impl; do
    [ -f "$D/queries_$V.npz" ] && { QD="$QD $V=$D/queries_$V.npz"; break; }
  done
done
[ -f term_cost_diag.json ] || $PS src/evaluation/term_cost_diag.py --docs "$FD" --df $FULL/df_top512.npy --queries $QD --cuts 3,10 --out term_cost_diag.json
cat term_cost_diag.json >/dev/null && $PS - <<'EOF'
import json
for r in json.load(open("term_cost_diag.json")):
    print(f"cut={r['cut']:<3} {r['variant']:<18} terms {r['terms']:4.0f}  top mass {r['mass_top']:.3f}  mean list length {r['df_mean']:8.0f}  "
          f"median {r['df_median']:7.0f}  sum/query {r['df_sum_per_query_k']:6.0f}k  overlap w/ teacher {r['overlap_with_ref']:.2f}")
EOF

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; }
while [ "$(used)" -gt 2000 ]; do echo "$(date +%H:%M) GPU $GPU busy, waiting..."; sleep 600; done

echo "######## B1. staged MLP pruning: L2_r256 -> w50 -> w25 -> w12 ########"
train() {
  local TAG=$1 INIT=$2; shift 2
  [ -f "$LD/compact_$TAG.pt" ] || $PY src/distill/lion_compact.py --stage train --tag "$TAG" --layers 2 --head-rank 256 --qtopk 0 \
    --init "$INIT" --steps 2000 "$@" $C > "width_$TAG.log" 2>&1 || { echo "$TAG failed, see width_$TAG.log"; return 1; }
  echo "-- $TAG"; grep -E "MLP урезан|MLP pruned|(шаг|step) (250|2000)," "width_$TAG.log"
}
train L2_r256_w50 compact_L2_r256 --mlp-keep 0.5 && \
train L2_r256_w25 compact_L2_r256_w50 --mlp-keep 0.5 && \
train L2_r256_w12 compact_L2_r256_w25 --mlp-keep 0.5
# Control: prune directly to 25% width.
train L2_r256_w25direct compact_L2_r256 --mlp-keep 0.25
NEW=""
for T in L2_r256_w50 L2_r256_w25 L2_r256_w12 L2_r256_w25direct; do [ -f "$LD/compact_$T.json" ] && NEW="$NEW,$T"; done
NEW=${NEW#,}

echo "######## B2. 200k: exact search and encoding latency (one GPU, one run) ########"
[ -f width_eval200k.log ] && grep -q '"L2_r256_w50"' width_eval200k.log || $PY src/distill/lion_compact.py --stage eval $C > width_eval200k.log 2>&1
grep -E '"variant": "(teacher|L2_r256|L2_r256_ft|L2_r256_w50|L2_r256_w25|L2_r256_w12|L2_r256_w25direct)"' width_eval200k.log

echo "######## B3. full MS MARCO 8.8M, exact search ########"
mkdir -p $OUT
for V in teacher L2_r256; do ln -sf "$FULL/queries_$V.npz" "$OUT/queries_$V.npz"; done
[ -f "$DATA/lion_cost_full/queries_L2_r256_ft.npz" ] && ln -sf "$DATA/lion_cost_full/queries_L2_r256_ft.npz" "$OUT/queries_L2_r256_ft.npz"
$PY src/evaluation/lion_eval_large.py --stage queries --sub $DATA/msmarco_full --out $OUT --distill $LD --variants "$NEW" 2>&1 | grep -E "запросы|queries|Error"
ALL="teacher,L2_r256,$NEW"; [ -f "$OUT/queries_L2_r256_ft.npz" ] && ALL="$ALL,L2_r256_ft"
$PY src/evaluation/lion_eval_large.py --stage rescore --sub $DATA/msmarco_full --out $OUT --docs-dir "$FD" --keep-label 512 --variants "$ALL" 2>&1 | grep --line-buffered -E "часть|shard|Error"
$PY src/evaluation/lion_eval_large.py --stage merge --sub $DATA/msmarco_full --out $OUT --zip $DATA/msmarco.zip --name "MS MARCO 8.8M" --base L2_r256

echo "######## B4. SEISMIC timing: one index, interleaved ########"
Q=""; for V in ${ALL//,/ }; do Q="$Q $V=$OUT/queries_$V.npz"; done
[ -f width_search_full.json ] || $PS src/search/e2e_search_multi.py --docs "$FD" --queries $Q --sub $DATA/msmarco_full --zip $DATA/msmarco.zip \
  --base L2_r256 --n-postings 4000 --n-time 1000 --build-threads 16 --configs 3:0.95,10:1.0 --no-exact \
  --out width_search_full.json 2>&1 | grep --line-buffered -vE "$FILTER"
echo "done"
