#!/bin/bash
# Implicit layer with a budget (weighted-simplex projection, budget_proj.py), trained on the full corpus.
#  0) candidates for the 100k train queries: teacher top-32 in SEISMIC over the full corpus (8.8M, top-512) and the rows
#     of their labelled passages (budget_prep.py, CPU only);
#  1) fine-tuning the L2_r256 head through the budget layer with beta (2000 held-out train queries select the step;
#     dev is never used during training);
#  2) full MS MARCO exact search: trained variants vs training-free baselines (top-k pruning and the same projection
#     without training); paired test vs L2_r256.
# Steps are skipped when their result exists. Before running:  export HF_TOKEN=<token>
# Usage (from the repository root):  GPU=3 nohup bash experiments/negative/implicit_budget/run_budget.sh > budget.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
X=experiments/negative/implicit_budget
# lion_eval_large.py imports budget_proj for budget-projected variants, so X must be on PYTHONPATH.
export PYTHONPATH="$PWD/src:$PWD/$X${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-3}
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$DATA/env_lion/bin/python; PS=$DATA/env311/bin/python
LD=$DATA/lion_distill; FULL=$DATA/lion_full; OUT=$DATA/lion_budget_full
FD=$FULL/docs_top512.npz
C="--enc $DATA/msmarco_200000_lion --sub $DATA/msmarco_200000 --zip $DATA/msmarco.zip --out $LD --repo scaling-retriever"

echo "######## 0. full-corpus candidates ########"
[ -f "$LD/cand_full.npy" ] || $PS $X/budget_prep.py --docs "$FD" --sub $DATA/msmarco_full --msmarco-200k $DATA/msmarco_200000 \
  --zip $DATA/msmarco.zip --out $LD 2>&1 | grep -vE "Warning|^Configuration|^Building|^Distributing|^Number|^Avg"
[ -f "$LD/cand_full.npy" ] || { echo "candidates were not produced"; exit 1; }

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; }
while [ "$(used)" -gt 2000 ]; do echo "$(date +%H:%M) GPU $GPU busy, waiting..."; sleep 600; done

echo "######## 1. training through the budget layer ########"
train() {
  local TAG=$1; shift
  [ -f "$LD/compact_$TAG.pt" ] || $PY $X/lion_implicit.py --stage train --tag "$TAG" --pool full --full-docs "$FD" \
    --proj budget --method blackbox --init compact_L2_r256 "$@" $C > "budget_$TAG.log" 2>&1 \
    || { echo "$TAG failed, see budget_$TAG.log"; return; }
  echo "-- $TAG"; grep -E "валидация до|беру шаг|validation before|selected step" "budget_$TAG.log"
}
train L2_r256_B60q --beta 0.6 --target qrels
train L2_r256_B75q --beta 0.75 --target qrels
train L2_r256_B90q --beta 0.9 --target qrels
train L2_r256_B75t --beta 0.75 --target teacher
train L2_r256_B75qkl --beta 0.75 --target qrels --w-kl 0.5
TRAINED=""
for T in L2_r256_B60q L2_r256_B75q L2_r256_B90q L2_r256_B75t L2_r256_B75qkl; do
  [ -f "$LD/compact_$T.pt" ] && TRAINED="$TRAINED,$T"
done
TRAINED=${TRAINED#,}

echo "######## 2. full MS MARCO: trained vs training-free pruning and projection ########"
mkdir -p $OUT
ln -sf "$FULL/queries_L2_r256.npz" "$OUT/queries_L2_r256.npz"
$PY src/evaluation/lion_eval_large.py --stage queries --sub $DATA/msmarco_full --out $OUT --distill $LD --variants "$TRAINED" 2>&1 | grep -E "запросы|queries|Error"
BASE=$($PY $X/budget_baselines.py --dir $OUT --src L2_r256 --topk 64,128,192 --beta 0.6,0.75,0.9 | tee /dev/stderr | tail -n 1)
$PY src/evaluation/lion_eval_large.py --stage rescore --sub $DATA/msmarco_full --out $OUT --docs-dir "$FD" --keep-label 512 \
  --variants "L2_r256,$TRAINED,$BASE" 2>&1 | grep -E "часть|shard|Error"
$PY src/evaluation/lion_eval_large.py --stage merge --sub $DATA/msmarco_full --out $OUT --zip $DATA/msmarco.zip --name "MS MARCO 8.8M" --base L2_r256
echo "done"
