#!/bin/bash
# Student projection as an implicit layer trained directly on the ranking metric (200k subset, Lion-SP index).
# Starts from compact_L2_r256 (2 layers + rank-256 head); only the head (and tau) is trained.
# Before running:  export HF_TOKEN=<token>
# Usage (from the repository root):  GPU=1 nohup bash experiments/negative/implicit_budget/run_implicit.sh > implicit.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
X=experiments/negative/implicit_budget
export PYTHONPATH="$PWD/src:$PWD/$X${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-1}
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$DATA/env_lion/bin/python
C="--enc $DATA/msmarco_200000_lion --sub $DATA/msmarco_200000 --zip $DATA/msmarco.zip --out $DATA/lion_distill --repo scaling-retriever"
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; }
while [ "$(used)" -gt 2000 ]; do echo "$(date +%H:%M) GPU $GPU busy, waiting..."; sleep 600; done

train() {
  local TAG=$1; shift
  echo "######## $TAG ########"
  [ -f "$DATA/lion_distill/compact_$TAG.pt" ] || $PY $X/lion_implicit.py --stage train --tag "$TAG" "$@" $C > "implicit_$TAG.log" 2>&1 \
    || { echo "$TAG failed, see implicit_$TAG.log"; return; }
  grep -E "(шаг|step) (100|1000|2000)," "implicit_$TAG.log"; tail -n 1 "implicit_$TAG.log"
}
train L2_r256_bb   --method blackbox  --target teacher
train L2_r256_pert --method perturbed --target teacher
train L2_r256_bb_df --method blackbox --target teacher --cost df --learn-tau --tau0 0.01
echo "######## MS MARCO train positive passages (for the qrels target) ########"
[ -f "$DATA/lion_distill/pos_docs.npz" ] || $PY $X/lion_implicit.py --stage pos $C > implicit_pos.log 2>&1 || { echo "pos failed, see implicit_pos.log"; }
[ -f "$DATA/lion_distill/pos_docs.npz" ] && train L2_r256_bb_qrels --method blackbox --target qrels
echo "######## evaluation (exact search, 200k) ########"
$PY src/distill/lion_compact.py --stage eval $C 2>&1 | tee implicit_eval.log | tail -n 16
echo "######## SEISMIC search: base student vs metric-trained ########"
for V in L2_r256 L2_r256_bb L2_r256_bb_df; do
  [ -f "$DATA/lion_distill/enc/$V/queries.npz" ] || continue
  $DATA/env311/bin/python src/search/e2e_search.py --enc "$DATA/lion_distill/enc/$V" --sub "$DATA/msmarco_200000" --zip "$DATA/msmarco.zip" \
    --n-postings 2000 --n-time 500 --out implicit_search_$V.json > implicit_search_$V.log 2>&1
  echo "-- $V"; grep -E 'cut=3,|cut=10,' implicit_search_$V.log
done
echo "done"
