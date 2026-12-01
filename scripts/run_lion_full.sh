#!/bin/bash
# Lion-SP on full MS MARCO (8.8M, the same 2000 dev queries): teacher and compressed query encoders, documents unpruned
# and pruned to 512/256 terms. Documents pruned to SAVE_KEEP terms are saved for SEISMIC search.
# Resume with the same arguments. For two GPUs, run one part per device.
#   GPU=1 PART=0 PARTS=2 ...  and  GPU=2 PART=1 PARTS=2 ...
# Before running:  export HF_TOKEN=<token>
# Usage:  GPU=1 PART=0 PARTS=2 nohup bash scripts/run_lion_full.sh > lion_full_0.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-1}; PART=${PART:-0}; PARTS=${PARTS:-1}
SUB=$DATA/msmarco_full; OUT=$DATA/lion_full
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$DATA/env_lion/bin/python
DISK=$(df -BG --output=avail "$DATA" | tail -n 1 | tr -dc 0-9)
SAVE_KEEP=${SAVE_KEEP:-512}
[ "$DISK" -lt 60 ] && [ "$SAVE_KEEP" = 512 ] && { echo "$DISK GB free: saving top-256 documents instead of top-512"; SAVE_KEEP=256; }
echo "free disk: $DISK GB; saving top-$SAVE_KEEP documents"
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; }
while [ "$(used)" -gt 2000 ]; do echo "$(date +%H:%M) GPU $GPU busy, waiting..."; sleep 600; done
[ "$PART" = 0 ] && { $PY src/evaluation/lion_eval_large.py --stage queries --sub "$SUB" --out "$OUT" --distill "$DATA/lion_distill" 2>&1 \
  | grep -E "запросы|queries|Error" || true; }
$PY src/evaluation/lion_eval_large.py --stage docs --sub "$SUB" --out "$OUT" --save-keep "$SAVE_KEEP" --part "$PART" --parts "$PARTS" 2>&1 \
  | grep -E "часть|shard|Error|error" || true
$PY src/evaluation/lion_eval_large.py --stage merge --sub "$SUB" --out "$OUT" --zip "$DATA/msmarco.zip" --name "MS MARCO 8.8M"
echo "done"
