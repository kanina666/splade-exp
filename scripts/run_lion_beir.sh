#!/bin/bash
# Lion-SP on BEIR: teacher and compressed query encoders, documents unpruned and pruned to 512/256 terms.
# Before running:  export HF_TOKEN=<token>
# Usage:  GPU=1 nohup bash scripts/run_lion_beir.sh > lion_beir.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-1}
SETS=${SETS:-"scifact nfcorpus arguana scidocs fiqa"}
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$DATA/env_lion/bin/python
$PY -c "import pyarrow" 2>/dev/null || $DATA/env_lion/bin/pip install -q pyarrow
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; }
while [ "$(used)" -gt 2000 ]; do echo "$(date +%H:%M) GPU $GPU busy, waiting..."; sleep 600; done
for B in $SETS; do
  SUB=$DATA/beir/$B; OUT=$DATA/lion_beir/$B
  echo "######## $B ########"
  [ -s "$SUB/corpus.jsonl" ] && [ -s "$SUB/queries.jsonl" ] || $PY src/evaluation/lion_eval_large.py --stage fetch_beir --beir $B --sub "$SUB" || { echo "$B download failed"; continue; }
  $PY src/evaluation/lion_eval_large.py --stage queries --sub "$SUB" --out "$OUT" --distill "$DATA/lion_distill" --max-len-q 128 --q-bs ${QBS:-64} \
    > "lion_beir_$B.log" 2>&1 || { echo "$B: queries failed, see lion_beir_$B.log"; continue; }
  $PY src/evaluation/lion_eval_large.py --stage docs --sub "$SUB" --out "$OUT" --shard 20000 >> "lion_beir_$B.log" 2>&1 \
    || { echo "$B: documents failed, see lion_beir_$B.log"; continue; }
  $PY src/evaluation/lion_eval_large.py --stage merge --sub "$SUB" --out "$OUT" --shard 20000 --name "BEIR $B" | tail -n 14
done
echo "done"
