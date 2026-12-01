#!/bin/bash
# One PRF step instead of encoder depth: L0 / L1 + PRF vs L2_r256 and the teacher, full MS MARCO.
#  1) (GPU, ~10 min) L0_r256 / L1_r256 queries for 2000 held-out train queries, used to tune PRF and train the gate;
#     dev is not used for tuning;
#  2) (CPU, ~200 GB RAM, 1-2 h) prf_search.py: SEISMIC index over top-512 documents, k / p / alpha tuning per budget B,
#     gate, dev evaluation, interleaved search timing.
# Needs run_depth.sh (lion_depth_full/queries_*.npz) and run_budget.sh (lion_distill/pos_rows.npy) results.
# Before running:  export HF_TOKEN=<token>
# Usage (from the repository root):  GPU=3 nohup bash experiments/negative/prf/run_prf.sh > prf.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-3}
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
PY=$DATA/env_lion/bin/python; PS=$DATA/env311/bin/python
LD=$DATA/lion_distill; VAL=$DATA/lion_prf/val; VSUB=$DATA/prf_val
for f in "$LD/pos_rows.npy" "$DATA/lion_depth_full/queries_L0_r256.npz" "$DATA/lion_depth_full/queries_L1_r256.npz"; do
  [ -f "$f" ] || { echo "$f is missing: run run_budget.sh and run_depth.sh first"; exit 1; }
done

echo "######## 1. L0 / L1 queries for held-out train queries ########"
mkdir -p $VSUB $VAL
[ -f $VSUB/queries.jsonl ] || $PY -c "
import json
t = json.load(open('$LD/texts.json', encoding='utf-8'))[-2000:]
with open('$VSUB/queries.jsonl', 'w', encoding='utf-8') as f:
    for i, x in enumerate(t):
        f.write(json.dumps({'_id': f'v{i}', 'text': x}, ensure_ascii=False) + '\n')
"
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; }
while [ "$(used)" -gt 2000 ]; do echo "$(date +%H:%M) GPU $GPU busy, waiting..."; sleep 600; done
$PY src/evaluation/lion_eval_large.py --stage queries --sub $VSUB --out $VAL --distill $LD --variants L0_r256,L1_r256 2>&1 | grep -E "запросы|queries|Error"

echo "######## 2. PRF: tuning on validation, gate, dev, search timing ########"
$PS experiments/negative/prf/prf_search.py --docs $DATA/lion_full/docs_top512.npz --sub $DATA/msmarco_full --zip $DATA/msmarco.zip \
  --dev-dir $DATA/lion_depth_full --val-dir $VAL --val-pos $LD/pos_rows.npy --out prf_results.json 2>&1 \
  | grep -vE "Warning|^Configuration|^Building|^Distributing|^Number|^Avg"
echo "done"
