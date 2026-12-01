#!/bin/bash
# Second inference-free model: OpenSearch doc-v3-distill (activation log(1 + log(1 + relu))), 200k subset.
# Encoding starts immediately on a free GPU (default 4, nvidia-smi numbering); SEISMIC timing waits for other runs.
# Usage:  GPU=4 nohup bash scripts/run_if3.sh > if3.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-4}
ENC=$DATA/msmarco_200000_if3
SUB=$DATA/msmarco_200000
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "######## 1. encoding (GPU $GPU) ########"
[ -f "$ENC/queries.npz" ] || $DATA/env/bin/python src/data/encode_if.py --model opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill \
  --double-log --sub "$SUB" --out-dir "$ENC" --timing-out if3_encode.json --fp16 --batch-size 16 > if3_encode.log 2>&1 \
  || { echo "encoding failed, see if3_encode.log"; exit 1; }
grep -E "ненулевых|nnz" if3_encode.log

while pgrep -f "bash (.*/)?run_(full|full_if|rerank|shape|lion)\.sh" > /dev/null; do echo "waiting for other measurements..."; sleep 300; done
echo "######## 2. SEISMIC search and MRR ########"
$DATA/env311/bin/python src/search/e2e_search.py --enc "$ENC" --sub "$SUB" --zip "$DATA/msmarco.zip" --n-postings 2000 \
  --n-time 1000 --out if3_search.json > if3_search.log 2>&1
grep -E '"exact"|cut=3,hf=0.95|cut=6,hf=1.0' if3_search.log; python3 -c "import json; r=json.load(open('if3_search.json')); print('exact MRR@10:', r[0]['MRR@10'])"
echo "######## 3. adaptive SEISMIC (block interleaving) ########"
$DATA/env311/bin/python experiments/negative/adaptive_seismic/seismic_adaptive_eval.py --docs "$ENC/docs.npz" --queries "$ENC/queries.npz" --n-postings 2000 \
  --block 50 --out "$DATA/adapt_if3.npz" > adaptive_if3.txt 2>&1
grep -E "дрейф|drift|^ +0\.9" adaptive_if3.txt
echo "done: if3_search.log adaptive_if3.txt"
