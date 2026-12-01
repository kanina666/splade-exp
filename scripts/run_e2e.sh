#!/bin/bash
# End-to-end latency (query encoding + SEISMIC search) and the depth vs document-concentration correlation check.
# Usage:  GPU=1 nohup bash scripts/run_e2e.sh > e2e.log 2>&1 &
# Steps run sequentially: timing must not overlap with our other jobs.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-1}
ENC=$DATA/msmarco_200000_enc
SUB=$DATA/msmarco_200000
export HF_HOME=$DATA/hf

echo "######## 1. query encoding ########"
CUDA_VISIBLE_DEVICES=$GPU $DATA/env/bin/python src/evaluation/e2e_encode.py --model naver/splade-cocondenser-ensembledistil \
  --enc "$ENC" --sub "$SUB" --zip "$DATA/msmarco.zip" --n-time 500 --out e2e_encode.json || exit 1

echo "######## 2. SEISMIC search ########"
$DATA/env311/bin/python src/search/e2e_search.py --enc "$ENC" --sub "$SUB" --zip "$DATA/msmarco.zip" --n-postings 2000 \
  --n-time 1000 --out e2e_search.json || exit 1

echo "######## 3. summary ########"
$DATA/env/bin/python src/evaluation/e2e_report.py --encode e2e_encode.json --search e2e_search.json | tee e2e_report.txt

echo "######## 4. depth vs document concentration ########"
$DATA/env/bin/python src/simulator/corr_doc_conc.py --docs "$ENC/docs.npz" --queries "$ENC/queries.npz" --lam 2000 | tee corr_lam2000.txt
echo "done: e2e_report.txt corr_lam2000.txt"
