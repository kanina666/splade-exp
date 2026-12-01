#!/bin/bash
# 1) Inference-free model: corpus encoding, end-to-end latency, headroom for faster search (SEISMIC + simulator);
# 2) batched SPLADE query encoding on GPU/CPU.
# Usage:  GPU=1 nohup bash scripts/run_if.sh > if.log 2>&1 &
# Steps run sequentially so that timing measurements do not interfere.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-1}
ENC=$DATA/msmarco_200000_enc
ENC_IF=$DATA/msmarco_200000_if
SUB=$DATA/msmarco_200000
PY=$DATA/env/bin/python
PY311=$DATA/env311/bin/python
export HF_HOME=$DATA/hf

echo "######## 1. inference-free: corpus encoding (GPU) ########"
if [ ! -f "$ENC_IF/queries.npz" ]; then
  CUDA_VISIBLE_DEVICES=$GPU $PY src/data/encode_if.py --sub "$SUB" --out-dir "$ENC_IF" --timing-out if_encode.json \
    --fp16 --batch-size 64 || exit 1
fi

echo "######## 2. SPLADE: batched query encoding ########"
CUDA_VISIBLE_DEVICES=$GPU $PY src/evaluation/e2e_batch.py --model naver/splade-cocondenser-ensembledistil --enc "$ENC" \
  --sub "$SUB" --out e2e_batch.json | tee e2e_batch.txt

echo "######## 3. inference-free: SEISMIC search and end-to-end latency ########"
$PY311 src/search/e2e_search.py --enc "$ENC_IF" --sub "$SUB" --zip "$DATA/msmarco.zip" --n-postings 2000 \
  --n-time 1000 --out e2e_search_if.json || exit 1
$PY src/evaluation/e2e_report.py --encode if_encode.json --search e2e_search_if.json | tee e2e_report_if.txt

echo "######## 4. inference-free: headroom for adaptive search in real SEISMIC ########"
$PY311 src/search/seismic_eval.py --docs "$ENC_IF/docs.npz" --queries "$ENC_IF/queries.npz" --n-postings 2000 \
  --out "$DATA/seismic_if.npz" > seismic_if.txt 2>&1
if $PY311 -c "import seismic; assert hasattr(seismic.SeismicIndex, 'search_adaptive')" 2>/dev/null; then
  $PY311 experiments/negative/adaptive_seismic/seismic_adaptive_eval.py --docs "$ENC_IF/docs.npz" \
    --queries "$ENC_IF/queries.npz" --n-postings 2000 --out "$DATA/adapt_if.npz" > adaptive_if.txt 2>&1
else
  echo "patched SEISMIC not installed: skipping early termination" | tee adaptive_if.txt
fi

echo "######## 5. inference-free: simulator (impact-ordered traversal, in-search stopping rules) ########"
CUDA_VISIBLE_DEVICES="" $PY src/simulator/eval_depth.py --docs "$ENC_IF/docs.npz" --queries "$ENC_IF/queries.npz" --lam 2000 \
  > depth_if.txt 2>&1
echo "done: e2e_batch.txt e2e_report_if.txt seismic_if.txt adaptive_if.txt depth_if.txt"
