#!/bin/bash
# Lion-SP-1B feasibility check on the 200k subset: environment, encoding, query latency, SEISMIC search.
# Requires HF_TOKEN in the environment.
# Usage:  GPU=1 nohup bash scripts/run_lion.sh > lion.log 2>&1 &     (GPU: index as in nvidia-smi)
# Encoding (GPU) starts immediately; timing (query encoding, SEISMIC search) waits for other measurements.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-1}
ENV=$DATA/env_lion
OUT=$DATA/msmarco_200000_lion
SUB=$DATA/msmarco_200000
export HF_HOME=$DATA/hf PIP_CACHE_DIR=$DATA/pipcache CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set: export HF_TOKEN=... and run again"; exit 1; }

echo "######## 1. environment ########"
if [ ! -x "$ENV/bin/python" ]; then
  "$DATA/env311/bin/python" -m venv "$ENV" || exit 1
  "$ENV/bin/pip" install -q --upgrade pip > /dev/null
  "$ENV/bin/pip" install -q torch==2.5.1 transformers==4.43.1 tokenizers==0.19.1 peft==0.14.0 accelerate==1.2.0 \
    huggingface-hub==0.26.5 safetensors ujson numpy==1.26.4 scipy==1.13.1 || exit 1
fi
[ -d scaling-retriever ] || git clone --depth 1 https://github.com/hansizeng/scaling-retriever || exit 1
"$ENV/bin/python" -c "from huggingface_hub import hf_hub_download; hf_hub_download('meta-llama/Llama-3.2-1B', 'config.json'); print('access to Llama-3.2-1B: ok')" \
  || { echo "no access to meta-llama/Llama-3.2-1B: accept the licence on the model page with this account"; exit 1; }

echo "######## 2. encoding 200k (GPU) ########"
[ -f "$OUT/queries.npz" ] || "$ENV/bin/python" src/evaluation/lion_check.py --stage encode --repo scaling-retriever --sub "$SUB" \
  --zip "$DATA/msmarco.zip" --out-dir "$OUT" > lion_encode.log 2>&1 || { echo "encoding failed, see lion_encode.log"; exit 1; }
tail -n 2 lion_encode.log

while pgrep -f "bash (.*/)?run_(full|full_if|rerank|shape)\.sh" > /dev/null; do echo "waiting for other measurements..."; sleep 300; done
echo "######## 3. query encoding latency ########"
"$ENV/bin/python" src/evaluation/lion_check.py --stage time --repo scaling-retriever --sub "$SUB" --zip "$DATA/msmarco.zip" \
  --out-dir "$OUT" 2>&1 | grep -E "GPU|CPU"
echo "######## 4. SEISMIC search with Lion-SP vectors ########"
$DATA/env311/bin/python src/search/e2e_search.py --enc "$OUT" --sub "$SUB" --zip "$DATA/msmarco.zip" --n-postings 2000 \
  --n-time 1000 --out lion_search.json > lion_search.log 2>&1
tail -n 10 lion_search.log
echo "done"
