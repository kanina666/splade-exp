#!/bin/bash
# Student depth ablation: which parts of Lion-SP-1B the query encoder actually needs.
# Students with a rank-256 head and 0 / 1 / 2 / 4 transformer layers (trained as L2_r256: KL + MSE to the teacher):
#   L0_r256: no transformer layers (token embeddings -> norm -> head); L1_r256: 1 layer; L2_r256: existing;
#   L4_r256: 4 layers. The existing L2 / L4 with the full head and the teacher separate layers from the head.
# Evaluation: 200k (exact search, GPU encoding latency), full MS MARCO 8.8M (exact search, paired test vs L2_r256),
# BEIR, SEISMIC speed on 8.8M (one index, interleaved timing).
# Steps are skipped when their result exists. Before running:  export HF_TOKEN=<token>
# Usage:  GPU=3 nohup bash scripts/run_depth.sh > depth.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-3}
SETS=${SETS:-"scifact nfcorpus arguana scidocs fiqa"}
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$DATA/env_lion/bin/python; PS=$DATA/env311/bin/python
LD=$DATA/lion_distill; FULL=$DATA/lion_full
C="--enc $DATA/msmarco_200000_lion --sub $DATA/msmarco_200000 --zip $DATA/msmarco.zip --out $LD --repo scaling-retriever"
NEW="L0_r256,L1_r256,L4_r256"
OLD="teacher,L4,L2,L2_r256"
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; }
while [ "$(used)" -gt 2000 ]; do echo "$(date +%H:%M) GPU $GPU busy, waiting..."; sleep 600; done

echo "######## 1. training students with 0 / 1 / 4 layers + rank-256 head ########"
for K in 0 1 4; do
  TAG=L${K}_r256
  [ -f "$LD/compact_$TAG.pt" ] || $PY src/distill/lion_compact.py --stage train --layers $K --head-rank 256 --qtopk 0 --tag $TAG $C \
    > depth_$TAG.log 2>&1 || { echo "$TAG failed, see depth_$TAG.log"; continue; }
  echo "-- $TAG"; grep -vE "Warning|warn|torch.load|past_key_values" depth_$TAG.log | head -n 1; tail -n 1 depth_$TAG.log
done

echo "######## 2. 200k: exact search and single-query GPU encoding latency ########"
[ -f depth_eval200k.log ] && grep -q '"L0_r256"' depth_eval200k.log || $PY src/distill/lion_compact.py --stage eval $C > depth_eval200k.log 2>&1
grep -E '"variant": "(teacher|L2|L4|L0_r256|L1_r256|L2_r256|L4_r256)"' depth_eval200k.log

echo "######## 3. full MS MARCO 8.8M, top-512 documents ########"
OUT=$DATA/lion_depth_full; mkdir -p $OUT
for V in ${OLD//,/ }; do ln -sf "$FULL/queries_$V.npz" "$OUT/queries_$V.npz"; done
$PY src/evaluation/lion_eval_large.py --stage queries --sub $DATA/msmarco_full --out $OUT --distill $LD --variants $NEW 2>&1 | grep -E "запросы|queries|Error"
$PY src/evaluation/lion_eval_large.py --stage rescore --sub $DATA/msmarco_full --out $OUT --docs-dir "$FULL/docs_top512.npz" --keep-label 512 \
  --variants "$OLD,$NEW" 2>&1 | grep -E "часть|shard|Error"
$PY src/evaluation/lion_eval_large.py --stage merge --sub $DATA/msmarco_full --out $OUT --zip $DATA/msmarco.zip --name "MS MARCO 8.8M" --base L2_r256

echo "######## 4. BEIR ########"
$PY -c "import pyarrow" 2>/dev/null || $DATA/env_lion/bin/pip install -q "pyarrow==16.1.0"
for B in $SETS; do
  SUB=$DATA/beir/$B; OB=$DATA/lion_beir_depth/$B; mkdir -p $OB
  echo "-- $B"
  for V in ${OLD//,/ }; do [ -f "$DATA/lion_beir/$B/queries_$V.npz" ] && ln -sf "$DATA/lion_beir/$B/queries_$V.npz" "$OB/queries_$V.npz"; done
  $PY src/evaluation/lion_eval_large.py --stage queries --sub $SUB --out $OB --distill $LD --variants "$OLD,$NEW" --max-len-q 128 --q-bs ${QBS:-16} \
    > depth_beir_$B.log 2>&1 || { echo "$B: queries failed, see depth_beir_$B.log"; continue; }
  $PY src/evaluation/lion_eval_large.py --stage docs --sub $SUB --out $OB --shard 20000 --keeps 512 --variants "$OLD,$NEW" \
    >> depth_beir_$B.log 2>&1 || { echo "$B: documents failed, see depth_beir_$B.log"; continue; }
  $PY src/evaluation/lion_eval_large.py --stage merge --sub $SUB --out $OB --shard 20000 --name "BEIR $B" --base L2_r256 | grep -vE "^$"
done

echo "######## 5. SEISMIC speed, 8.8M: one index, interleaved timing ########"
Q=""
for V in teacher L4_r256 L2_r256 L1_r256 L0_r256; do [ -f "$OUT/queries_$V.npz" ] && Q="$Q $V=$OUT/queries_$V.npz"; done
[ -f depth_search_full.json ] || $PS src/search/e2e_search_multi.py --docs "$FULL/docs_top512.npz" --queries $Q \
  --sub $DATA/msmarco_full --zip $DATA/msmarco.zip --base L2_r256 --n-postings 4000 --n-time 500 --build-threads 16 \
  --configs 3:0.95,10:1.0 --out depth_search_full.json > depth_search_full.log 2>&1
grep -vE "Warning|^Configuration|^Building|^Distributing|^Number|^Avg" depth_search_full.log
echo "done"
