#!/bin/bash
# Repeat the Lion-SP query distillation on an AdaSparse-1B index (200k subset).
#   1) encode 200k with AdaSparse, MRR, full-model query latency;
#   2) students for the AdaSparse index: 2 layers, then 2 layers + rank-256 head (same distillation as for Lion-SP);
#   3) evaluation of all query encoders; 4) SEISMIC search (CPU) for teacher and student.
# Before running:  export HF_TOKEN=<token>;  the authors' code is cloned from github.com/ViViVidam/AdaSparse
# Usage:  GPU=2 nohup bash scripts/run_ada.sh > ada.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-2}
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
[ -d AdaSparse ] || git clone --depth 1 https://github.com/ViViVidam/AdaSparse || exit 1
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$DATA/env_lion/bin/python
SUB=$DATA/msmarco_200000; ZIP=$DATA/msmarco.zip
ENC=$DATA/msmarco_200000_ada; OUT=$DATA/ada_distill
C="--backend ada --repo AdaSparse --enc $ENC --sub $SUB --zip $ZIP --out $OUT"
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; }
while [ "$(used)" -gt 2000 ]; do echo "$(date +%H:%M) GPU $GPU busy, waiting..."; sleep 600; done

echo "######## 1. AdaSparse-1B: 200k encoding, quality, query latency ########"
$PY src/evaluation/ada_check.py --repo AdaSparse --sub "$SUB" --zip "$ZIP" --out-dir "$ENC" > ada_check.log 2>&1 \
  || { echo "failed, see ada_check.log"; tail -n 20 ada_check.log; exit 1; }
grep -E "docs|точный|exact|GPU|CPU" ada_check.log
echo "######## 2. students for the AdaSparse index ########"
[ -f "$OUT/cand.npy" ] || $PY src/distill/lion_distill.py --stage prep $C > ada_prep.log 2>&1 || { echo "prep failed, see ada_prep.log"; exit 1; }
[ -f "$OUT/student_L2.pt" ] || $PY src/distill/lion_distill.py --stage student --layers 2 $C > ada_student_L2.log 2>&1 \
  || { echo "L2 failed, see ada_student_L2.log"; exit 1; }
tail -n 1 ada_student_L2.log
[ -f "$OUT/compact_L2_r256.pt" ] || $PY src/distill/lion_compact.py --stage train --layers 2 --head-rank 256 --tag L2_r256 $C \
  > ada_compact_L2_r256.log 2>&1 || { echo "L2_r256 failed, see ada_compact_L2_r256.log"; exit 1; }
tail -n 1 ada_compact_L2_r256.log
echo "######## 3. query encoder evaluation ########"
$PY src/distill/lion_compact.py --stage eval $C 2>&1 | tee ada_compact_eval.log | tail -n 8
echo "######## 4. SEISMIC search (CPU) ########"
mkdir -p "$OUT/enc/teacher_full"
ln -sf "$ENC/docs.npz" "$OUT/enc/teacher_full/docs.npz"; ln -sf "$ENC/queries.npz" "$OUT/enc/teacher_full/queries.npz"
for V in teacher_full L2_r256 L2; do
  [ -f "$OUT/enc/$V/queries.npz" ] || continue
  echo "-- $V queries"
  $DATA/env311/bin/python src/search/e2e_search.py --enc "$OUT/enc/$V" --sub "$SUB" --zip "$ZIP" --n-postings 2000 --n-time 500 \
    --out ada_search_$V.json > ada_search_$V.log 2>&1 || { echo "search $V failed, see ada_search_$V.log"; continue; }
  grep -E '"exact"|cut=3,|cut=5,|cut=10,' ada_search_$V.log
done
echo "done"
