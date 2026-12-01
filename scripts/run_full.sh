#!/bin/bash
# Full MS MARCO (8.8M passages), the same 2000 dev queries as the 200k subset.
# Phase 1 (inference-free): corpus -> encoding -> adaptive SEISMIC -> speed-quality curves.
# Phase 2 (SPLADE, if SPLADE=1): the same, for contrast.
# Usage:  GPU=1 SPLADE=1 nohup bash scripts/run_full.sh > full.log 2>&1 &
# Completed encoding shards are reused on restart.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-1}
SPLADE=${SPLADE:-0}
NP=${NP:-4000}
SUB=$DATA/msmarco_full
ZIP=$DATA/msmarco.zip
PY=$DATA/env/bin/python
PY311=$DATA/env311/bin/python
SAE=experiments/negative/adaptive_seismic/seismic_adaptive_eval.py
export HF_HOME=$DATA/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "######## resources ########"
free -g
df -h "$DATA"
MEM=$(free -g | awk '/Mem:/{print $7}')
DISK=$(df -BG --output=avail "$DATA" | tail -n 1 | tr -dc 0-9)
echo "available memory ${MEM} GB, disk ${DISK} GB"
[ "$DISK" -lt 60 ] && { echo "not enough disk space (~60 GB needed for two models)"; exit 1; }
[ "$MEM" -lt 48 ] && echo "WARNING: less than 48 GB of memory; SEISMIC measurements may not fit"

while pgrep -f "bash (.*/)?run_(if|speed|sharpen|pareto|repro|repro2)\.sh" > /dev/null; do echo "waiting for other runs..."; sleep 300; done

echo "######## corpus ########"
[ -f "$SUB/corpus.jsonl" ] || $PY src/data/prepare_msmarco.py --zip "$ZIP" --out-dir "$SUB" --n-docs 9000000 --n-queries 2000 || exit 1

run_model() {
  local K=$1 ENC=$DATA/msmarco_full_$1
  echo "######## $K: encoding ########"
  [ -f "$ENC/queries.npz" ] || CUDA_VISIBLE_DEVICES=$GPU $PY src/data/encode_large.py --kind $K --sub "$SUB" --out-dir "$ENC" \
    --fp16 --batch-size 64 > encode_full_$K.log 2>&1 || { echo "encoding $K failed, see encode_full_$K.log"; return 1; }
  tail -n 2 encode_full_$K.log
  echo "######## $K: adaptive SEISMIC (n_postings=$NP) ########"
  $PY311 $SAE --docs "$ENC/docs.npz" --queries "$ENC/queries.npz" --n-postings $NP --block 50 \
    --out "$DATA/adapt_full_$K.npz" > adaptive_full_$K.txt 2>&1 || { echo "measurement $K failed, see adaptive_full_$K.txt"; return 1; }
  grep -E "дрейф|drift|^ +0\.9" adaptive_full_$K.txt
  echo "######## $K: speed-quality curves ########"
  $PY311 experiments/negative/adaptive_seismic/pareto_eval.py --docs "$ENC/docs.npz" --queries "$ENC/queries.npz" --sub "$SUB" --zip "$ZIP" --n-postings $NP \
    --block 50 --out "$DATA/pareto_full_$K.npz" --report pareto_full_$K.txt --name "$K, MS MARCO 8.8M" \
    > pareto_full_${K}_measure.log 2>&1 || { echo "curves $K failed"; return 1; }
  $PY experiments/negative/adaptive_seismic/pareto_eval.py --docs "$ENC/docs.npz" --queries "$ENC/queries.npz" --sub "$SUB" --zip "$ZIP" --n-postings $NP \
    --out "$DATA/pareto_full_$K.npz" --report pareto_full_$K.txt --name "$K, MS MARCO 8.8M" --analyze-only > /dev/null 2>&1
  grep -E "дрейф|drift" pareto_full_${K}_measure.log
}

run_model if
[ "$SPLADE" = 1 ] && run_model splade
echo "done: adaptive_full_*.txt pareto_full_*.txt pareto_full_*.png"
