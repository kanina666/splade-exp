#!/bin/bash
# Reproducibility with configs interleaved by query blocks (the same load conditions for all configs): two independent
# inference-free runs, one SPLADE run, inference-free speed-quality curves (about 4 hours).
# Usage (from the repository root):  nohup bash experiments/negative/adaptive_seismic/run_repro2.sh > repro2.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
X=experiments/negative/adaptive_seismic
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
SUB=$DATA/msmarco_200000
ZIP=$DATA/msmarco.zip
PY=$DATA/env/bin/python
PY311=$DATA/env311/bin/python
while pgrep -f "bash (.*/)?run_(if|speed|sharpen|pareto|repro)\.sh" > /dev/null; do echo "waiting for other runs..."; sleep 300; done

for R in 3 4; do
  echo "######## inference-free, run $R (block interleaving) ########"
  $PY311 $X/seismic_adaptive_eval.py --docs "$DATA/msmarco_200000_if/docs.npz" --queries "$DATA/msmarco_200000_if/queries.npz" \
    --n-postings 2000 --block 50 --out "$DATA/adapt_if_r$R.npz" > adaptive_if_r$R.txt 2>&1
  grep -E "дрейф|drift|^ +0\.9" adaptive_if_r$R.txt
done

echo "######## SPLADE (block interleaving) ########"
$PY311 $X/seismic_adaptive_eval.py --docs "$DATA/msmarco_200000_enc/docs.npz" --queries "$DATA/msmarco_200000_enc/queries.npz" \
  --n-postings 2000 --block 50 --out "$DATA/adapt_splade_r3.npz" > adaptive_splade_r3.txt 2>&1
grep -E "дрейф|drift|^ +0\.9" adaptive_splade_r3.txt

echo "######## inference-free: speed-quality curves (block interleaving) ########"
$PY311 $X/pareto_eval.py --docs "$DATA/msmarco_200000_if/docs.npz" --queries "$DATA/msmarco_200000_if/queries.npz" \
  --sub "$SUB" --zip "$ZIP" --out "$DATA/pareto_if_v3.npz" --report pareto_if_v3.txt --name inference-free \
  --block 50 > pareto_if_v3_measure.log 2>&1
$PY -m pip install -q matplotlib > /dev/null 2>&1
$PY $X/pareto_eval.py --docs "$DATA/msmarco_200000_if/docs.npz" --queries "$DATA/msmarco_200000_if/queries.npz" \
  --sub "$SUB" --zip "$ZIP" --out "$DATA/pareto_if_v3.npz" --report pareto_if_v3.txt --name inference-free \
  --analyze-only > /dev/null 2>&1
grep -E "дрейф|drift" pareto_if_v3_measure.log
echo "done: adaptive_if_r3.txt adaptive_if_r4.txt adaptive_splade_r3.txt pareto_if_v3.txt pareto_if_v3.png"
