#!/bin/bash
# Reproducibility of the adaptive SEISMIC gain: configs timed in random order (plain and adaptive mixed) with load
# drift control; two independent inference-free runs, one SPLADE run, speed-quality curves (about 4 hours).
# Usage (from the repository root):  nohup bash experiments/negative/adaptive_seismic/run_repro.sh > repro.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
X=experiments/negative/adaptive_seismic
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
SUB=$DATA/msmarco_200000
ZIP=$DATA/msmarco.zip
PY=$DATA/env/bin/python
PY311=$DATA/env311/bin/python

while pgrep -f "bash (.*/)?run_(if|speed|sharpen|pareto).sh" > /dev/null; do echo "waiting for other runs..."; sleep 300; done

for R in 1 2; do
  echo "######## inference-free, run $R ########"
  $PY311 $X/seismic_adaptive_eval.py --docs "$DATA/msmarco_200000_if/docs.npz" --queries "$DATA/msmarco_200000_if/queries.npz" \
    --n-postings 2000 --out "$DATA/adapt_if_r$R.npz" > adaptive_if_r$R.txt 2>&1
  grep -E "дрейф|drift|^ +0\.9" adaptive_if_r$R.txt
done

echo "######## SPLADE ########"
$PY311 $X/seismic_adaptive_eval.py --docs "$DATA/msmarco_200000_enc/docs.npz" --queries "$DATA/msmarco_200000_enc/queries.npz" \
  --n-postings 2000 --out "$DATA/adapt_splade_r1.npz" > adaptive_splade_r1.txt 2>&1
grep -E "дрейф|drift|^ +0\.9" adaptive_splade_r1.txt

echo "######## inference-free: speed-quality curves (random order) ########"
$PY311 $X/pareto_eval.py --docs "$DATA/msmarco_200000_if/docs.npz" --queries "$DATA/msmarco_200000_if/queries.npz" \
  --sub "$SUB" --zip "$ZIP" --out "$DATA/pareto_if_v2.npz" --report pareto_if_v2.txt --name inference-free \
  > pareto_if_v2_measure.log 2>&1
$PY $X/pareto_eval.py --docs "$DATA/msmarco_200000_if/docs.npz" --queries "$DATA/msmarco_200000_if/queries.npz" \
  --sub "$SUB" --zip "$ZIP" --out "$DATA/pareto_if_v2.npz" --report pareto_if_v2.txt --name inference-free \
  --analyze-only > /dev/null 2>&1
grep -E "дрейф|drift" pareto_if_v2_measure.log
echo "done: adaptive_if_r1.txt adaptive_if_r2.txt adaptive_splade_r1.txt pareto_if_v2.txt pareto_if_v2.png"
