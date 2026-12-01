#!/bin/bash
# CPU run: paired MRR comparison and SEISMIC timing for the implicit-layer variants.
# Save timings in forward and reverse variant order to check for load drift.
# Usage (from the repository root):  nohup bash experiments/negative/implicit_budget/run_implicit2.sh > implicit2.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
export OMP_NUM_THREADS=4
E=$DATA/lion_distill/enc
VARS="L2_r256 L2_r256_bb L2_r256_bb_df L2_r256_bb_qrels L2_r256_pert"
echo "######## significance (exact search, 200k, paired test vs L2_r256) ########"
$DATA/env_lion/bin/python src/evaluation/sig_test.py --enc $DATA/msmarco_200000_lion --sub $DATA/msmarco_200000 --zip $DATA/msmarco.zip \
  --dir $E --base L2_r256 --variants L2_r256_bb L2_r256_bb_df L2_r256_bb_qrels L2_r256_pert
echo "######## SEISMIC search, pass 1 (forward order) and 2 (reverse) ########"
for PASS in 1 2; do
  ORDER=$VARS; [ $PASS = 2 ] && ORDER=$(echo $VARS | tr ' ' '\n' | tac | tr '\n' ' ')
  for V in $ORDER; do
    $DATA/env311/bin/python src/search/e2e_search.py --enc "$E/$V" --sub "$DATA/msmarco_200000" --zip "$DATA/msmarco.zip" \
      --n-postings 2000 --n-time 500 --out implicit2_search_${V}_p$PASS.json > implicit2_search_${V}_p$PASS.log 2>&1
    echo "-- $V (pass $PASS, $(uptime | sed 's/.*load average/load/'))"
    grep -E 'cut=3,|cut=10,' implicit2_search_${V}_p$PASS.log
  done
done
echo "done"
