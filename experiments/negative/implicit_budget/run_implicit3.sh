#!/bin/bash
# Implicit layer, follow-up:
#  1) quality-sparsity curve: target alpha * teacher + (1 - alpha) * qrels, alpha = 0.25 / 0.5 / 0.75
#     (alpha = 1 is L2_r256_bb, alpha = 0 is L2_r256_bb_qrels); 200k evaluation and paired test;
#  2) full MS MARCO 8.8M (saved top-512 documents, no re-encoding) and BEIR:
#     L2_r256 vs L2_r256_bb_df and L2_r256_bb_qrels, paired significance test;
#  3) SEISMIC timing on one index, interleaved by query (200k and 8.8M).
# Existing outputs are reused on restart.
# Before running:  export HF_TOKEN=<token>
# Usage (from the repository root):  GPU=3 nohup bash experiments/negative/implicit_budget/run_implicit3.sh > implicit3.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
X=experiments/negative/implicit_budget
export PYTHONPATH="$PWD/src:$PWD/$X${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
GPU=${GPU:-3}
SETS=${SETS:-"scifact nfcorpus arguana scidocs fiqa"}
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set"; exit 1; }
export HF_HOME=$DATA/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$DATA/env_lion/bin/python; PS=$DATA/env311/bin/python
LD=$DATA/lion_distill
C="--enc $DATA/msmarco_200000_lion --sub $DATA/msmarco_200000 --zip $DATA/msmarco.zip --out $LD --repo scaling-retriever"
NEW="L2_r256_bb_df,L2_r256_bb_qrels"
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU"; }
while [ "$(used)" -gt 2000 ]; do echo "$(date +%H:%M) GPU $GPU busy, waiting..."; sleep 600; done

echo "######## 1. curve: alpha * teacher + (1 - alpha) * qrels ########"
for AL in 0.25 0.5 0.75; do
  TAG=L2_r256_bb_mix${AL#0.}
  [ -f "$LD/compact_$TAG.pt" ] || $PY $X/lion_implicit.py --stage train --tag "$TAG" --method blackbox --target mix --alpha $AL $C \
    > "implicit_$TAG.log" 2>&1 || { echo "$TAG failed, see implicit_$TAG.log"; continue; }
  echo "-- $TAG: $(tail -n 1 implicit_$TAG.log)"
done
[ -f implicit3_eval.log ] && grep -q mix5 implicit3_eval.log || $PY src/distill/lion_compact.py --stage eval $C > implicit3_eval.log 2>&1
grep -E '"L2_r256"|_bb|mix' implicit3_eval.log
$PY src/evaluation/sig_test.py --enc $DATA/msmarco_200000_lion --sub $DATA/msmarco_200000 --zip $DATA/msmarco.zip --dir $LD/enc --base L2_r256 \
  --variants L2_r256_bb_mix25 L2_r256_bb_mix5 L2_r256_bb_mix75 2>&1 | grep -v Warning

echo "######## 2a. full MS MARCO 8.8M, top-512 documents ########"
FULL=$DATA/lion_full; OUT=$DATA/lion_full_impl; mkdir -p $OUT
for V in teacher L2_r256; do ln -sf "$FULL/queries_$V.npz" "$OUT/queries_$V.npz"; done
$PY src/evaluation/lion_eval_large.py --stage queries --sub $DATA/msmarco_full --out $OUT --distill $LD --variants $NEW 2>&1 | grep -E "запросы|queries|Error"
DOCS=$FULL/docs_top512; [ -d "$DOCS" ] && [ -n "$(ls $DOCS)" ] || DOCS=$FULL/docs_top512.npz
$PY src/evaluation/lion_eval_large.py --stage rescore --sub $DATA/msmarco_full --out $OUT --docs-dir "$DOCS" --keep-label 512 \
  --variants teacher,L2_r256,$NEW 2>&1 | grep -E "часть|shard|Error"
$PY src/evaluation/lion_eval_large.py --stage merge --sub $DATA/msmarco_full --out $OUT --zip $DATA/msmarco.zip --name "MS MARCO 8.8M" --base L2_r256

echo "######## 2b. BEIR ########"
$PY -c "import pyarrow" 2>/dev/null || $DATA/env_lion/bin/pip install -q "pyarrow==16.1.0"
for B in $SETS; do
  SUB=$DATA/beir/$B; OB=$DATA/lion_beir_impl/$B; mkdir -p $OB
  echo "-- $B"
  for V in teacher L2_r256; do [ -f "$DATA/lion_beir/$B/queries_$V.npz" ] && ln -sf "$DATA/lion_beir/$B/queries_$V.npz" "$OB/queries_$V.npz"; done
  $PY src/evaluation/lion_eval_large.py --stage queries --sub $SUB --out $OB --distill $LD --variants teacher,L2_r256,$NEW --max-len-q 128 --q-bs ${QBS:-16} \
    > implicit3_beir_$B.log 2>&1 || { echo "$B: queries failed, see implicit3_beir_$B.log"; continue; }
  $PY src/evaluation/lion_eval_large.py --stage docs --sub $SUB --out $OB --shard 20000 --keeps 512 --variants teacher,L2_r256,$NEW \
    >> implicit3_beir_$B.log 2>&1 || { echo "$B: documents failed, see implicit3_beir_$B.log"; continue; }
  $PY src/evaluation/lion_eval_large.py --stage merge --sub $SUB --out $OB --shard 20000 --name "BEIR $B" --base L2_r256 | tail -n 14
done

echo "######## 3a. SEISMIC speed, 200k: one index, per-query interleaving ########"
E=$LD/enc
Q200="teacher=$DATA/msmarco_200000_lion/queries.npz"
for V in L2_r256 L2_r256_bb L2_r256_bb_df L2_r256_bb_qrels L2_r256_bb_mix25 L2_r256_bb_mix5 L2_r256_bb_mix75; do
  [ -f "$E/$V/queries.npz" ] && Q200="$Q200 $V=$E/$V/queries.npz"
done
[ -f implicit3_search200k.json ] || $PS src/search/e2e_search_multi.py --docs $DATA/msmarco_200000_lion/docs.npz --queries $Q200 \
  --sub $DATA/msmarco_200000 --zip $DATA/msmarco.zip --base L2_r256 --n-postings 2000 --n-time 1000 \
  --out implicit3_search200k.json > implicit3_search200k.log 2>&1
grep -vE "Warning" implicit3_search200k.log

echo "######## 3b. SEISMIC speed, 8.8M (needs ~200 GB RAM, free: $(free -g | awk '/Mem/{print $7}') GB) ########"
[ -f "$FULL/docs_top512.npz" ] || $PS src/data/merge_shards.py "$FULL/docs_top512" "$FULL/docs_top512.npz"
QF="teacher=$OUT/queries_teacher.npz L2_r256=$OUT/queries_L2_r256.npz L2_r256_bb_df=$OUT/queries_L2_r256_bb_df.npz L2_r256_bb_qrels=$OUT/queries_L2_r256_bb_qrels.npz"
[ -f implicit3_search_full.json ] || $PS src/search/e2e_search_multi.py --docs "$FULL/docs_top512.npz" --queries $QF \
  --sub $DATA/msmarco_full --zip $DATA/msmarco.zip --base L2_r256 --n-postings 4000 --n-time 500 --build-threads 16 \
  --out implicit3_search_full.json > implicit3_search_full.log 2>&1
grep -vE "Warning" implicit3_search_full.log
echo "done"
