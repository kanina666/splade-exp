# Query encoder compression for learned sparse retrieval

How far can we shrink a sparse query encoder while keeping the document representations fixed? The experiments start
with Lion-SP-1B and distill smaller query encoders by dropping transformer layers, factorizing the vocabulary head,
or pruning the MLP. A separate set of runs tests whether a FLOPS penalty can reduce the number of active query terms.
Exact search measures ranking quality. SEISMIC timings measure what happens downstream, when those query vectors
reach the index.

The main comparison uses 8.8 million MS MARCO passages and 2,000 dev queries. The repository also contains scripts
for BEIR and AdaSparse-1B, plus SPLADE and inference-free OpenSearch experiments on a 200k-passage subset of MS MARCO.
The tables below use results saved in this repository.

## Lion-SP on full MS MARCO

For exact search, the rows below share the same Lion-SP document vectors, pruned to 512 terms per passage. The
two-layer student with a rank-256 head scores 0.3922 MRR@10, compared with 0.4030 for the 16-layer teacher. Adding a
FLOPS penalty of 0.3 reduces the average number of active query terms from 321 to 253 in this comparison.

| Query encoder | Mean query terms | MRR@10 | nDCG@10 | R@100 |
| --- | ---: | ---: | ---: | ---: |
| Lion-SP-1B teacher | 291.7 | 0.4030 | 0.4706 | 0.9262 |
| L4, full head | | 0.3963 | 0.4621 | 0.9155 |
| L2, full head | | 0.3928 | 0.4575 | 0.9090 |
| L2, rank-256 head | 321.0 | 0.3922 | 0.4564 | 0.9095 |
| L2, rank-256 head, FLOPS penalty | 253.0 | 0.3924 | 0.4575 | 0.9094 |
| L2, rank-256 head, 25% MLP width | 319.5 | 0.3854 | 0.4491 | 0.9073 |
| L1, rank-256 head | | 0.3768 | | |
| L0, rank-256 head | | 0.3127 | | |

Sources are [lion_full.json](results/lion_full.json), [cost_full.json](results/cost_full.json),
[width_full.json](results/width_full.json), and [depth_search_full.json](results/depth_search_full.json).
Empty cells indicate metrics absent from the reported comparison.

The teacher's query vectors were faster to search than the students' in the SEISMIC run below. Search times are
single-threaded and exclude query encoding. The variants were timed in rotating order on one index
(`n_postings=4000`, `query_cut=10`, `heap_factor=1.0`). The speedup column is the median of the per-query ratios
against the two-layer student.

| Query encoder | Recall@10 vs exact | MRR@10 | Median search (µs) | Paired speedup |
| --- | ---: | ---: | ---: | ---: |
| Lion-SP-1B teacher | 0.9450 | 0.3978 | 2044.9 | 1.248 |
| L2, rank-256 head | 0.9413 | 0.3884 | 2751.3 | 1.000 |
| L1, rank-256 head | 0.9355 | 0.3702 | 2962.6 | 0.967 |
| L0, rank-256 head | 0.9397 | 0.3098 | 3472.2 | 0.816 |

The other search settings and p95 timings are in [depth_search_full.json](results/depth_search_full.json).

## SPLADE on the 200k subset

This experiment times single-query encoding on one CPU thread and evaluates retrieval with exact search on the
200k-passage subset. Compare these MRR values within this table. [distill_eval.json](results/distill_eval.json)

| Query encoder | Parameters (M) | Median encoding (ms) | MRR@10 |
| --- | ---: | ---: | ---: |
| SPLADE teacher | 109.5 | 98.4 | 0.8470 |
| BERT L4 H512 | 28.8 | 31.3 | 0.8366 |
| BERT L4 H256 | 11.2 | 13.3 | 0.8327 |
| BERT L2 H128 | 4.4 | 6.4 | 0.8163 |

## Other experiments

- [Implicit sparse layers and budget projection](experiments/negative/implicit_budget) compare trained heads with
  training-free pruning and projection at matched query lengths. [Implicit results](results/implicit_full.json),
  [budget results](results/budget_full.json).
- [Pseudo-relevance feedback](experiments/negative/prf) adds one feedback step to the L0 and L1 encoders.
  [PRF results](results/prf_results.json).
- [Adaptive depth](experiments/negative/adaptive_depth) compares an oracle with a learned gate for choosing between
  one and two layers per query. [Depth results](results/depth_oracle.json).
- [Adaptive SEISMIC](experiments/negative/adaptive_seismic) tests early stopping against tuned plain search on SPLADE
  vectors. [1,000 postings](experiments/negative/adaptive_seismic/results/adaptive_np1000.txt),
  [2,000 postings](experiments/negative/adaptive_seismic/results/adaptive_np2000.txt).

The [exploratory scripts](experiments/exploratory) contain two unevaluated ideas: cross-encoder reranking and
rescaling query weights before exact rescoring.

## Running the experiments

The [shell scripts](scripts) were written for a Linux research server. Run them from the repository root.
`DATA` defaults to `/data/$USER` and holds the datasets, checkpoints, and Python environments. Set `GPU` to select
the CUDA device. Export `HF_TOKEN` with access to `meta-llama/Llama-3.2-1B` for the Lion-SP and AdaSparse runs.

```bash
export DATA="${DATA:-/data/$USER}"
python -m venv "$DATA/env" && "$DATA/env/bin/pip" install -r requirements-splade.txt
python3.11 -m venv "$DATA/env311" && "$DATA/env311/bin/pip" install -r requirements-search.txt
python3.11 -m venv "$DATA/env_lion" && "$DATA/env_lion/bin/pip" install -r requirements-lion.txt
```

Activate `env` for [run_msmarco.sh](scripts/run_msmarco.sh), which calls `python3` from the shell. The Lion-SP
environment pins NumPy 1.26 and PyArrow 16.1.0. [run_lion.sh](scripts/run_lion.sh) clones
[scaling-retriever](https://github.com/hansizeng/scaling-retriever), and [run_ada.sh](scripts/run_ada.sh) clones
[AdaSparse](https://github.com/ViViVidam/AdaSparse). For direct Python invocations, add `src/` to `PYTHONPATH`.

The [SEISMIC archive](third_party/seismic/seismic_patched.tar.gz) contains pyseismic-lsr 0.5.4 with the
[early-stopping patch](third_party/seismic/seismic_stop.patch). The [build script](experiments/negative/adaptive_seismic/build_and_run_adaptive.sh)
builds it with Rust nightly and maturin, installs it in `env311`, and starts the 200k comparison.
Runs that only call `search` can use the plain PyPI build.

The Lion-SP runs assume prepared `msmarco_200000` and `msmarco_full` datasets and student checkpoints in
`$DATA/lion_distill`. [run_msmarco.sh](scripts/run_msmarco.sh) and [run_full.sh](scripts/run_full.sh) include the
data preparation steps. [run_lion.sh](scripts/run_lion.sh), [run_lion_night.sh](scripts/run_lion_night.sh), and
[run_lion_gpu.sh](scripts/run_lion_gpu.sh) cover the earlier encoding and distillation runs. For the full-corpus
comparisons, the run order was:

1. [run_lion_full.sh](scripts/run_lion_full.sh) for full MS MARCO exact search and the pruned document vectors.
2. [run_lion_full_search.sh](scripts/run_lion_full_search.sh) for the teacher and rank-256 student in SEISMIC.
3. [run_lion_beir.sh](scripts/run_lion_beir.sh) for SciFact, NFCorpus, ArguAna, SciDocs, and FiQA.
4. [run_ada.sh](scripts/run_ada.sh) for the AdaSparse repeat.
5. [run_depth.sh](scripts/run_depth.sh) and [run_width.sh](scripts/run_width.sh) for depth and MLP width ablations.
6. [run_next.sh](scripts/run_next.sh) for the FLOPS penalty (part B) and [run_combo.sh](scripts/run_combo.sh) for
   width pruning with longer fine-tuning, with and without the penalty.

The smaller SPLADE and inference-free runs have their own launchers:
[run_e2e.sh](scripts/run_e2e.sh), [run_if.sh](scripts/run_if.sh), [run_speed.sh](scripts/run_speed.sh), and
[run_if3.sh](scripts/run_if3.sh). Some [saved results](results) retain the original Russian JSON keys to match the
files read by the analysis scripts.
