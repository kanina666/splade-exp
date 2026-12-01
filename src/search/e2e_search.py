"""End-to-end latency, part 2: SEISMIC search (including exact rescoring of candidates via the forward index).
For each (query_cut, heap_factor): single-thread per-query latency (min over --repeats on --n-time queries),
recall@10 against exact top-10 of the same model and MRR@10 on dev qrels; exact search gives the quality ceiling.

  python src/search/e2e_search.py --enc ENC --sub SUB --zip msmarco.zip --n-postings 2000 --out e2e_search.json
"""

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp

from seismic_utils import build_index, is_large_vocab, make_dataset, query_components
from utils import exact_top_k, load_qrels, mrr_at10, read_jsonl

CONFIGS = [(1, 1.0), (2, 0.95), (3, 0.95), (4, 0.9), (5, 0.9), (5, 0.85), (6, 1.0), (8, 1.0), (10, 1.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--n-postings", type=int, default=2000)
    ap.add_argument("--n-time", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--build-threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import seismic

    docs = sp.load_npz(os.path.join(args.enc, "docs.npz")).tocsr()
    docs.sort_indices()
    queries = sp.load_npz(os.path.join(args.enc, "queries.npz")).tocsr()
    queries.sort_indices()
    q_ids = read_jsonl(os.path.join(args.sub, "queries.jsonl"), "_id")
    doc_ids = read_jsonl(os.path.join(args.sub, "corpus.jsonl"), "_id")
    qrels = load_qrels(args.zip, "dev")

    exact = exact_top_k(queries, docs.T.tocsr(), args.k)
    results = [{"config": "exact", "recall@10": 1.0, "MRR@10": mrr_at10(exact, q_ids, doc_ids, qrels)}]

    stype = seismic.get_seismic_string()
    lv = is_large_vocab(docs.shape[1])
    ds = make_dataset(docs, lv)
    index = build_index(ds, lv, args.n_postings, args.build_threads)
    comps, vals = query_components(queries, stype)

    # Brute force in the same engine, as a latency reference.
    bf = []
    for qi in range(min(50, queries.shape[0])):
        t0 = time.perf_counter_ns()
        ds.search(str(qi), comps[qi], vals[qi], args.k)
        bf.append((time.perf_counter_ns() - t0) / 1000.0)
    results[0].update({"median_us": round(float(np.median(bf)), 1), "p95_us": round(float(np.percentile(bf, 95)), 1)})

    n_time = min(args.n_time, queries.shape[0])
    for qi in range(n_time):
        index.search(str(qi), comps[qi], vals[qi], args.k, 5, 0.9)
    configs = CONFIGS + (
        [(15, 1.0), (20, 1.0), (30, 0.95), (50, 0.95), (80, 0.9)] if queries.nnz / queries.shape[0] > 50 else []
    )  # long queries (LLM-based models)
    for c, h in configs:
        lat, ranked, rec = [], [], []
        for qi in range(queries.shape[0]):
            best = np.inf
            for _ in range(args.repeats if qi < n_time else 1):
                t0 = time.perf_counter_ns()
                res = index.search(str(qi), comps[qi], vals[qi], args.k, c, h)
                best = min(best, time.perf_counter_ns() - t0)
            if qi < n_time:
                lat.append(best / 1000.0)
            ids = [int(r[2]) for r in res]
            ranked.append(ids)
            rec.append(len(set(ids) & set(exact[qi].tolist())) / args.k)
        r = {
            "config": f"cut={c},hf={h}",
            "recall@10": round(float(np.mean(rec)), 4),
            "MRR@10": mrr_at10(ranked, q_ids, doc_ids, qrels),
            "median_us": round(float(np.median(lat)), 1),
            "p95_us": round(float(np.percentile(lat, 95)), 1),
        }
        print(json.dumps(r, ensure_ascii=False), flush=True)
        results.append(r)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
