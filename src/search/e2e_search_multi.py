"""SEISMIC search for several query-encoder variants on ONE index with per-query interleaved timing.
Load on a shared server drifts within minutes, so the index is built once and every query is timed for all variants
in a rotating order; besides median latency, the paired speedup vs --base is the median of t_base(q) / t_variant(q).

  python src/search/e2e_search_multi.py --docs DOCS.npz --queries L2_r256=a/queries.npz L2_r256_bb_df=b/queries.npz \
      --sub msmarco_200000 --zip msmarco.zip --base L2_r256 --out search_multi.json
"""

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp

from seismic_utils import build_index, is_large_vocab, make_dataset, query_components
from utils import exact_top_k, load_qrels, mrr_at10, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--queries", nargs="+", required=True, help="NAME=path/to/queries.npz")
    ap.add_argument("--sub", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--configs", default="3:0.95,5:0.9,10:1.0,20:1.0", help="comma-separated query_cut:heap_factor")
    ap.add_argument("--n-postings", type=int, default=2000)
    ap.add_argument("--n-time", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--build-threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--no-exact",
        action="store_true",
        help="skip exact search (hours on 8.8M docs); recall@10 vs exact is then not reported",
    )
    a = ap.parse_args()
    import seismic

    docs = sp.load_npz(a.docs).tocsr()
    docs.sort_indices()
    names, Q = [], {}
    for spec in a.queries:
        n, p = spec.split("=", 1)
        q = sp.load_npz(p).tocsr()
        q.sort_indices()
        names.append(n)
        Q[n] = q
    assert a.base in Q, "--base must be one of --queries"
    q_ids = read_jsonl(os.path.join(a.sub, "queries.jsonl"), "_id")
    doc_ids = read_jsonl(os.path.join(a.sub, "corpus.jsonl"), "_id")
    qrels = load_qrels(a.zip, "dev")

    print(
        f"{docs.shape[0]} documents, {docs.nnz / docs.shape[0]:.0f} terms/doc; variants: "
        + ", ".join(f"{n} ({Q[n].nnz / Q[n].shape[0]:.0f} terms)" for n in names),
        flush=True,
    )
    exact, results = {}, []
    docs_t = None if a.no_exact else docs.T.tocsr()
    for n in [] if a.no_exact else names:
        exact[n] = exact_top_k(Q[n], docs_t, a.k)
        results.append({"variant": n, "config": "exact", "MRR@10": mrr_at10(exact[n], q_ids, doc_ids, qrels)})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    del docs_t

    stype = seismic.get_seismic_string()
    lv = is_large_vocab(docs.shape[1])
    ds = make_dataset(docs, lv)
    del docs
    t0 = time.time()
    index = build_index(ds, lv, a.n_postings, a.build_threads)
    print(f"index built in {(time.time() - t0) / 60:.1f} min", flush=True)

    comps, vals = {}, {}
    for n in names:
        comps[n], vals[n] = query_components(Q[n], stype)
    n_q = min(Q[n].shape[0] for n in names)
    n_time = min(a.n_time, n_q)
    for n in names:  # warm-up
        for qi in range(min(200, n_q)):
            index.search(str(qi), comps[n][qi], vals[n][qi], a.k, 5, 0.9)

    for spec in a.configs.split(","):
        c, h = int(spec.split(":")[0]), float(spec.split(":")[1])
        lat = {n: [] for n in names}
        for qi in range(n_time):
            sh = qi % len(names)
            for n in names[sh:] + names[:sh]:
                best = np.inf
                for _ in range(a.repeats):
                    t = time.perf_counter_ns()
                    index.search(str(qi), comps[n][qi], vals[n][qi], a.k, c, h)
                    best = min(best, time.perf_counter_ns() - t)
                lat[n].append(best / 1000.0)
        base_lat = np.array(lat[a.base])
        for n in names:
            ranked, rec = [], []
            for qi in range(n_q):
                ids = [int(r[2]) for r in index.search(str(qi), comps[n][qi], vals[n][qi], a.k, c, h)]
                ranked.append(ids)
                if n in exact:
                    rec.append(len(set(ids) & set(exact[n][qi].tolist())) / a.k)
            L = np.array(lat[n])
            r = {
                "variant": n,
                "config": f"cut={c},hf={h}",
                "recall@10": round(float(np.mean(rec)), 4) if rec else None,
                "MRR@10": mrr_at10(ranked, q_ids, doc_ids, qrels),
                "median_us": round(float(np.median(L)), 1),
                "p95_us": round(float(np.percentile(L, 95)), 1),
                "speedup_vs_base": round(float(np.median(base_lat / L)), 3),
            }
            print(json.dumps(r, ensure_ascii=False), flush=True)
            results.append(r)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
