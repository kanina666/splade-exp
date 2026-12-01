"""Diagnostic (CPU): posting-list lengths (df over top-512 documents) of each query variant's top-c terms, their
overlap with the teacher's top-c and the query mass they carry. Saves df to --df for reuse as a per-term cost.

  python src/evaluation/term_cost_diag.py --docs lion_full/docs_top512.npz --df lion_full/df_top512.npy \
      --queries teacher=lion_full/queries_teacher.npz L2_r256=lion_full/queries_L2_r256.npz --cuts 3,10
"""

import argparse
import json
import os

import numpy as np
import scipy.sparse as sp


def top_terms(q, i, c):
    s, e = q.indptr[i], q.indptr[i + 1]
    idx, val = q.indices[s:e], q.data[s:e]
    if len(val) <= c:
        return idx, val
    top = np.argpartition(-val, c)[:c]
    return idx[top], val[top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--df", required=True)
    ap.add_argument(
        "--queries", nargs="+", required=True, help="NAME=path/queries.npz; the first one is the teacher (reference)"
    )
    ap.add_argument("--cuts", default="3,10")
    ap.add_argument("--out", default="term_cost_diag.json")
    a = ap.parse_args()
    if os.path.exists(a.df):
        df = np.load(a.df)
    else:
        docs = sp.load_npz(a.docs).tocsr()
        df = np.bincount(docs.indices, minlength=docs.shape[1]).astype(np.int64)
        np.save(a.df, df)
        print(
            f"df computed: {docs.shape[0]} documents, vocabulary {docs.shape[1]}, "
            f"{(df > 0).sum()} terms with non-empty lists",
            flush=True,
        )
        del docs
    names, Q = [], {}
    for spec in a.queries:
        n, p = spec.split("=", 1)
        names.append(n)
        Q[n] = sp.load_npz(p).tocsr()
    ref = names[0]
    results = []
    for c in [int(x) for x in a.cuts.split(",")]:
        ref_sets = [set(top_terms(Q[ref], i, c)[0].tolist()) for i in range(Q[ref].shape[0])]
        print(f"\n=== top-{c} query terms ===")
        print(
            f"{'variant':<18} {'terms':>7} {'top mass':>9} {'list length: mean':>22} {'median':>9} "
            f"{'sum/query, k':>19} {'overlap w/ teacher':>17}"
        )
        for n in names:
            q = Q[n]
            lens, sums, share, overlap, nterms = [], [], [], [], []
            for i in range(q.shape[0]):
                idx, val = top_terms(q, i, c)
                s, e = q.indptr[i], q.indptr[i + 1]
                L = df[idx]
                lens.extend(L.tolist())
                sums.append(L.sum())
                share.append(val.sum() / max(q.data[s:e].sum(), 1e-9))
                overlap.append(len(set(idx.tolist()) & ref_sets[i]) / max(len(ref_sets[i]), 1))
                nterms.append(e - s)
            r = {
                "cut": c,
                "variant": n,
                "terms": float(np.mean(nterms)),
                "mass_top": float(np.mean(share)),
                "df_mean": float(np.mean(lens)),
                "df_median": float(np.median(lens)),
                "df_sum_per_query_k": float(np.mean(sums) / 1000),
                "overlap_with_ref": float(np.mean(overlap)),
            }
            results.append(r)
            print(
                f"{n:<18} {r['terms']:>7.0f} {r['mass_top']:>9.3f} {r['df_mean']:>22.0f} {r['df_median']:>9.0f} "
                f"{r['df_sum_per_query_k']:>19.0f} {r['overlap_with_ref']:>17.2f}"
            )
    json.dump(results, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
