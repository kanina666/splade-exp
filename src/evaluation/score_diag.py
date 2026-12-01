"""Diagnostic: why teacher queries search faster at equal posting-list length. For each query variant, exact s_1 and
s_10 on the full corpus (from lion_eval_large rescore shards) and n(rho), an estimate of how many corpus documents
score >= rho * s_10 (SEISMIC prunes fewer blocks when many documents sit near the heap threshold). CPU, ~40 GB RAM.

  python src/evaluation/score_diag.py --docs lion_full/docs_top512.npz --sample 200000 --variant teacher=lion_full_impl L2_r256=lion_full_impl --out score_diag.json
"""

import argparse
import glob
import json
import os

import numpy as np
import scipy.sparse as sp


def exact_topk_scores(d, name, keep="512", k=10):
    """Exact top-k scores of a variant over all rescore/docs shards in directory d: [n_queries, k], descending."""
    best = None
    for f in sorted(glob.glob(os.path.join(d, "shards", "*.npz"))):
        z = np.load(f)
        key = f"{name}|{keep}|v"
        if key not in z.files:
            return None
        v = z[key]
        best = v[:, :k] if best is None else -np.sort(-np.hstack([best, v[:, :k]]), axis=1)[:, :k]
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument(
        "--variant", nargs="+", required=True, help="NAME=directory with queries_NAME.npz and shards/ (exact search)"
    )
    ap.add_argument("--sample", type=int, default=200000)
    ap.add_argument("--rhos", default="0.5,0.7,0.9")
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--out", default="score_diag.json")
    a = ap.parse_args()
    rhos = [float(x) for x in a.rhos.split(",")]
    docs = sp.load_npz(a.docs).tocsr()
    n_docs = docs.shape[0]
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(n_docs, size=min(a.sample, n_docs), replace=False))
    D = docs[idx].tocsr()
    del docs
    scale = n_docs / D.shape[0]
    print(f"sample of {D.shape[0]} documents out of {n_docs} (scale x{scale:.1f})", flush=True)
    results = []
    head = f"{'variant':<18} {'terms':>6} {'s_1':>7} {'s_10':>7} {'s_1/s_10':>8} " + " ".join(
        f"{'n(' + str(r) + ')':>10}" for r in rhos
    )
    print(head)
    for spec in a.variant:
        name, d = spec.split("=", 1)
        q = sp.load_npz(os.path.join(d, f"queries_{name}.npz")).tocsr()
        top = exact_topk_scores(d, name)
        if top is None:
            print(f"{name}: no exact search in {d}/shards, skipping")
            continue
        s1, s10 = top[:, 0], top[:, 9]
        counts = {r: [] for r in rhos}
        for st in range(0, q.shape[0], a.chunk):
            qc = q[st : st + a.chunk].toarray().astype(np.float32)  # [c, V]
            sc = np.asarray(D @ qc.T)  # [sample, c]
            for j in range(qc.shape[0]):
                thr = s10[st + j]
                col = sc[:, j]
                for r in rhos:
                    counts[r].append(float((col >= r * thr).sum()) * scale)
        res = {
            "variant": name,
            "terms": float(q.nnz / q.shape[0]),
            "s1_mean": float(s1.mean()),
            "s10_mean": float(s10.mean()),
            "s1_over_s10_median": float(np.median(s1 / np.maximum(s10, 1e-9))),
        }
        for r in rhos:
            res[f"n_{r}_median"] = float(np.median(counts[r]))
            res[f"n_{r}_mean"] = float(np.mean(counts[r]))
        results.append(res)
        print(
            f"{name:<18} {res['terms']:>6.0f} {res['s1_mean']:>7.2f} {res['s10_mean']:>7.2f} "
            f"{res['s1_over_s10_median']:>8.3f} " + " ".join(f"{res[f'n_{r}_median']:>10.0f}" for r in rhos),
            flush=True,
        )
    print("n(rho): median over queries of the estimated number of corpus documents scoring >= rho * s_10")
    json.dump(results, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
