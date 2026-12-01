"""Plain SEISMIC vs SEISMIC with early termination on k-th score growth (search_adaptive of the patched
pyseismic-lsr) on one index and query set: terms are visited by descending weight and traversal stops once the
k-th heap score grew by less than stop_eps after a term (from min_terms on). Parameters on tune, numbers on test;
ratio = latency / best plain-SEISMIC latency at equal recall, with a 95% bootstrap CI.

  python experiments/negative/adaptive_seismic/seismic_adaptive_eval.py --docs docs.npz --queries queries.npz --n-postings 1000 --out adapt_1000.npz
"""

import argparse
import time

import numpy as np
import scipy.sparse as sp

from seismic_utils import build_index, make_dataset

CUTS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
HFS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
A_CUTS = [5, 8, 10, 15, 20, 30]
A_HFS = [0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
A_EPS = [0.0, 0.001, 0.01, 0.02, 0.05]
A_MIN = [1, 2, 3]


def measure(args, docs, queries):
    import seismic

    assert hasattr(
        seismic.SeismicIndex, "search_adaptive"
    ), "plain pyseismic-lsr build installed; the patched one (with search_adaptive) is required"
    stype = seismic.get_seismic_string()
    ds = make_dataset(docs, False)
    index = build_index(ds, False, args.n_postings, args.build_threads)

    docs_csc = docs.tocsc()
    n_q = queries.shape[0]
    comps, vals, exact = [], [], []
    for qi in range(n_q):
        s, e = queries.indptr[qi], queries.indptr[qi + 1]
        idx, val = queries.indices[s:e], queries.data[s:e].astype(np.float32)
        comps.append(np.array([str(i) for i in idx], dtype=stype))
        vals.append(val)
        scores = np.asarray(docs_csc[:, idx] @ val.astype(np.float64)).ravel()
        exact.append(set(np.argpartition(-scores, args.k)[: args.k].tolist()))

    # With early stopping disabled, both search paths must return the same results.
    for qi in range(min(50, n_q)):
        a = [r[2] for r in index.search(str(qi), comps[qi], vals[qi], args.k, 10, 0.9)]
        b = [r[2] for r in index.search_adaptive(str(qi), comps[qi], vals[qi], args.k, 10, 0.9, float("-inf"), 1)]
        assert a == b, "search_adaptive with termination disabled differs from search"

    configs = [("base", c, h, np.nan, 0) for c in CUTS for h in HFS]
    configs += [("adapt", c, h, e, m) for c in A_CUTS for h in A_HFS for e in A_EPS for m in A_MIN]
    L = np.zeros((n_q, len(configs)))
    R = np.zeros((n_q, len(configs)))
    for qi in range(n_q):  # warm-up
        index.search(str(qi), comps[qi], vals[qi], args.k, 10, 0.9)
    t_start = time.time()
    # Repeat one plain configuration at the start, middle, and end to measure load drift.
    probe_j = next((i for i, c in enumerate(configs) if c[0] == "base" and c[1] == 5 and c[2] == 0.9), 0)
    drift = []

    def probe():
        kind0, c0, h0, _, _ = configs[probe_j]
        t0 = time.perf_counter_ns()
        for qi in range(n_q):
            index.search(str(qi), comps[qi], vals[qi], args.k, c0, h0)
        drift.append((time.perf_counter_ns() - t0) / 1000.0 / n_q)

    # Shuffle config order within each query block to reduce bias from server load drift.
    probe()
    blocks = [np.arange(s, min(s + args.block, n_q)) for s in range(0, n_q, args.block)]
    rng_order = np.random.default_rng(2026)
    for bi, qblock in enumerate(blocks):
        if bi == len(blocks) // 2:
            probe()
        for j in rng_order.permutation(len(configs)):
            kind, c, h, e, m = configs[j]
            for qi in qblock:
                best = np.inf
                for _ in range(args.repeats):
                    t0 = time.perf_counter_ns()
                    if kind == "base":
                        res = index.search(str(qi), comps[qi], vals[qi], args.k, c, h)
                    else:
                        res = index.search_adaptive(str(qi), comps[qi], vals[qi], args.k, c, h, e, m)
                    best = min(best, time.perf_counter_ns() - t0)
                L[qi, j] = best / 1000.0
                R[qi, j] = len(exact[qi] & {int(r[2]) for r in res}) / args.k
        print(f"  query blocks {bi + 1}/{len(blocks)}, {time.time() - t_start:.0f} s elapsed", flush=True)
    probe()
    print(
        "drift control (mean latency of one plain config at start/middle/end, us): "
        + " / ".join(f"{x:.1f}" for x in drift)
        + f"; spread {100 * (max(drift) - min(drift)) / min(drift):.1f}%",
        flush=True,
    )
    np.savez(
        args.out,
        L=L,
        R=R,
        kind=np.array([c[0] for c in configs]),
        params=np.array([c[1:] for c in configs], dtype=float),
        drift=np.array(drift),
    )
    print("measurements saved to", args.out, flush=True)


def frontier(rec, lat):
    o = np.argsort(lat)
    fr_r, fr_l, best = [], [], -1.0
    for i in o:
        if rec[i] > best + 1e-12:
            fr_r.append(rec[i])
            fr_l.append(lat[i])
            best = rec[i]
    return np.array(fr_r), np.array(fr_l)


def interp(fr, target):
    fr_r, fr_l = fr
    if target < fr_r[0] or target > fr_r[-1]:
        return np.nan
    return float(np.interp(target, fr_r, fr_l))


def analyze(args):
    d = np.load(args.out)
    L, R, kind, params = d["L"], d["R"], d["kind"], d["params"]
    n_q = L.shape[0]
    base = np.flatnonzero(kind == "base")
    adapt = np.flatnonzero(kind == "adapt")
    name = lambda j: (
        f"cut={int(params[j, 0])},hf={params[j, 1]}"
        if kind[j] == "base"
        else f"maxcut={int(params[j, 0])},hf={params[j, 1]},eps={params[j, 2]},min={int(params[j, 3])}"
    )
    print(f"queries={n_q} n_postings={args.n_postings}; latency in microseconds, single thread\n")

    res = {}
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_q)
        tune, test = np.sort(perm[: n_q // 2]), np.sort(perm[n_q // 2 :])
        fr_test = frontier(R[test][:, base].mean(0), L[test][:, base].mean(0))
        for target in args.targets:
            for label, cols in (("base", base), ("adapt", adapt)):
                ok = [j for j in cols if R[tune, j].mean() >= target]
                if not ok:
                    res.setdefault((target, label), []).append(None)
                    continue
                j = min(ok, key=lambda j: L[tune, j].mean())
                r, l = R[test, j].mean(), L[test, j].mean()
                ratio = l / interp(fr_test, r)
                # Compare p95 at the same recall target, using the plain configuration selected on tune.
                jb = min([b for b in base if R[tune, b].mean() >= target], key=lambda b: L[tune, b].mean())
                p95r = np.percentile(L[test, j], 95) / np.percentile(L[test, jb], 95)
                his = []
                for _ in range(args.n_boot):
                    s = test[rng.integers(0, len(test), len(test))]
                    fb = frontier(R[s][:, base].mean(0), L[s][:, base].mean(0))
                    b = interp(fb, R[s, j].mean())
                    if np.isfinite(b) and b > 0:
                        his.append(L[s, j].mean() / b)
                lo, hi = (
                    (np.percentile(his, 2.5), np.percentile(his, 97.5))
                    if len(his) > args.n_boot // 2
                    else (np.nan, np.nan)
                )
                res.setdefault((target, label), []).append(
                    {
                        "recall": r,
                        "lat": l,
                        "p95": np.percentile(L[test, j], 95),
                        "ratio": ratio,
                        "lo": lo,
                        "hi": hi,
                        "p95r": p95r,
                        "cfg": name(j),
                    }
                )

    # sharpen_eval.py parses the rows of this table with a regex: keep the row format unchanged.
    print(f"Summary over seeds {args.seeds} (parameters on tune, numbers on test).")
    print("ratio: vs the best plain SEISMIC config at the same recall; [CI]: 95% bootstrap (seed mean of bounds);")
    print("CI<1: seeds whose upper bound is < 1; p95r: latency p95 vs p95 of the plain config for the same target.\n")
    print(
        f"{'target':>6} | {'method':<5} {'recall':>6} {'us':>6} {'p95':>6} {'ratio':>6} {'CI':>14} {'CI<1':>5} "
        f"{'p95r':>5}  config (seed {args.seeds[0]})"
    )
    for target in args.targets:
        for label in ("base", "adapt"):
            v = res[(target, label)]
            if any(x is None for x in v):
                print(f"{target:>6.2f} | {label:<5} unreachable")
                continue
            g = lambda key: np.array([x[key] for x in v], dtype=float)
            ci = f"[{np.nanmean(g('lo')):.2f}, {np.nanmean(g('hi')):.2f}]"
            print(
                f"{target:>6.2f} | {label:<5} {g('recall').mean():>6.3f} {g('lat').mean():>6.0f} "
                f"{g('p95').mean():>6.0f} {np.nanmean(g('ratio')):>6.2f} {ci:>14} "
                f"{int(np.sum(g('hi') < 1 - 1e-9)):>2}/{len(v):<2} {np.nanmean(g('p95r')):>5.2f}  {v[0]['cfg']}"
            )
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--n-postings", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--block", type=int, default=50, help="query block size for interleaving configs")
    ap.add_argument("--build-threads", type=int, default=8)
    ap.add_argument("--targets", type=float, nargs="+", default=[0.90, 0.95, 0.97])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if not args.analyze_only:
        docs = sp.load_npz(args.docs).tocsr()
        docs.sort_indices()
        queries = sp.load_npz(args.queries).tocsr()
        queries.sort_indices()
        measure(args, docs, queries)
    analyze(args)


if __name__ == "__main__":
    main()
