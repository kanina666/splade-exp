"""Stage 0 (not evaluated): does the shape of query weights give an MRR gain beyond SEISMIC hyperparameter tuning
(inference-free)? Variants on one index: plain SEISMIC with weights raised to p, and two-step search (traversal with
sharpened weights, then exact rescoring of top-k' candidates with the original weights, as in Guided Traversal).
Stages: cand (no timing), time (interleaved, idle server only), analyze (latency-MRR fronts, tune/test check).

  python experiments/exploratory/shape_eval.py --stage cand --docs ENC/docs.npz --queries ENC/queries.npz --sub SUB --zip msmarco.zip --out-dir shape_if
"""

import argparse
import os
import time

import numpy as np
import scipy.sparse as sp

from search.pareto import best_under, front_by_latency
from seismic_utils import build_index, make_dataset, query_components
from utils import load_rel

CUTS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
HFS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
PS = [1.0, 1.5, 2.0, 3.0]
TS_P, TS_K, TS_CUTS, TS_HFS = [1.5, 2.0, 3.0], [20, 50, 100], [3, 5, 8, 30], [0.8, 0.9, 1.0]


def configs():
    c = [("base", p, q, h, 10) for p in PS for q in CUTS for h in HFS]
    return c + [("twostep", p, q, h, k) for p in TS_P for k in TS_K for q in TS_CUTS for h in TS_HFS]


def setup(args):
    import seismic

    docs = sp.load_npz(args.docs).tocsr()
    docs.sort_indices()
    q0 = sp.load_npz(args.queries).tocsr()
    q0.sort_indices()
    stype = seismic.get_seismic_string()
    ds = make_dataset(docs, False)
    index = build_index(ds, False, args.n_postings, args.build_threads)
    comps, _ = query_components(q0, stype)
    vals = {}
    for p in sorted(set(PS) | set(TS_P)):
        vals[p] = [
            (q0.data[q0.indptr[qi] : q0.indptr[qi + 1]].astype(np.float64) ** p).astype(np.float32)
            for qi in range(q0.shape[0])
        ]
    return docs, q0, index, comps, vals


def search(index, comps, vals, qi, cfg):
    kind, p, c, h, k = cfg
    res = index.search(str(qi), comps[qi], vals[p][qi], int(k), int(c), float(h))
    return np.array([int(r[2]) for r in sorted(res, key=lambda r: -r[1])], dtype=np.int64)


def rescore(docs, q0, qi, cand):
    """Exact scores of the candidates with the original query; returns the top-10."""
    if cand.size == 0:
        return cand
    s, e = q0.indptr[qi], q0.indptr[qi + 1]
    qv = np.zeros(docs.shape[1])
    qv[q0.indices[s:e]] = q0.data[s:e]
    sc = docs[cand] @ qv
    return cand[np.argsort(-sc, kind="stable")[:10]]


def stage_cand(args):
    docs, q0, index, comps, vals = setup(args)
    cfgs, n_q = configs(), q0.shape[0]
    csc = docs.tocsc()
    exact = np.zeros((n_q, 10), dtype=np.int32)
    for qi in range(n_q):
        s, e = q0.indptr[qi], q0.indptr[qi + 1]
        sc = np.asarray(csc[:, q0.indices[s:e]] @ q0.data[s:e].astype(np.float64)).ravel()
        t = np.argpartition(-sc, 10)[:10]
        exact[qi] = t[np.argsort(-sc[t])]
    top = np.full((len(cfgs), n_q, 10), -1, dtype=np.int32)
    t0 = time.time()
    for j, cfg in enumerate(cfgs):
        for qi in range(n_q):
            ids = search(index, comps, vals, qi, cfg)
            if cfg[0] == "twostep":
                ids = rescore(docs, q0, qi, ids)
            ids = ids[:10]
            top[j, qi, : len(ids)] = ids
        if j % 50 == 49:
            print(f"  results: configs {j + 1}/{len(cfgs)}, {time.time() - t0:.0f} s elapsed", flush=True)
    np.savez_compressed(os.path.join(args.out_dir, "cand.npz"), top=top, exact=exact)
    print("results saved", flush=True)


def stage_time(args):
    docs, q0, index, comps, vals = setup(args)
    cfgs, n_q = configs(), q0.shape[0]
    for qi in range(n_q):
        index.search(str(qi), comps[qi], vals[1.0][qi], 10, 10, 0.9)
    L = np.zeros((n_q, len(cfgs)), dtype=np.float32)
    probe_j = cfgs.index(("base", 1.0, 5, 0.9, 10))
    drift = []

    def probe():
        t0 = time.perf_counter_ns()
        for qi in range(n_q):
            search(index, comps, vals, qi, cfgs[probe_j])
        drift.append((time.perf_counter_ns() - t0) / 1000.0 / n_q)

    # Interleave configurations by query block to reduce load-drift bias.
    probe()
    blocks = [np.arange(s, min(s + args.block, n_q)) for s in range(0, n_q, args.block)]
    rng, t0 = np.random.default_rng(2026), time.time()
    for bi, qb in enumerate(blocks):
        if bi == len(blocks) // 2:
            probe()
        for j in rng.permutation(len(cfgs)):
            kind, p, c, h, k = cfgs[j]
            for qi in qb:
                best = np.inf
                for _ in range(args.repeats):
                    t1 = time.perf_counter_ns()
                    index.search(str(qi), comps[qi], vals[p][qi], int(k), int(c), float(h))
                    best = min(best, time.perf_counter_ns() - t1)
                L[qi, j] = best / 1000.0
        print(f"  timing: blocks {bi + 1}/{len(blocks)}, {time.time() - t0:.0f} s elapsed", flush=True)
    probe()
    # Rescoring latency estimate: vectorized pass time divided by query count.
    resc = {}
    rng2 = np.random.default_rng(0)
    for k in TS_K:
        cand = rng2.integers(0, docs.shape[0], size=(n_q, k))
        rows = np.repeat(np.arange(n_q), k)
        best = np.inf
        for _ in range(5):
            t1 = time.perf_counter_ns()
            sub = docs[cand.ravel()]
            sc = np.asarray(sub.multiply(q0[rows]).sum(axis=1)).ravel().reshape(n_q, k)
            np.argsort(-sc, axis=1)[:, :10]
            best = min(best, time.perf_counter_ns() - t1)
        resc[k] = best / 1000.0 / n_q
    print(
        "drift control (us, start/middle/end): "
        + " / ".join(f"{x:.1f}" for x in drift)
        + f"; spread {100 * (max(drift) - min(drift)) / min(drift):.1f}%",
        flush=True,
    )
    print("rescoring cost per query, us: " + ", ".join(f"k'={k}: {v:.1f}" for k, v in resc.items()), flush=True)
    for j, (kind, p, c, h, k) in enumerate(cfgs):
        if kind == "twostep":
            L[:, j] += resc[k]
    np.savez(os.path.join(args.out_dir, "time.npz"), L=L, drift=np.array(drift), resc=np.array([resc[k] for k in TS_K]))


def stage_analyze(args):
    d = np.load(os.path.join(args.out_dir, "cand.npz"))
    top, exact = d["top"], d["exact"]
    L = np.load(os.path.join(args.out_dir, "time.npz"))["L"]
    cfgs = configs()
    C, n_q, _ = top.shape
    rel = load_rel(args.sub, args.zip)
    has = np.array([len(r) > 0 for r in rel])
    RR = np.zeros((C, n_q), dtype=np.float32)
    REC = np.zeros((C, n_q), dtype=np.float32)
    ex_rr = np.zeros(n_q)
    for q in range(n_q):
        ra = np.array(sorted(rel[q]), dtype=np.int64)
        hit = np.flatnonzero(np.isin(exact[q], ra))
        ex_rr[q] = 1.0 / (hit[0] + 1) if hit.size else 0.0
        hits = np.isin(top[:, q, :], ra)
        first = np.where(hits.any(1), hits.argmax(1), -1)
        RR[:, q] = np.where(first >= 0, 1.0 / (first + 1), 0.0)
        REC[:, q] = np.isin(top[:, q, :], exact[q]).sum(1) / 10
    lat = L.mean(0)
    mrr = RR[:, has].mean(1)
    rec = REC.mean(1)
    groups = {
        "SEISMIC, p=1 (tuning cut, hf)": [j for j, c in enumerate(cfgs) if c[0] == "base" and c[1] == 1.0],
        "SEISMIC, p in {1,1.5,2,3}": [j for j, c in enumerate(cfgs) if c[0] == "base"],
        "two-step (sharp traversal + rescoring)": [j for j, c in enumerate(cfgs) if c[0] == "twostep"],
    }
    groups["all together"] = list(range(C))
    name = lambda j: "{}: p={:g},cut={},hf={:g}".format(cfgs[j][0], cfgs[j][1], cfgs[j][2], cfgs[j][3]) + (
        f",k'={cfgs[j][4]}" if cfgs[j][0] == "twostep" else ""
    )
    out = []
    pr = lambda s="": (print(s), out.append(s))
    pr(f"=== {args.name}: query weight shape as a speed knob (stage 0) ===")
    pr(f"MRR@10 of exact search with the original query: {ex_rr[has].mean():.4f}")
    pr("\n1. Best MRR@10 under a latency budget (all queries; recall@10 vs exact search in brackets)")
    keys = list(groups)
    pr(f"{'budget, us':>11} | " + " | ".join(f"{k[:26]:>26}" for k in keys))
    fronts = {k: front_by_latency(lat[g], mrr[g]) for k, g in groups.items()}
    frec = {k: front_by_latency(lat[g], rec[g]) for k, g in groups.items()}
    lo = min(lat[groups[k]].min() for k in keys) * 1.05
    for B in np.unique(np.round(np.geomspace(lo, np.percentile(lat, 90), 10))):
        pr(
            f"{B:>11.0f} | "
            + " | ".join(f"{best_under(*fronts[k], B):>.4f} ({best_under(*frec[k], B):.3f})".rjust(26) for k in keys)
        )
    pr("\n2. Latency needed to reach MRR@10 (share of exact), lower is better")
    pr(f"{'MRR@10':>8} | " + " | ".join(f"{k[:26]:>26}" for k in keys))
    for frac in (0.95, 0.98, 0.99, 0.995, 1.0):
        target = ex_rr[has].mean() * frac
        cells = []
        for k in keys:
            fl, fq = fronts[k]
            i = np.flatnonzero(fq >= target)
            cells.append(f"{fl[i[0]]:>26.0f}" if i.size else f"{'-':>26}")
        pr(f"{target:>8.4f} | " + " | ".join(cells))
    pr("\n3. Fair check: config per budget selected on tune by MRR, numbers on test (3 seeds);")
    pr("   MRR difference 'all variants' minus 'p=1 only', paired 95% bootstrap")
    boot = np.random.default_rng(7)
    allg, b1 = groups["all together"], groups["SEISMIC, p=1 (tuning cut, hf)"]
    for B in np.unique(np.round(np.geomspace(lo, np.percentile(lat, 90), 8))):
        rows = []
        for seed in (0, 1, 2):
            perm = np.random.default_rng(seed).permutation(n_q)
            tune, test = np.sort(perm[: n_q // 2]), np.sort(perm[n_q // 2 :])
            tr, te = tune[has[tune]], test[has[test]]
            ok1 = [j for j in b1 if L[tune, j].mean() <= B]
            oka = [j for j in allg if L[tune, j].mean() <= B]
            if not ok1 or not oka:
                continue
            j1 = max(ok1, key=lambda j: RR[j, tr].mean())
            ja = max(oka, key=lambda j: RR[j, tr].mean())
            diff = RR[ja, te] - RR[j1, te]
            bs = [diff[boot.integers(0, len(diff), len(diff))].mean() for _ in range(args.n_boot)]
            rows.append(
                (
                    L[test, j1].mean(),
                    L[test, ja].mean(),
                    RR[j1, te].mean(),
                    RR[ja, te].mean(),
                    diff.mean(),
                    *np.percentile(bs, [2.5, 97.5]),
                    name(ja),
                )
            )
        if len(rows) < 3:
            continue
        m = lambda i: np.mean([r[i] for r in rows])
        pr(
            f"  budget {B:>6.0f} us | us {m(0):.0f}/{m(1):.0f} | MRR {m(2):.4f}/{m(3):.4f} | diff {m(4):+.4f} "
            f"[{m(5):+.4f},{m(6):+.4f}], significant in {sum(r[5] > 0 for r in rows)}/3 | selected: {rows[0][7]}"
        )
    with open(args.report, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cand", "time", "analyze"], required=True)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report")
    ap.add_argument("--name", default="")
    ap.add_argument("--n-postings", type=int, default=2000)
    ap.add_argument("--build-threads", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--block", type=int, default=50)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    args.report = args.report or os.path.join(args.out_dir, "report.txt")
    {"cand": stage_cand, "time": stage_time, "analyze": stage_analyze}[args.stage](args)


if __name__ == "__main__":
    main()
