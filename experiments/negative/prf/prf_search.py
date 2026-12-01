"""One pseudo-relevance feedback step instead of query-encoder depth (full MS MARCO, fixed document index): first
SEISMIC search with a shallow student query, expansion q_new = top_B(q + alpha * sum_i (s_i/s_1)^p * d_i_hat) over
the retrieved teacher documents, and a logistic-regression gate deciding whether to run the second search. k, p,
alpha are tuned on half of held-out train queries, the gate on the other half; dev is evaluated once at the end.

  python experiments/negative/prf/prf_search.py --docs lion_full/docs_top512.npz --sub msmarco_full --zip msmarco.zip \
      --dev-dir lion_depth_full --val-dir lion_prf/val --val-pos lion_distill/pos_rows.npy --out prf_results.json
"""

import argparse
import itertools
import json
import os
import time

import numpy as np
import scipy.sparse as sp

from seismic_utils import Searcher
from utils import entropy, fit_logreg, load_rel, paired_p, row, rr_at10


def expand(qi, qv, docs, ids, scores, k, p, alpha, B):
    """q_new = top_B(q + alpha * sum_i (s_i/s_1)^p * d_i * ||q|| / ||d_i||), computed on touched terms only.

    Documents are rescaled to the query norm so that alpha is a relative feedback weight.
    """
    k = min(k, len(ids))
    if k == 0 or scores[0] <= 0:
        return qi, qv
    qn = np.linalg.norm(qv)
    w = (np.maximum(scores[:k], 0) / scores[0]) ** p
    parts_i, parts_v = [qi.astype(np.int64)], [qv]
    for j in range(k):
        s, e = docs.indptr[ids[j]], docs.indptr[ids[j] + 1]
        dv = docs.data[s:e].astype(np.float64)
        parts_i.append(docs.indices[s:e].astype(np.int64))
        parts_v.append(dv * (alpha * w[j] * qn / max(np.linalg.norm(dv), 1e-12)))
    allv = np.concatenate(parts_v)
    terms, inv = np.unique(np.concatenate(parts_i), return_inverse=True)
    vals = np.bincount(inv, weights=allv, minlength=len(terms))
    if len(vals) > B:
        top = np.argpartition(-vals, B)[:B]
        terms, vals = terms[top], vals[top]
    o = np.argsort(terms)
    return terms[o], vals[o]


def features(qv, scores, k):
    """Gate features of the first search: s_1, s_1 - s_2, s_1 / s_k, relative gap, score entropy, query size and mass."""
    s = scores[: max(k, 2)]
    if len(s) < 2:
        s = np.pad(s, (0, 2 - len(s)))
    s1 = s[0] if s[0] > 0 else 1e-6
    return np.array(
        [
            s[0],
            s[0] - s[1],
            s[0] / max(s[-1], 1e-6),
            (s[0] - s[1]) / s1,
            entropy(s / s1 * 10),
            len(qv),
            float(np.log1p(qv.sum())),
        ]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--sub", required=True, help="full MS MARCO corpus (corpus.jsonl, dev queries.jsonl)")
    ap.add_argument("--zip", required=True)
    ap.add_argument("--dev-dir", required=True, help="queries_<variant>.npz for dev (lion_depth_full)")
    ap.add_argument("--val-dir", required=True, help="queries_<variant>.npz for held-out train queries")
    ap.add_argument("--val-pos", required=True, help="pos_rows.npy from budget_prep.py; the last n_val rows are used")
    ap.add_argument("--students", default="L0_r256,L1_r256")
    ap.add_argument("--baselines", default="L2_r256,teacher")
    ap.add_argument("--ks", default="1,3,5,10")
    ap.add_argument("--ps", default="0,1,2,4")
    ap.add_argument("--alphas", default="0.25,0.5,1,2")
    ap.add_argument("--budgets", default="64,128,256")
    ap.add_argument("--cut", type=int, default=10)
    ap.add_argument("--hf", type=float, default=1.0)
    ap.add_argument("--n-postings", type=int, default=4000)
    ap.add_argument("--build-threads", type=int, default=16)
    ap.add_argument("--n-time", type=int, default=500)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ks, ps = [int(x) for x in a.ks.split(",")], [float(x) for x in a.ps.split(",")]
    alphas, budgets = [float(x) for x in a.alphas.split(",")], [int(x) for x in a.budgets.split(",")]
    kmax = max(max(ks), 10)
    rng = np.random.default_rng(0)
    students, baselines = a.students.split(","), a.baselines.split(",")

    load = lambda d, n: sp.load_npz(os.path.join(d, f"queries_{n}.npz")).tocsr()
    dev = {n: load(a.dev_dir, n) for n in students + baselines}
    val = {n: load(a.val_dir, n) for n in students}
    n_val = next(iter(val.values())).shape[0]
    val_pos = np.load(a.val_pos)[-n_val:]
    half = n_val // 2
    dev_rel = load_rel(a.sub, a.zip)
    dev_mask = np.array([len(r) > 0 for r in dev_rel])
    val_rel = [{int(p)} if p >= 0 else set() for p in val_pos]

    docs = sp.load_npz(a.docs).tocsr()
    docs.sort_indices()
    S = Searcher(docs, a)
    results = {"config": vars(a)}

    def first(qm):
        return [S.search(*row(qm, i), kmax) for i in range(qm.shape[0])]

    def prf_rr(qm, fs, rels, idx, k, p, alpha, B, depth=10):
        out = []
        for i in idx:
            qi, qv = row(qm, i)
            ids, sc = fs[i]
            ti, tv = expand(qi, qv, docs, ids, sc, k, p, alpha, B)
            out.append(rr_at10(S.search(ti, tv, depth)[0].tolist(), rels[i]))
        return np.array(out)

    for st in students:
        print(f"\n######## {st} ########", flush=True)
        # PRF hyperparameters for each budget B use the first half of held-out training queries.
        fs_val = first(val[st])
        rr0_val = np.array([rr_at10(fs_val[i][0].tolist(), val_rel[i]) for i in range(n_val)])
        A, Bh = np.arange(half), np.arange(half, n_val)
        print(f"validation: no-PRF MRR@10 {rr0_val[A].mean():.4f} (A), {rr0_val[Bh].mean():.4f} (B)", flush=True)
        best = {}
        for B in budgets:
            grid = []
            for k, p, al in itertools.product(ks, ps, alphas):
                if k == 1 and p != ps[0]:
                    continue  # with k = 1 the weight (s_1/s_1)^p = 1, so p has no effect
                m = prf_rr(val[st], fs_val, val_rel, A, k, p, al, B).mean()
                grid.append((m, k, p, al))
            grid.sort(reverse=True)
            best[B] = grid[0]
            print(
                f"B = {B}: best on A: "
                + "; ".join(f"k={k}, p={p:g}, alpha={al:g} -> {m:.4f}" for m, k, p, al in grid[:3]),
                flush=True,
            )
        results[st] = {"val_no_prf": float(rr0_val[A].mean()), "best": {str(B): best[B] for B in budgets}}

        # Fit the gate on the second half, with RR improvement as the label.
        Bstar = max(budgets, key=lambda B: best[B][0])
        _, k, p, al = best[Bstar]
        rr1_valB = prf_rr(val[st], fs_val, val_rel, Bh, k, p, al, Bstar)
        Xv = np.array([features(row(val[st], i)[1], fs_val[i][1], k) for i in Bh])
        yv = (rr1_valB > rr0_val[Bh]).astype(float)
        gate = fit_logreg(Xv, yv)
        print(
            f"gate trained on {len(Bh)} queries (PRF better for {yv.mean():.2%}, "
            f"worse for {(rr1_valB < rr0_val[Bh]).mean():.2%})",
            flush=True,
        )

        # Use the validation settings on dev.
        fs_dev = first(dev[st])
        rr0 = np.array([rr_at10(fs_dev[i][0].tolist(), dev_rel[i]) for i in range(len(dev_rel))])
        res = {"no_prf": float(rr0[dev_mask].mean()), "prf": {}}
        print(f"dev without PRF: MRR@10 {rr0[dev_mask].mean():.4f}", flush=True)
        for B in budgets:
            _, kb, pb, alb = best[B]
            r = prf_rr(dev[st], fs_dev, dev_rel, range(len(dev_rel)), kb, pb, alb, B)
            res["prf"][str(B)] = {"k": kb, "p": pb, "alpha": alb, "MRR@10": float(r[dev_mask].mean())}
            print(f"dev PRF, B = {B} (k={kb}, p={pb:g}, alpha={alb:g}): MRR@10 {r[dev_mask].mean():.4f}", flush=True)
            if B == Bstar:
                rr1 = r
        Xd = np.array([features(row(dev[st], i)[1], fs_dev[i][1], k) for i in range(len(dev_rel))])
        pr = gate(Xd)
        curve = []
        for thr in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01]:
            use = pr >= thr
            rr = np.where(use, rr1, rr0)
            curve.append(
                {"threshold": thr, "share_second_search": float(use.mean()), "MRR@10": float(rr[dev_mask].mean())}
            )
            print(
                f"gate, threshold {thr:.2f}: second search for {use.mean():.0%} of queries, "
                f"MRR@10 {rr[dev_mask].mean():.4f}",
                flush=True,
            )
        res["gate_curve"], res["B_gate"], res["gate"] = curve, Bstar, gate
        res["rr_prf"], res["rr0"] = rr1, rr0
        results[st + "_dev"] = res

    base_rr = {}
    for b in baselines:
        r = np.array([rr_at10(S.search(*row(dev[b], i), 10)[0].tolist(), dev_rel[i]) for i in range(len(dev_rel))])
        base_rr[b] = r
        print(f"dev {b}: MRR@10 {r[dev_mask].mean():.4f}", flush=True)
        results[b] = float(r[dev_mask].mean())
    ref = baselines[0]
    for st in students:
        d = (results[st + "_dev"]["rr_prf"] - base_rr[ref])[dev_mask]
        boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
        print(
            f"{st}+PRF (B = {results[st + '_dev']['B_gate']}) vs {ref}: {d.mean():+.4f} "
            f"[{np.percentile(boot, 2.5):+.4f}; {np.percentile(boot, 97.5):+.4f}], p = {paired_p(d, rng):.3f}",
            flush=True,
        )

    # Search-only latency on one index, interleaved by query. Keep the fastest repeat.
    print("\n######## search latency (us, median over queries; query encoding NOT included) ########", flush=True)
    n_t = min(a.n_time, len(dev_rel))
    plans = [(b, None) for b in baselines]
    for st in students:
        _, k, p, al = results[st]["best"][str(results[st + "_dev"]["B_gate"])]
        plans.append((st, None))
        plans.append((st, (k, p, al, results[st + "_dev"]["B_gate"])))
    lat = {i: [] for i in range(len(plans))}
    for qi in range(n_t):
        order = list(range(len(plans)))
        sh = qi % len(order)
        for j in order[sh:] + order[:sh]:
            name, cfg = plans[j]
            qidx, qval = row(dev[name], qi)
            best_t = np.inf
            for _ in range(a.repeats):
                t = time.perf_counter_ns()
                if cfg is None:
                    S.search(qidx, qval, 10)
                else:
                    k, p, al, B = cfg
                    ids, sc = S.search(qidx, qval, k)
                    ti, tv = expand(qidx, qval, docs, ids, sc, k, p, al, B)
                    S.search(ti, tv, 10)
                best_t = min(best_t, time.perf_counter_ns() - t)
            lat[j].append(best_t / 1000.0)
    timing = []
    for j, (name, cfg) in enumerate(plans):
        L = np.array(lat[j])
        label = name if cfg is None else f"{name}+PRF(B={cfg[3]})"
        timing.append(
            {
                "variant": label,
                "median_us": round(float(np.median(L)), 1),
                "p95_us": round(float(np.percentile(L, 95)), 1),
            }
        )
        print(json.dumps(timing[-1], ensure_ascii=False), flush=True)
    results["timing"] = timing
    for st in students:  # mean latency with the gate: second search only where the gate enables it
        j1 = next(j for j, (n, c) in enumerate(plans) if n == st and c is None)
        j2 = next(j for j, (n, c) in enumerate(plans) if n == st and c is not None)
        L1, L2 = np.array(lat[j1]), np.array(lat[j2])
        Xd = np.array(
            [features(row(dev[st], i)[1], S.search(*row(dev[st], i), kmax)[1], plans[j2][1][0]) for i in range(n_t)]
        )
        pr = results[st + "_dev"]["gate"](Xd)
        for c in results[st + "_dev"]["gate_curve"]:
            use = pr >= c["threshold"]
            c["mean_us"] = round(float(np.where(use, L2, L1).mean()), 1)
            print(
                f"{st}, gate threshold {c['threshold']:.2f}: second search {c['share_second_search']:.0%}, "
                f"MRR@10 {c['MRR@10']:.4f}, mean search latency {c['mean_us']} us",
                flush=True,
            )
        results[st + "_dev"].pop("gate")
    for st in students:
        results[st + "_dev"].pop("rr_prf")
        results[st + "_dev"].pop("rr0")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=float)
    print("done", flush=True)


if __name__ == "__main__":
    main()
