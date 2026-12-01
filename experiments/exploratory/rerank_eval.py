"""Hypothesis (not evaluated): at equal first-stage latency, adaptive SEISMIC gives a cross-encoder reranker better
top-K candidates. Stages: cand (candidates of all configs, no timing), rerank (cross-encoder scores on GPU, cached for
the union of candidates), time (interleaved latency at k=K, idle server only), analyze (fronts and tune/test check).

  python experiments/exploratory/rerank_eval.py --stage cand --docs ENC/docs.npz --queries ENC/queries.npz --sub SUB --zip msmarco.zip --out-dir rr_if
"""

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp

from search.pareto import A_CUTS, A_EPS, A_HFS, A_MIN, CUTS, HFS, best_under, front_by_latency
from seismic_utils import build_index, make_dataset, query_components
from utils import load_rel, read_jsonl

CE = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def configs():
    c = [("base", q, h, np.nan, 0) for q in CUTS for h in HFS]
    return c + [("adapt", q, h, e, m) for q in A_CUTS for h in A_HFS for e in A_EPS for m in A_MIN]


def build(args):
    import seismic

    assert hasattr(seismic.SeismicIndex, "search_adaptive"), "the patched SEISMIC build (search_adaptive) is required"
    docs = sp.load_npz(args.docs).tocsr()
    docs.sort_indices()
    queries = sp.load_npz(args.queries).tocsr()
    queries.sort_indices()
    stype = seismic.get_seismic_string()
    ds = make_dataset(docs, False)
    index = build_index(ds, False, args.n_postings, args.build_threads)
    comps, vals = query_components(queries, stype)
    return docs, queries, index, comps, vals


def run(index, comps, vals, qi, k, cfg):
    kind, c, h, e, m = cfg
    if kind == "base":
        return index.search(str(qi), comps[qi], vals[qi], k, int(c), float(h))
    return index.search_adaptive(str(qi), comps[qi], vals[qi], k, int(c), float(h), float(e), int(m))


def stage_cand(args):
    docs, queries, index, comps, vals = build(args)
    cfgs, n_q, K = configs(), queries.shape[0], args.k
    csc = docs.tocsc()
    exact = np.zeros((n_q, K), dtype=np.int32)
    for qi in range(n_q):
        s, e = queries.indptr[qi], queries.indptr[qi + 1]
        sc = np.asarray(csc[:, queries.indices[s:e]] @ queries.data[s:e].astype(np.float64)).ravel()
        t = np.argpartition(-sc, K)[:K]
        exact[qi] = t[np.argsort(-sc[t])]
    top = np.full((len(cfgs), n_q, K), -1, dtype=np.int32)
    t0 = time.time()
    for j, cfg in enumerate(cfgs):
        for qi in range(n_q):
            res = sorted(run(index, comps, vals, qi, K, cfg), key=lambda r: -r[1])[:K]
            top[j, qi, : len(res)] = [int(r[2]) for r in res]
        if j % 50 == 49:
            print(f"  candidates: configs {j + 1}/{len(cfgs)}, {time.time() - t0:.0f} s elapsed", flush=True)
    np.savez_compressed(
        os.path.join(args.out_dir, "cand.npz"),
        top=top,
        exact=exact,
        kind=np.array([c[0] for c in cfgs]),
        params=np.array([c[1:] for c in cfgs], dtype=float),
    )
    print("candidates saved", flush=True)


def stage_rerank(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(2)
    d = np.load(os.path.join(args.out_dir, "cand.npz"))
    top, exact = d["top"], d["exact"]
    n_q = top.shape[1]
    q_texts = read_jsonl(os.path.join(args.sub, "queries.jsonl"), "text")
    need = [set(exact[q].tolist()) for q in range(n_q)]
    for q in range(n_q):
        need[q].update(np.unique(top[:, q, :]).tolist())
        need[q].discard(-1)
    all_docs = sorted(set().union(*need))
    pos = {dd: i for i, dd in enumerate(all_docs)}
    texts = [None] * len(all_docs)
    want = set(all_docs)
    with open(os.path.join(args.sub, "corpus.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in want:
                dd = json.loads(line)
                texts[pos[i]] = (dd.get("title", "") + " " + dd["text"]).strip()
    pairs = [(q, dd) for q in range(n_q) for dd in sorted(need[q])]
    print(f"query-document pairs for the cross-encoder: {len(pairs)} ({len(all_docs)} documents)", flush=True)
    tok = AutoTokenizer.from_pretrained(args.ce)
    model = AutoModelForSequenceClassification.from_pretrained(args.ce).to(args.device).eval()
    if args.device.startswith("cuda"):
        model = model.half()
    order = np.argsort([len(texts[pos[dd]]) for _, dd in pairs], kind="stable")
    scores = np.zeros(len(pairs), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for st in range(0, len(pairs), args.ce_batch):
            idx = order[st : st + args.ce_batch]
            b = tok(
                [q_texts[pairs[i][0]] for i in idx],
                [texts[pos[pairs[i][1]]] for i in idx],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(args.device)
            scores[idx] = model(**b).logits[:, 0].float().cpu().numpy()
            if (st // args.ce_batch) % 200 == 0:
                print(f"  cross-encoder: {st + len(idx)}/{len(pairs)}, {time.time() - t0:.0f} s elapsed", flush=True)
    np.savez(
        os.path.join(args.out_dir, "ce.npz"),
        q=np.array([p[0] for p in pairs], dtype=np.int32),
        d=np.array([p[1] for p in pairs], dtype=np.int32),
        s=scores,
    )
    print("cross-encoder scores saved", flush=True)


def stage_time(args):
    docs, queries, index, comps, vals = build(args)
    cfgs, n_q, K = configs(), queries.shape[0], args.k
    for qi in range(n_q):
        index.search(str(qi), comps[qi], vals[qi], K, 10, 0.9)
    L = np.zeros((n_q, len(cfgs)), dtype=np.float32)
    probe_j = next(i for i, c in enumerate(cfgs) if c[0] == "base" and c[1] == 5 and c[2] == 0.9)
    drift = []

    def probe():
        t0 = time.perf_counter_ns()
        for qi in range(n_q):
            run(index, comps, vals, qi, K, cfgs[probe_j])
        drift.append((time.perf_counter_ns() - t0) / 1000.0 / n_q)

    # Interleave configurations by query block to reduce load-drift bias.
    probe()
    blocks = [np.arange(s, min(s + args.block, n_q)) for s in range(0, n_q, args.block)]
    rng, t0 = np.random.default_rng(2026), time.time()
    for bi, qb in enumerate(blocks):
        if bi == len(blocks) // 2:
            probe()
        for j in rng.permutation(len(cfgs)):
            for qi in qb:
                best = np.inf
                for _ in range(args.repeats):
                    t1 = time.perf_counter_ns()
                    run(index, comps, vals, qi, K, cfgs[j])
                    best = min(best, time.perf_counter_ns() - t1)
                L[qi, j] = best / 1000.0
        print(f"  timing: blocks {bi + 1}/{len(blocks)}, {time.time() - t0:.0f} s elapsed", flush=True)
    probe()
    print(
        "drift control (us, start/middle/end): "
        + " / ".join(f"{x:.1f}" for x in drift)
        + f"; spread {100 * (max(drift) - min(drift)) / min(drift):.1f}%",
        flush=True,
    )
    np.savez(os.path.join(args.out_dir, "time.npz"), L=L, drift=np.array(drift))


def stage_analyze(args):
    d = np.load(os.path.join(args.out_dir, "cand.npz"))
    top, exact, kind, params = d["top"], d["exact"], d["kind"], d["params"]
    L = np.load(os.path.join(args.out_dir, "time.npz"))["L"]
    ce = np.load(os.path.join(args.out_dir, "ce.npz"))
    C, n_q, K = top.shape
    qa, da, sa = ce["q"], ce["d"], ce["s"]
    o = np.lexsort((da, qa))
    qa, da, sa = qa[o], da[o], sa[o]
    starts = np.searchsorted(qa, np.arange(n_q + 1))
    rel = load_rel(args.sub, args.zip)
    has = np.array([len(r) > 0 for r in rel])

    def rr(ids, rel_arr):
        hit = np.flatnonzero(np.isin(ids[:10], rel_arr))
        return 1.0 / (hit[0] + 1) if hit.size else 0.0

    RR2 = np.zeros((C, n_q), dtype=np.float32)  # after the cross-encoder
    REC = np.zeros((C, n_q), dtype=np.float32)  # recall@K vs the exact top-K
    ex_rr2 = np.zeros(n_q)
    for q in range(n_q):
        nd, ns = da[starts[q] : starts[q + 1]], sa[starts[q] : starts[q + 1]]
        rel_arr = np.array(sorted(rel[q]), dtype=np.int64)
        ce_sorted = lambda ids: ids[np.argsort(-ns[np.searchsorted(nd, ids)], kind="stable")]
        ex_rr2[q] = rr(ce_sorted(exact[q].astype(np.int64)), rel_arr)
        for j in range(C):
            ids = top[j, q]
            ids = ids[ids >= 0].astype(np.int64)
            RR2[j, q] = rr(ce_sorted(ids), rel_arr)
            REC[j, q] = np.isin(ids, exact[q]).sum() / K
    base, adapt = np.flatnonzero(kind == "base"), np.flatnonzero(kind == "adapt")
    lat = L.mean(0)
    mrr2, rec = RR2[:, has].mean(1), REC.mean(1)
    out = []
    pr = lambda s="": (print(s), out.append(s))
    pr(f"=== {args.name}: first stage SEISMIC top-{K} -> cross-encoder ({args.ce}) ===")
    pr(f"MRR@10 after reranking the exact top-{K}: {ex_rr2[has].mean():.4f} (ceiling for both methods)")
    pr("\n1. Best config of each method under a first-stage latency budget (all queries)")
    pr(
        f"{'budget, us':>11} | {'MRR after CE: plain':>21} {'adaptive':>10} {'diff':>8} | "
        f"{'recall@K: plain':>18} {'adaptive':>10}"
    )
    fb_m, fa_m = front_by_latency(lat[base], mrr2[base]), front_by_latency(lat[adapt], mrr2[adapt])
    fb_r, fa_r = front_by_latency(lat[base], rec[base]), front_by_latency(lat[adapt], rec[adapt])
    budgets = np.unique(np.round(np.geomspace(max(fb_r[0].min(), fa_r[0].min()) * 1.05, lat[base].max(), 9)))
    for B in budgets:
        mb, ma = best_under(*fb_m, B), best_under(*fa_m, B)
        pr(
            f"{B:>11.0f} | {mb:>21.4f} {ma:>10.4f} {ma - mb:>+8.4f} | "
            f"{best_under(*fb_r, B):>18.4f} {best_under(*fa_r, B):>10.4f}"
        )
    pr("\n2. Fair check: config per budget selected on tune by MRR after CE, numbers on test (3 seeds),")
    pr("   difference adapt - base with a paired 95% bootstrap over test queries")
    pr(
        f"{'budget':>7} | {'us b/a':>11} | {'MRR after CE b/a':>17} {'adapt-base [CI]':>24} {'sig.':>5} | {'recall@K b/a':>13}"
    )
    boot = np.random.default_rng(7)
    for B in budgets:
        rows = []
        for seed in (0, 1, 2):
            perm = np.random.default_rng(seed).permutation(n_q)
            tune, test = np.sort(perm[: n_q // 2]), np.sort(perm[n_q // 2 :])
            tr, te = tune[has[tune]], test[has[test]]
            pick = {}
            for lab, cols in (("b", base), ("a", adapt)):
                ok = [j for j in cols if L[tune, j].mean() <= B]
                pick[lab] = max(ok, key=lambda j: RR2[j, tr].mean()) if ok else None
            if None in pick.values():
                continue
            diff = RR2[pick["a"], te] - RR2[pick["b"], te]
            bs = [diff[boot.integers(0, len(diff), len(diff))].mean() for _ in range(args.n_boot)]
            rows.append(
                (
                    L[test, pick["b"]].mean(),
                    L[test, pick["a"]].mean(),
                    RR2[pick["b"], te].mean(),
                    RR2[pick["a"], te].mean(),
                    diff.mean(),
                    *np.percentile(bs, [2.5, 97.5]),
                    REC[pick["b"], test].mean(),
                    REC[pick["a"], test].mean(),
                )
            )
        if len(rows) < 3:
            continue
        r = np.mean(rows, axis=0)
        sig = sum(x[5] > 0 for x in rows)
        pr(
            f"{B:>7.0f} | {r[0]:>5.0f}/{r[1]:<5.0f} | {r[2]:.4f}/{r[3]:.4f} {r[4]:>+8.4f} [{r[5]:+.4f},{r[6]:+.4f}] "
            f"{sig:>2}/3 | {r[7]:.3f}/{r[8]:.3f}"
        )
    pr("   sig.: seeds where the lower CI bound is > 0 (adaptive significantly better at the same budget).")
    with open(args.report, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cand", "rerank", "time", "analyze"], required=True)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--name", default="")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--n-postings", type=int, default=2000)
    ap.add_argument("--build-threads", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--block", type=int, default=50)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--ce", default=CE)
    ap.add_argument("--ce-batch", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    args.report = args.report or os.path.join(args.out_dir, "report.txt")
    {"cand": stage_cand, "rerank": stage_rerank, "time": stage_time, "analyze": stage_analyze}[args.stage](args)


if __name__ == "__main__":
    main()
