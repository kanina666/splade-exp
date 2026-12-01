"""Proxy-simulator comparison of per-query cut selection rules (fixed, gamma, stable, bound, budget, learned and
linear predictors, oracle). Parameters are selected on a tune split and reported on the test split; cost is compared
with the fixed-cut curve interpolated at the same recall, with a 95% bootstrap CI over test queries.

  python src/simulator/eval_cut_v2.py --synthetic
  python src/simulator/eval_cut_v2.py --docs docs.npz --queries queries.npz --lam 500 --max-cut 50
"""

import argparse
import csv

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from simulator.core import (
    FEATURE_NAMES,
    bootstrap_ratio,
    build_postings,
    coord_stats,
    fixed_interp,
    make_synthetic,
    query_features,
)


def trace_query(docs, postings, idx, val, maxw, thr, k, max_cut):
    """Step-by-step trace of one query (idx, val sorted by descending val).

    Returns arrays of length max_cut (value after m+1 terms): recall, cost, changed (whether the candidates'
    top-k changed at this step), kth (k-th candidate score), bound.
    """
    n = docs.shape[0]
    q = sp.csr_matrix((val, (np.zeros(len(idx), dtype=int), idx)), shape=(1, docs.shape[1]))
    scores = (docs @ q.T).toarray().ravel()
    exact = np.argpartition(-scores, k)[:k]

    # bound_m: upper bound on the score of a document absent from the first m lists. On traversed terms its weight
    # is <= the pruning threshold, on the rest <= the term's max weight.
    pref_thr = np.concatenate([[0.0], np.cumsum(val * thr[idx])])
    suf_max = np.concatenate([np.cumsum((val * maxw[idx])[::-1])[::-1], [0.0]])

    recall = np.zeros(max_cut)
    cost = np.zeros(max_cut)
    changed = np.zeros(max_cut, dtype=bool)
    kth = np.zeros(max_cut)
    bound = np.zeros(max_cut)

    mask = np.zeros(n, dtype=bool)
    prev_top = frozenset()
    for m in range(max_cut):
        if m < len(idx):
            mask[postings[idx[m]]] = True
        mm = min(m + 1, len(idx))
        cand = np.flatnonzero(mask)
        recall[m] = mask[exact].mean()
        cost[m] = len(cand)
        if len(cand):
            cs = scores[cand]
            if len(cand) > k:
                top_pos = np.argpartition(-cs, k - 1)[:k]
                kth[m] = cs[top_pos].min()
            else:
                top_pos = np.arange(len(cand))
                kth[m] = 0.0 if len(cand) < k else cs.min()
            top = frozenset(cand[top_pos].tolist())
        else:
            top = frozenset()
        changed[m] = top != prev_top
        prev_top = top
        bound[m] = pref_thr[mm] + suf_max[mm]
    return recall, cost, changed, kth, bound


def first_true(cond):
    """0-based index of the first True in each row; the last index if there is none."""
    has = cond.any(axis=1)
    return np.where(has, cond.argmax(axis=1), cond.shape[1] - 1)


def stop_stable(changed, s, cmin):
    """Stop at step m if top-k did not change on steps m-s+1..m and m+1 >= cmin."""
    n, t = changed.shape
    unchanged = ~changed
    run = np.zeros_like(changed, dtype=int)
    for m in range(t):
        run[:, m] = np.where(unchanged[:, m], (run[:, m - 1] if m else 0) + 1, 0)
    cond = (run >= s) & (np.arange(t)[None, :] + 1 >= cmin)
    return first_true(cond)


def stop_bound(kth, bound, factor):
    return first_true(kth >= factor * bound)


def evaluate(stop_idx, recall, cost):
    r = np.arange(len(stop_idx))
    return recall[r, stop_idx], cost[r, stop_idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--docs")
    ap.add_argument("--queries")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lam", type=int, default=200)
    ap.add_argument("--max-cut", type=int, default=30)
    ap.add_argument("--targets", type=float, nargs="+", default=[0.90, 0.95, 0.97])
    ap.add_argument("--tune-frac", type=float, default=0.5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2], help="tune/test query splits; results are averaged"
    )
    ap.add_argument(
        "--select-by",
        choices=["cost", "cost_p95"],
        default="cost",
        help="what to minimise when selecting parameters on tune: mean cost or its p95",
    )
    ap.add_argument("--verbose", action="store_true", help="print the detailed table for every seed")
    ap.add_argument("--n-docs", type=int, default=20000)
    ap.add_argument("--vocab", type=int, default=3000)
    ap.add_argument("--n-queries", type=int, default=400)
    ap.add_argument("--curves-csv", help="write all configurations (tune/test) to CSV for plotting")
    args = ap.parse_args()

    if args.synthetic:
        docs, queries = make_synthetic(args.seeds[0], args.n_docs, args.vocab, args.n_queries)
    else:
        docs, queries = sp.load_npz(args.docs).tocsr(), sp.load_npz(args.queries).tocsr()
    docs.sort_indices()
    queries.sort_indices()

    postings = build_postings(docs, args.lam)
    df, maxw, thr = coord_stats(docs, args.lam)

    n_q, t = queries.shape[0], args.max_cut
    R, C, CH, KTH, B = (np.zeros((n_q, t)) for _ in range(5))
    CH = CH.astype(bool)
    qvals, feats = [], []
    LISTLEN = np.zeros((n_q, t))  # cumulative (pruned) list length of the query's first m terms
    for qi in range(n_q):
        s, e = queries.indptr[qi], queries.indptr[qi + 1]
        idx, val = queries.indices[s:e], queries.data[s:e]
        o = np.argsort(-val)
        idx, val = idx[o], val[o]
        qvals.append(val)
        feats.append(query_features(idx, val, df, maxw, thr, docs.shape[0]))
        R[qi], C[qi], CH[qi], KTH[qi], B[qi] = trace_query(docs, postings, idx, val, maxw, thr, args.k, t)
        lens = np.array([len(postings[j]) for j in idx[:t]], dtype=float)
        LISTLEN[qi] = np.cumsum(np.pad(lens, (0, t - len(lens))))
    feats = np.array(feats)

    stats = dict(R=R, C=C, CH=CH, KTH=KTH, B=B, LISTLEN=LISTLEN, feats=feats, qvals=qvals, t=t, n_q=n_q)
    all_rows, summary = [], {}
    for i, seed in enumerate(args.seeds):
        verbose = args.verbose or len(args.seeds) == 1
        if verbose:
            print(f"\n================ seed {seed} ================")
        res, rows = run_seed(seed, args, stats, verbose=verbose, importance=(i == 0))
        all_rows += rows
        for key, val in res.items():
            summary.setdefault(key, []).append(val)

    if args.curves_csv:
        with open(args.curves_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)

    print(f"\ndocs={docs.shape[0]} queries={n_q} k={args.k} lam={args.lam} max_cut={t} seeds={args.seeds}")
    print(f"Summary over splits (parameters selected on tune by min {args.select_by}, numbers on test).")
    print("ratio  = cost / fixed-cut cost at the same recall: mean over seeds, min-max in brackets;")
    print("CI<1   = number of seeds whose 95% bootstrap upper bound of ratio is below 1;")
    print("p95r   = cost p95 / fixed-cut p95 at the same recall (interpolated), mean over seeds.\n")
    print(f"{'target':>6} | {'method':<9} {'recall':>6} {'cost':>7} {'p95':>7} {'ratio':>16} {'CI<1':>5} {'p95r':>6}")
    for target in args.targets:
        for name in METHODS:
            vals = summary.get((target, name))
            if not vals:
                continue
            if any(v is None for v in vals):
                print(f"{target:>6.2f} | {name:<9} unreachable in at least one seed")
                continue
            g = lambda k: np.array([v[k] for v in vals], dtype=float)
            r = g("ratio")
            ci_ok = int(np.sum(g("hi") < 1.0))
            print(
                f"{target:>6.2f} | {name:<9} {g('recall').mean():>6.3f} {g('cost').mean():>7.0f} "
                f"{g('p95').mean():>7.0f} {np.nanmean(r):>6.2f} ({np.nanmin(r):.2f}–{np.nanmax(r):.2f}) "
                f"{ci_ok:>2}/{len(vals):<2} {np.nanmean(g('p95r')):>6.2f}"
            )
        print()
    print("Oracle rows at target 0.97 are distorted by the discreteness of per-query recall (k=10).")


METHODS = [
    "fixed",
    "gamma",
    "stable",
    "bound",
    "budget",
    "budget_c",
    "learned",
    "linear",
    "lin_top3",
    "lin+bud",
    "oracle",
]


def run_seed(seed, args, st_, verbose, importance):
    R, C, CH, KTH, B, LISTLEN = st_["R"], st_["C"], st_["CH"], st_["KTH"], st_["B"], st_["LISTLEN"]
    feats, qvals, t, n_q = st_["feats"], st_["qvals"], st_["t"], st_["n_q"]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_q)
    n_tune = int(round(args.tune_frac * n_q))
    tune, test = np.sort(perm[:n_tune]), np.sort(perm[n_tune:])

    configs = {m: [] for m in METHODS}  # name -> [(params, stop_idx for all queries)]
    for m in range(1, t + 1):
        configs["fixed"].append((f"cut={m}", np.full(n_q, m - 1)))
    for g in np.linspace(0.05, 1.0, 96):
        ms = []
        for v in qvals:
            c = np.cumsum(v) / v.sum()
            ms.append(min(int(np.searchsorted(c, g)) + 1, t))
        configs["gamma"].append((f"gamma={g:.2f}", np.array(ms) - 1))
    for s_ in range(1, 16):
        for cmin in (1, 2, 3, 4, 6, 8):
            configs["stable"].append((f"s={s_},cmin={cmin}", stop_stable(CH, s_, cmin)))
    for f in np.round(np.geomspace(0.02, 2.0, 60), 4):
        configs["bound"].append((f"factor={f}", stop_bound(KTH, B, f)))
    # budget uses cumulative posting-list lengths from the index.
    # budget_c counts distinct candidates seen during traversal.
    b_grid = np.unique(np.round(np.geomspace(10, max(LISTLEN.max(), 20), 120)))
    budget_stop = {}
    for b in b_grid:
        budget_stop[b] = first_true(LISTLEN >= b)
        configs["budget"].append((f"B={int(b)}", budget_stop[b]))
        configs["budget_c"].append((f"B={int(b)}", first_true(C >= b)))
    for thr_q in np.linspace(0.5, 1.0, 51):
        ms = np.where((R >= thr_q - 1e-12).any(1), (R >= thr_q - 1e-12).argmax(1), t - 1)
        configs["oracle"].append((f"recall_q>={thr_q:.2f}", ms))

    # Regress the oracle cut at recall tau and shift the prediction by delta.
    # Use five-fold out-of-fold predictions on tune and refit on all of tune for test.
    def oracle_cut(tau):
        hit = R >= tau - 1e-12
        return np.where(hit.any(1), hit.argmax(1) + 1, t).astype(float)

    make_gbr = lambda: GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed
    )
    make_lin = lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))

    # Top-3 features by importance of a booster trained on tune only, at tau = 0.9.
    y09 = oracle_cut(0.9)
    gbr09 = make_gbr().fit(feats[tune], y09[tune])
    top3 = np.argsort(-gbr09.feature_importances_)[:3]

    taus = (0.7, 0.8, 0.9, 1.0)

    def add_predictor(name, make, cols):
        preds = {}
        for tau in taus:
            y = oracle_cut(tau)
            x = feats[:, cols]
            pred = np.zeros(n_q)
            for tr, va in KFold(5, shuffle=True, random_state=seed).split(tune):
                pred[tune[va]] = make().fit(x[tune[tr]], y[tune[tr]]).predict(x[tune[va]])
            pred[test] = make().fit(x[tune], y[tune]).predict(x[test])
            preds[tau] = pred
            for delta in np.arange(-3, 15.5, 0.5):
                ms = np.clip(np.round(pred + delta), 1, t).astype(int) - 1
                configs[name].append((f"tau={tau},delta={delta:+.1f}", ms))
        return preds

    all_cols = np.arange(feats.shape[1])
    add_predictor("learned", make_gbr, all_cols)
    lin_preds = add_predictor("linear", make_lin, all_cols)
    add_predictor("lin_top3", make_lin, top3)

    # lin+bud: cut from the linear model, capped where the cumulative list length reaches budget B.
    b_sub = b_grid[np.linspace(0, len(b_grid) - 1, 40).astype(int)]
    for tau in taus:
        for delta in np.arange(-3, 12.5, 0.5):
            ms_lin = np.clip(np.round(lin_preds[tau] + delta), 1, t).astype(int) - 1
            for b in b_sub:
                configs["lin+bud"].append((f"tau={tau},d={delta:+.1f},B={int(b)}", np.minimum(ms_lin, budget_stop[b])))

    fix_rec_q, fix_cost_q = R[test], C[test]
    fix_rec, fix_cost = fix_rec_q.mean(0), fix_cost_q.mean(0)
    fix_p95 = np.percentile(fix_cost_q, 95, axis=0)

    rows = []
    for name, lst in configs.items():
        for params, st in lst:
            for part, sel in (("tune", tune), ("test", test)):
                r, c = evaluate(st[sel], R[sel], C[sel])
                rows.append(
                    {
                        "seed": seed,
                        "method": name,
                        "params": params,
                        "part": part,
                        "recall": r.mean(),
                        "cost": c.mean(),
                        "cost_p95": np.percentile(c, 95),
                        "cut_mean": st[sel].mean() + 1,
                    }
                )
    by = {(r["method"], r["params"], r["part"]): r for r in rows}

    if verbose:
        print(f"queries: tune {len(tune)}, test {len(test)}")
        print(
            f"{'target':>6} | {'method':<9} {'config':<24} {'recall':>6} {'cost':>7} {'p95':>7} {'cut':>5} "
            f"{'ratio':>6}  95% CI"
        )
    results = {}
    for target in args.targets:
        for name, lst in configs.items():
            part = "test" if name == "oracle" else "tune"  # the oracle may look at test: it is a ceiling
            ok = [(p, st) for p, st in lst if by[(name, p, part)]["recall"] >= target]
            if not ok:
                results[(target, name)] = None
                if verbose:
                    print(f"{target:>6.2f} | {name:<9} unreachable")
                continue
            p, st = min(ok, key=lambda x: (by[(name, x[0], part)][args.select_by], by[(name, x[0], part)]["cost"]))
            res = by[(name, p, "test")]
            base = fixed_interp(fix_rec, fix_cost, res["recall"])
            base_p95 = fixed_interp(fix_rec, fix_p95, res["recall"])
            ratio = res["cost"] / base if np.isfinite(base) and base > 0 else np.nan
            p95r = res["cost_p95"] / base_p95 if np.isfinite(base_p95) and base_p95 > 0 else np.nan
            rq, cq = evaluate(st[test], R[test], C[test])
            lo, hi = (
                bootstrap_ratio(rq, cq, fix_rec_q, fix_cost_q, args.n_boot, rng)
                if name != "fixed"
                else (np.nan, np.nan)
            )
            results[(target, name)] = {
                "recall": res["recall"],
                "cost": res["cost"],
                "p95": res["cost_p95"],
                "ratio": ratio,
                "lo": lo,
                "hi": hi,
                "p95r": p95r,
                "params": p,
            }
            if verbose:
                ci = f"[{lo:.2f}, {hi:.2f}]" if np.isfinite(lo) else ""
                print(
                    f"{target:>6.2f} | {name:<9} {p:<24} {res['recall']:>6.3f} {res['cost']:>7.0f} "
                    f"{res['cost_p95']:>7.0f} {res['cut_mean']:>5.1f} {ratio:>6.2f}  {ci}"
                )
        if verbose:
            print()

    if importance:
        print(f"Feature importance for cut prediction (tau=0.9, seed {seed}).")
        print("perm = increase of mean cut prediction error on test when the feature is shuffled;")
        print("gbr = booster's built-in importance (share); ridge = linear coefficient on standardised features\n")
        perm_imp = permutation_importance(
            gbr09, feats[test], y09[test], scoring="neg_mean_absolute_error", n_repeats=10, random_state=seed
        )
        lin09 = make_lin().fit(feats[tune], y09[tune])
        coefs = lin09[-1].coef_
        print(f"{'feature':<16} {'perm':>14} {'gbr':>6} {'ridge':>7}")
        for j in np.argsort(-perm_imp.importances_mean)[:10]:
            print(
                f"{FEATURE_NAMES[j]:<16} {perm_imp.importances_mean[j]:>7.3f} ±{perm_imp.importances_std[j]:<5.3f} "
                f"{gbr09.feature_importances_[j]:>6.3f} {coefs[j]:>+7.2f}"
            )
        mae = lambda pr: np.abs(pr - y09[test]).mean()
        print(
            f"\nmean cut prediction error on test: booster {mae(gbr09.predict(feats[test])):.2f}, "
            f"linear {mae(lin09.predict(feats[test])):.2f}, "
            f"constant (tune median) {mae(np.median(y09[tune])):.2f}"
        )
        print("lin_top3 uses features:", ", ".join(FEATURE_NAMES[j] for j in top3))
    return results, rows


if __name__ == "__main__":
    main()
