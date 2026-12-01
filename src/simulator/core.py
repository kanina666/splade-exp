"""Proxy simulator of learned-sparse retrieval with statically pruned posting lists (no SEISMIC blocks/summaries).

Shared by the eval_* scripts: synthetic data, pruned postings, per-term statistics, query features, impact-ordered
traversal traces and the bootstrap comparison against a fixed-cut baseline at equal recall.
"""

import numpy as np
import scipy.sparse as sp


def make_synthetic(seed: int, n_docs: int, vocab: int, n_queries: int):
    """Heavy-tailed synthetic docs and two kinds of queries (concentrated / flat). For code checks only."""
    rng = np.random.default_rng(seed)
    pop = 1.0 / (np.arange(vocab) + 1.0) ** 0.9
    pop /= pop.sum()

    rows, cols, vals = [], [], []
    doc_terms = []
    for i in range(n_docs):
        terms = rng.choice(vocab, size=int(rng.integers(40, 90)), replace=False, p=pop)
        doc_terms.append(terms)
        rows.append(np.full(len(terms), i))
        cols.append(terms)
        vals.append(rng.lognormal(0.0, 1.0, size=len(terms)))
    docs = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_docs, vocab))

    rows, cols, vals = [], [], []
    for i in range(n_queries):
        base = doc_terms[rng.integers(n_docs)]
        keep = base[rng.random(len(base)) < 0.6]
        noise = rng.choice(vocab, size=5, replace=False, p=pop)
        terms = np.unique(np.concatenate([keep, noise]))
        sigma = 1.6 if i % 2 == 0 else 0.2  # concentrated / flat query
        rows.append(np.full(len(terms), i))
        cols.append(terms)
        vals.append(rng.lognormal(0.0, sigma, size=len(terms)))
    queries = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_queries, vocab)
    )
    return docs, queries


def build_postings(docs: sp.csr_matrix, lam: int):
    """Per term: ids of its top-lam documents by weight."""
    csc = docs.tocsc()
    postings = []
    for j in range(csc.shape[1]):
        s, e = csc.indptr[j], csc.indptr[j + 1]
        ids, w = csc.indices[s:e], csc.data[s:e]
        if len(ids) > lam:
            ids = ids[np.argpartition(-w, lam)[:lam]]
        postings.append(ids)
    return postings


def gamma_cut(values, gamma: float, cmin: int = 1, cmax: int | None = None) -> int:
    """Smallest m such that the top-m query weights carry a share gamma of the L1 mass, clipped to [cmin, cmax]."""
    v = np.sort(np.asarray(values, dtype=np.float64))[::-1]
    c = np.cumsum(v) / v.sum()
    m = int(np.searchsorted(c, gamma, side="left")) + 1
    hi = len(v) if cmax is None else min(cmax, len(v))
    return max(cmin, min(m, hi))


def coord_stats(docs: sp.csr_matrix, lam: int):
    """Per term: df (full list length), max weight, pruning threshold (weight of the lam-th entry; 0 if df <= lam)."""
    csc = docs.tocsc()
    v = csc.shape[1]
    df = np.diff(csc.indptr)
    maxw = np.zeros(v)
    thr = np.zeros(v)
    for j in range(v):
        w = csc.data[csc.indptr[j] : csc.indptr[j + 1]]
        if len(w):
            maxw[j] = w.max()
            if len(w) > lam:
                thr[j] = np.partition(w, len(w) - lam)[len(w) - lam]
    return df, maxw, thr


FEATURE_NAMES = (
    ["nnz", "w1", "w1/w2", "entropy", "mass_top3", "mass_top5", "l1"]
    + [f"logdf_t{i}" for i in range(1, 6)]  # log(df/N) of the i-th heaviest query term
    + [f"maxcontrib_t{i}" for i in range(1, 6)]  # q_i * max corpus weight of the term
    + [f"thrcontrib_t{i}" for i in range(1, 6)]  # q_i * weight at the list's pruning threshold
)


def query_features(idx, val, df, maxw, thr, n_docs):
    v = np.asarray(val, dtype=np.float64)
    p = v / v.sum()
    cs = np.cumsum(v) / v.sum()
    top = idx[:5]
    pad = lambda a: np.pad(a, (0, 5 - len(a)), constant_values=0.0)
    return np.concatenate(
        [
            [
                len(v),
                v[0],
                v[0] / v[1] if len(v) > 1 else 1.0,
                -(p * np.log(p)).sum(),
                cs[min(2, len(v) - 1)],
                cs[min(4, len(v) - 1)],
                v.sum(),
            ],
            pad(np.log1p(df[top]) - np.log(n_docs)),
            pad(maxw[top] * v[:5]),
            pad(thr[top] * v[:5]),
        ]
    )


def fixed_interp(fix_rec, fix_cost, target):
    """Cost of the fixed-cut curve at mean recall `target` (linear interpolation); nan outside its range."""
    if target < fix_rec[0] or target > fix_rec[-1]:
        return np.nan
    # The curve is non-decreasing in recall; drop repeats so that np.interp is well defined.
    keep = np.concatenate([[True], np.diff(fix_rec) > 1e-12])
    return float(np.interp(target, fix_rec[keep], fix_cost[keep]))


def bootstrap_ratio(rec_q, cost_q, fix_rec_q, fix_cost_q, n_boot, rng):
    """95% bootstrap interval (over queries) of cost_method / cost_fixed interpolated at the same recall."""
    n = len(rec_q)
    out = []
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        fr, fc = fix_rec_q[s].mean(0), fix_cost_q[s].mean(0)
        base = fixed_interp(fr, fc, rec_q[s].mean())
        if np.isfinite(base) and base > 0:
            out.append(cost_q[s].mean() / base)
    if len(out) < n_boot // 2:
        return np.nan, np.nan
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


class QueryTrace:
    """Everything needed to evaluate cost and recall of one query at any depth N (postings) or cut (terms)."""

    # kth, top1, bound are recorded at the checkpoints CK (signals available during search)
    __slots__ = ("imp", "first_sorted", "fp_top", "rmin_sorted", "rmin_top", "T", "n_terms", "kth", "top1", "bound")

    def cost_N(self, n):
        return np.searchsorted(self.first_sorted, n, side="left")

    def recall_N(self, n, k):
        return np.searchsorted(self.fp_top, n, side="left") / k

    def cost_cut(self, m):
        return np.searchsorted(self.rmin_sorted, m, side="left")

    def recall_cut(self, m, k):
        return np.searchsorted(self.rmin_top, m, side="left") / k


def build_trace(docs_csc, lists, idx, val, k, max_terms=None, ck=None, maxw=None, thr=None):
    """Impact-ordered traversal trace of one query.

    idx, val: ALL query terms by descending weight; exact top-k uses the full query, the search only the first
    max_terms. At checkpoints ck the k-th and best candidate scores and an upper bound on the score of a document
    not yet seen are recorded (requires maxw and thr from coord_stats).
    """
    scores = np.asarray(docs_csc[:, idx] @ val).ravel()
    exact = np.argpartition(-scores, k)[:k]
    idx_all, val_all = idx, val
    if max_terms is not None:
        idx, val = idx[:max_terms], val[:max_terms]
    ids, imps, ranks = [], [], []
    for r, (j, q) in enumerate(zip(idx, val)):
        pid, pw = lists[j]
        ids.append(pid)
        imps.append(q * pw)
        ranks.append(np.full(len(pid), r, dtype=np.int32))
    ids, imps, ranks = np.concatenate(ids), np.concatenate(imps), np.concatenate(ranks)

    order = np.argsort(-imps, kind="stable")
    pos = np.empty(len(order), dtype=np.int64)
    pos[order] = np.arange(len(order))
    uniq, inv = np.unique(ids, return_inverse=True)
    first = np.full(len(uniq), np.iinfo(np.int64).max)
    np.minimum.at(first, inv, pos)
    rmin = np.full(len(uniq), np.iinfo(np.int32).max, dtype=np.int64)
    np.minimum.at(rmin, inv, ranks)

    p = np.searchsorted(uniq, exact)
    p = np.clip(p, 0, len(uniq) - 1)
    hit = uniq[p] == exact
    inf = np.iinfo(np.int64).max
    t = QueryTrace()
    t.imp = imps[order].astype(np.float32)
    t.first_sorted = np.sort(first)
    t.fp_top = np.sort(np.where(hit, first[p], inf))
    t.rmin_sorted = np.sort(rmin)
    t.rmin_top = np.sort(np.where(hit, rmin[p], inf))
    t.T = len(order)
    t.n_terms = len(idx)
    if ck is not None:
        ordf = np.argsort(first, kind="stable")
        s_ord = scores[uniq][ordf]  # exact candidate scores in order of first appearance
        cummax = np.maximum.accumulate(s_ord)
        imp_sorted = imps[order]
        n_at = np.minimum(ck, t.T)
        cnt = np.searchsorted(t.first_sorted, n_at, side="left")
        t.kth = np.zeros(len(ck))
        t.top1 = np.zeros(len(ck))
        for i, c in enumerate(cnt):
            if c >= k:
                t.kth[i] = np.partition(s_ord[:c], c - k)[c - k]
            if c > 0:
                t.top1[i] = cummax[c - 1]
        # A document unseen after N postings contributes, per searched term, at most the next impact in traversal
        # order (and at most q * maxw), or at most q * pruning threshold if it is not in the pruned list;
        # terms outside the search contribute at most q * maxw.
        q_max = val * maxw[idx]
        q_thr = val * thr[idx]
        extra = float(np.sum(val_all[len(idx) :] * maxw[idx_all[len(idx) :]]))
        nxt = np.where(n_at < t.T, imp_sorted[np.minimum(n_at, t.T - 1)], 0.0)
        t.bound = np.array([np.maximum(np.minimum(x, q_max), q_thr).sum() for x in nxt]) + extra
    return t


def weighted_lists(docs_csc, cols, lam):
    """Top-lam (doc ids, float64 weights) posting lists of the given terms."""
    lists = {}
    for j in cols:
        s, e = docs_csc.indptr[j], docs_csc.indptr[j + 1]
        pid, pw = docs_csc.indices[s:e], docs_csc.data[s:e]
        if len(pid) > lam:
            keep = np.argpartition(-pw, lam)[:lam]
            pid, pw = pid[keep], pw[keep]
        lists[j] = (pid, pw.astype(np.float64))
    return lists


def oracle_min(sorted_pos, tau, k, cap):
    """Smallest knob value (N or cut) at which the query's recall reaches tau."""
    need = int(np.ceil(tau * k - 1e-9))
    if need == 0:
        return 1
    v = sorted_pos[need - 1]
    return cap if v == np.iinfo(np.int64).max else int(v) + 1
