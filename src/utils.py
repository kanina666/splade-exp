"""Shared helpers: BEIR-style jsonl I/O, MS MARCO qrels, ranking metrics, significance tests, timing."""

import json
import os
import time
import zipfile

import numpy as np
import scipy.sparse as sp


def read_jsonl(path, key=None, limit=None):
    """Rows of a jsonl file, or only the field `key` of each row; stops after `limit` rows if given."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out.append(r[key] if key else r)
            if limit and len(out) >= limit:
                break
    return out


def load_qrels(zip_path, split="dev"):
    """MS MARCO qrels from the BEIR zip: {query_id: set(relevant doc_id)}."""
    qrels = {}
    with zipfile.ZipFile(zip_path) as z:
        with z.open(next(n for n in z.namelist() if n.endswith(f"qrels/{split}.tsv"))) as f:
            next(f)
            for line in f:
                q, d, s = line.decode("utf-8").rstrip("\n").split("\t")
                if int(s) > 0:
                    qrels.setdefault(q, set()).add(d)
    return qrels


def load_graded_qrels(sub, zip_path=None):
    """Graded qrels {query_id: {doc_id: grade}} from SUB/qrels.tsv (BEIR layout).

    For MS MARCO subsets without qrels.tsv, the dev qrels of the subset's queries are first extracted from the zip.
    """
    path = os.path.join(sub, "qrels.tsv")
    if not os.path.exists(path):
        qids = {q["_id"] for q in read_jsonl(os.path.join(sub, "queries.jsonl"))}
        with (
            zipfile.ZipFile(zip_path) as z,
            z.open(next(n for n in z.namelist() if n.endswith("qrels/dev.tsv"))) as f,
            open(path, "w", encoding="utf-8") as out,
        ):
            for line in f:
                parts = line.decode().rstrip("\n").split("\t")
                if parts[0] in qids:
                    out.write("\t".join(parts) + "\n")
    qrels = {}
    for line in open(path, encoding="utf-8"):
        q, d, s = line.rstrip("\n").split("\t")[:3]
        if not s.lstrip("-").isdigit():
            continue
        qrels.setdefault(q, {})[d] = int(s)
    return qrels


def load_rel(sub, zip_path):
    """Dev qrels aligned with a corpus subset: rel[i] = set of corpus row numbers relevant to the i-th query."""
    q_ids = read_jsonl(os.path.join(sub, "queries.jsonl"), "_id")
    doc_ids = read_jsonl(os.path.join(sub, "corpus.jsonl"), "_id")
    pos = {d: i for i, d in enumerate(doc_ids)}
    rel = [set() for _ in q_ids]
    qi = {q: i for i, q in enumerate(q_ids)}
    with zipfile.ZipFile(zip_path) as z:
        with z.open(next(n for n in z.namelist() if n.endswith("qrels/dev.tsv"))) as f:
            next(f)
            for line in f:
                q, d, s = line.decode("utf-8").rstrip("\n").split("\t")
                if int(s) > 0 and q in qi and d in pos:
                    rel[qi[q]].add(pos[d])
    return rel


def rr_at_k(ids, rel, k=10):
    """Reciprocal rank of the first relevant id among the first k."""
    for r, d in enumerate(ids[:k]):
        if d in rel:
            return 1.0 / (r + 1)
    return 0.0


def rr_at10(ids, rel):
    return rr_at_k(ids, rel, 10)


def mrr_at10(ranked_lists, q_ids, doc_ids, qrels):
    """MRR@10 over queries with qrels; ranked_lists[i] holds corpus row numbers for query i."""
    tot, n = 0.0, 0
    for qi, ranked in enumerate(ranked_lists):
        rel = qrels.get(q_ids[qi])
        if rel:
            tot += rr_at_k([doc_ids[j] for j in ranked[:10]], rel)
            n += 1
    return round(tot / max(n, 1), 4)


def exact_top_k(qmat, docs_t, k):
    """Exact top-k corpus rows per query (best first); docs_t is the transposed CSR document matrix."""
    res = []
    for st in range(0, qmat.shape[0], 100):
        block = (qmat[st : st + 100] @ docs_t).toarray()
        for row in block:
            t = np.argpartition(-row, k)[:k]
            res.append(t[np.argsort(-row[t])])
    return res


def paired_test(d, rng, n):
    """Paired bootstrap and sign-flip permutation test for per-query differences d.

    Returns the bootstrap means (for a percentile CI) and the two-sided permutation p-value.
    """
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    perm = np.abs((rng.choice([-1.0, 1.0], size=(n, len(d))) * d).mean(1))
    p = (np.sum(perm >= abs(d.mean())) + 1) / (n + 1)
    return boot, p


def paired_p(d, rng, n=5000):
    """Sign-flip permutation p-value only (no RNG draws when all differences are zero)."""
    if np.all(d == 0):
        return 1.0
    perm = np.abs((rng.choice([-1.0, 1.0], size=(n, len(d))) * d).mean(1))
    return float((np.sum(perm >= abs(d.mean())) + 1) / (n + 1))


def entropy(s):
    z = s - s.max()
    p = np.exp(z) / np.exp(z).sum()
    return float(-(p * np.log(p + 1e-12)).sum())


def fit_logreg(X, y, l2=1e-2, iters=3000, lr=0.1):
    """L2-regularised logistic regression by gradient descent on standardised features; returns a predict function."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (pr - y) / len(y) + l2 * np.r_[w[:-1], 0]
        w -= lr * g
    return lambda X_: 1 / (1 + np.exp(-np.hstack([(X_ - mu) / sd, np.ones((len(X_), 1))]) @ w))


def row(q, i):
    """Term ids and float64 weights of row i of a CSR matrix."""
    s, e = q.indptr[i], q.indptr[i + 1]
    return q.indices[s:e], q.data[s:e].astype(np.float64)


def prune_rows(d, n):
    """Keep the n largest entries of every CSR row."""
    d = d.tocsr()
    lens = np.diff(d.indptr)
    keep = np.ones(d.nnz, dtype=bool)
    for i in np.flatnonzero(lens > n):
        s, e = d.indptr[i], d.indptr[i + 1]
        keep[s + np.argpartition(-d.data[s:e], n)[n:]] = False
    rows = np.repeat(np.arange(d.shape[0]), lens)[keep]
    return sp.csr_matrix((d.data[keep], (rows, d.indices[keep])), shape=d.shape)


def coo_rows(m, device):
    """scipy sparse matrix -> torch sparse COO tensor on `device`."""
    import torch

    m = m.tocoo()
    idx = torch.as_tensor(np.vstack([m.row, m.col]), dtype=torch.int64)
    return torch.sparse_coo_tensor(idx, torch.as_tensor(m.data, dtype=torch.float32), m.shape).to(device)


def time_fn(fn, texts, warmup=20):
    """Median and p95 latency of fn(text) in microseconds, after `warmup` calls."""
    for t in texts[:warmup]:
        fn(t)
    out = []
    for t in texts:
        t0 = time.perf_counter_ns()
        fn(t)
        out.append((time.perf_counter_ns() - t0) / 1000.0)
    return round(float(np.median(out)), 1), round(float(np.percentile(out, 95)), 1)


def encode_all(enc, texts, vocab):
    """Stack enc(text) -> (term ids, weights) for all texts into a len(texts) x vocab CSR matrix."""
    rows, cols, vals = [], [], []
    for i, t in enumerate(texts):
        c, v = enc(t)
        rows.append(np.full(len(c), i))
        cols.append(np.asarray(c))
        vals.append(np.asarray(v, dtype=np.float32))
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(texts), vocab)
    )
