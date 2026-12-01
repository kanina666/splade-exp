"""Exact-search evaluation of query vectors against docs.npz: MRR@k on dev qrels and top-k overlap with reference."""

import os

import numpy as np
import scipy.sparse as sp

from utils import exact_top_k, load_qrels, read_jsonl, rr_at_k


class Evaluator:
    """Exact top-k over docs.npz; quality is measured against dev qrels and against the reference queries.npz."""

    def __init__(self, enc_dir, sub_dir, zip_path, k=10):
        self.k = k
        self.docs_t = sp.load_npz(os.path.join(enc_dir, "docs.npz")).tocsr().T.tocsr()
        self.q_ref = sp.load_npz(os.path.join(enc_dir, "queries.npz")).tocsr()
        self.vocab = self.q_ref.shape[1]
        self.q_texts = read_jsonl(os.path.join(sub_dir, "queries.jsonl"), "text")
        self.q_ids = read_jsonl(os.path.join(sub_dir, "queries.jsonl"), "_id")
        self.doc_ids = read_jsonl(os.path.join(sub_dir, "corpus.jsonl"), "_id")
        self.qrels = load_qrels(zip_path, "dev")
        self.ref_top = self.top_k(self.q_ref)

    def top_k(self, qmat):
        return exact_top_k(qmat, self.docs_t, self.k)

    def per_query_rr(self, tops):
        """Reciprocal rank within the top-k for every query that has qrels, in query order."""
        rr = []
        for qi, t in enumerate(tops):
            rel = self.qrels.get(self.q_ids[qi])
            if rel:
                rr.append(rr_at_k([self.doc_ids[j] for j in t], rel, len(t)))
        return rr

    def quality(self, qmat):
        tops = self.top_k(qmat)
        overlap = [len(set(t.tolist()) & set(self.ref_top[qi].tolist())) / self.k for qi, t in enumerate(tops)]
        rr = self.per_query_rr(tops)
        mrr = 0.0
        for x in rr:
            mrr += x
        return {
            "MRR@10": round(mrr / max(len(rr), 1), 4),
            "overlap@10_vs_ref": round(float(np.mean(overlap)), 4),
            "nnz_q": round(qmat.nnz / qmat.shape[0], 1),
        }
