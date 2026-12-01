"""Thin wrappers over pyseismic-lsr: build an index from a CSR matrix, convert queries, single-query search."""

import time

import numpy as np


def is_large_vocab(dim):
    """Vocabularies above 65,535 terms (e.g. Llama, 128k) need the *LV classes with u32 components."""
    return dim > 65535


def make_dataset(docs, lv):
    import seismic

    ds = (seismic.SeismicDatasetLV if lv else seismic.SeismicDataset)(dim=docs.shape[1])
    ds.add_documents_by_id(
        [str(i) for i in range(docs.shape[0])],
        docs.indices.astype(np.int64),
        docs.data.astype(np.float32),
        docs.indptr.astype(np.int64),
    )
    return ds


def build_index(ds, lv, n_postings, num_threads):
    import seismic

    return (seismic.SeismicIndexLV if lv else seismic.SeismicIndex).build_from_dataset(
        ds, n_postings=n_postings, num_threads=num_threads
    )


def query_components(q, stype):
    """Per-row term ids (as SEISMIC component strings) and float32 weights of a CSR query matrix."""
    comps = [
        np.array([str(i) for i in q.indices[q.indptr[j] : q.indptr[j + 1]]], dtype=stype) for j in range(q.shape[0])
    ]
    vals = [q.data[q.indptr[j] : q.indptr[j + 1]].astype(np.float32) for j in range(q.shape[0])]
    return comps, vals


class Searcher:
    """SEISMIC index over `docs` with fixed query_cut / heap_factor (a.cut, a.hf)."""

    def __init__(self, docs, a):
        import seismic

        self.seismic = seismic
        self.stype = seismic.get_seismic_string()
        self.docs = docs
        lv = is_large_vocab(docs.shape[1])
        ds = make_dataset(docs, lv)
        t0 = time.time()
        self.index = build_index(ds, lv, a.n_postings, a.build_threads)
        del ds
        print(f"index built in {(time.time() - t0) / 60:.1f} min", flush=True)
        self.cut, self.hf = a.cut, a.hf

    def search(self, idx, val, k):
        """idx, val: query term ids and weights; returns doc row numbers and scores, best first."""
        res = self.index.search(
            "q", np.array([str(j) for j in idx], dtype=self.stype), val.astype(np.float32), k, self.cut, self.hf
        )
        return np.array([int(r[2]) for r in res], dtype=np.int64), np.array(
            [float(r[1]) for r in res], dtype=np.float64
        )
