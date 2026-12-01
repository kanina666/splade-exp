"""Static document pruning: keep the top-N terms of every document. Writes OUT/docs.npz and a queries.npz symlink,
so OUT can be passed to e2e_search.py --enc directly.

  python src/data/prune_docs.py --docs ENC/docs.npz --queries ENC/queries.npz --top 128 --out OUT_DIR
"""

import argparse
import os

import scipy.sparse as sp

from utils import prune_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--top", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out_docs = os.path.join(a.out, "docs.npz")
    if not os.path.exists(out_docs):
        d = sp.load_npz(a.docs)
        p = prune_rows(d, a.top)
        mass = p.data.sum() / d.data.sum()
        sp.save_npz(out_docs, p)
        print(
            f"top-{a.top}: terms per document {d.nnz / d.shape[0]:.0f} -> {p.nnz / p.shape[0]:.0f}, "
            f"{mass:.1%} of the weight mass kept",
            flush=True,
        )
    q = os.path.join(a.out, "queries.npz")
    if os.path.lexists(q):
        os.remove(q)
    os.symlink(os.path.abspath(a.queries), q)


if __name__ == "__main__":
    main()
