"""Full-corpus training candidates for the implicit layer: teacher top-32 in a SEISMIC index over full MS MARCO
(top-512 documents) for the 100k train queries of `lion_distill.py --stage prep`, plus the corpus row of each
query's labelled positive passage. Writes cand_full.npy [N, 32] and pos_rows.npy [N] to --out (env311, CPU, ~150 GB RAM).

  python experiments/negative/implicit_budget/budget_prep.py --docs lion_full/docs_top512.npz --sub msmarco_full \
      --msmarco-200k msmarco_200000 --zip msmarco.zip --out lion_distill
"""

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp

from seismic_utils import build_index, is_large_vocab, make_dataset
from train_queries import train_qids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--sub", required=True, help="full corpus (corpus.jsonl in the same order as the rows of --docs)")
    ap.add_argument("--msmarco-200k", required=True, help="200k subset, only to exclude its dev queries")
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--n-postings", type=int, default=4000)
    ap.add_argument("--build-threads", type=int, default=16)
    a = ap.parse_args()
    import seismic

    qids, pos = train_qids(a.msmarco_200k, a.zip, a.n)
    tq = sp.load_npz(os.path.join(a.out, "teacher_q.npz")).tocsr()
    tq.sort_indices()
    assert tq.shape[0] == len(qids), f"teacher_q.npz: {tq.shape[0]} queries, expected {len(qids)}"
    row = {}
    with open(os.path.join(a.sub, "corpus.jsonl"), encoding="utf-8") as f:
        for i, l in enumerate(f):
            row[json.loads(l)["_id"]] = i
    pos_rows = np.array([row.get(pos[q], -1) for q in qids], dtype=np.int64)
    print(f"positive passages found in the corpus: {(pos_rows >= 0).mean():.4f}", flush=True)
    del row

    docs = sp.load_npz(a.docs).tocsr()
    docs.sort_indices()
    lv = is_large_vocab(docs.shape[1])
    ds = make_dataset(docs, lv)
    del docs
    t0 = time.time()
    index = build_index(ds, lv, a.n_postings, a.build_threads)
    print(f"index built in {(time.time() - t0) / 60:.1f} min", flush=True)
    stype = seismic.get_seismic_string()
    cand = np.full((len(qids), a.topk), -1, dtype=np.int64)
    t0 = time.time()
    for i in range(len(qids)):
        s, e = tq.indptr[i], tq.indptr[i + 1]
        res = index.search(
            str(i),
            np.array([str(j) for j in tq.indices[s:e]], dtype=stype),
            tq.data[s:e].astype(np.float32),
            a.topk,
            20,
            1.0,
        )
        ids = [int(r[2]) for r in res]
        cand[i, : len(ids)] = ids
        if (i + 1) % 20000 == 0:
            print(f"queries {i + 1}/{len(qids)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    miss = cand < 0
    if miss.any():  # pad missing candidates with the first one found
        cand[miss] = np.repeat(cand[:, :1], a.topk, 1)[miss]
    hit = np.mean([pos_rows[i] in set(cand[i].tolist()) for i in range(len(qids))])
    print(f"positive passage in the teacher's top-{a.topk}: {hit:.3f}", flush=True)
    np.save(os.path.join(a.out, "cand_full.npy"), cand)
    np.save(os.path.join(a.out, "pos_rows.npy"), pos_rows)
    print("done", flush=True)


if __name__ == "__main__":
    main()
