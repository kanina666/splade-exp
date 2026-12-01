"""Paired significance test of MRR@10 differences between query-encoder variants (exact search, same corpus):
per-query RR@10 of enc/<variant>/queries.npz vs --base, mean difference, 95% bootstrap CI and permutation p-value.

  python src/evaluation/sig_test.py --enc msmarco_200000_lion --sub msmarco_200000 --zip msmarco.zip \
      --dir lion_distill/enc --base L2_r256 --variants L2_r256_bb L2_r256_bb_df
"""

import argparse
import json
import os

import numpy as np
import scipy.sparse as sp

from evaluation.evaluator import Evaluator
from utils import paired_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=10000)
    a = ap.parse_args()
    ev = Evaluator(a.enc, a.sub, a.zip)
    load = lambda v: sp.load_npz(os.path.join(a.dir, v, "queries.npz"))
    per_query_rr = lambda qmat: np.array(ev.per_query_rr(ev.top_k(qmat.tocsr())))
    base = per_query_rr(load(a.base))
    rng = np.random.default_rng(0)
    print(f"{a.base}: MRR@10 {base.mean():.4f} on {len(base)} queries", flush=True)
    for v in a.variants:
        if not os.path.exists(os.path.join(a.dir, v, "queries.npz")):
            print(f"{v}: no queries.npz, skipping")
            continue
        q = load(v)
        x = per_query_rr(q)
        d = x - base
        boot, p = paired_test(d, rng, a.n)
        r = {
            "variant": v,
            "MRR@10": round(float(x.mean()), 4),
            "delta": round(float(d.mean()), 4),
            "ci95": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
            "p_value": round(float(p), 4),
            "better": int((d > 0).sum()),
            "worse": int((d < 0).sum()),
            "terms": round(q.nnz / q.shape[0], 1),
        }
        print(json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
