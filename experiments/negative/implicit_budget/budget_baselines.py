"""Training-free quality-vs-terms baselines from the base student's queries (queries_<src>.npz): top-k pruning
(topk<k>) and the untrained budget projection (proj<b>). Trained implicit-layer variants should be compared with
these at equal query length.

  python experiments/negative/implicit_budget/budget_baselines.py --dir lion_budget_full --src L2_r256 --topk 32,64,128,192 --beta 0.5,0.6,0.7,0.8,0.9
"""

import argparse
import os

import numpy as np
import scipy.sparse as sp

from budget_proj import project_csr
from utils import prune_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--src", default="L2_r256")
    ap.add_argument("--topk", default="32,64,128,192")
    ap.add_argument("--beta", default="0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--cost-file", help="per-term cost (as used by the trained layer); 1 by default")
    a = ap.parse_args()
    q = sp.load_npz(os.path.join(a.dir, f"queries_{a.src}.npz")).tocsr()
    c = np.load(a.cost_file) if a.cost_file else None
    out = []
    for k in [int(x) for x in a.topk.split(",") if x]:
        out.append((f"{a.src}_topk{k}", prune_rows(q, k)))
    for b in [x for x in a.beta.split(",") if x]:
        out.append((f"{a.src}_proj{b.replace('0.', '')}", project_csr(q, float(b), c)))
    for name, m in out:
        sp.save_npz(os.path.join(a.dir, f"queries_{name}.npz"), m.tocsr())
        print(f"{name}: {m.nnz / m.shape[0]:.1f} terms", flush=True)
    print(",".join(n for n, _ in out))


if __name__ == "__main__":
    main()
