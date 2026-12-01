"""Is there anything to save with adaptive encoder depth? On full MS MARCO, SEISMIC results for L0/L1/L2_r256 and the
teacher give an oracle upper bound (shallowest depth with RR@10 not worse than L2), L1-L2 agreement, and a realistic
"L1 or L2" logistic gate trained on held-out train queries (dev evaluated once): share sent to L2 -> MRR@10.

  python experiments/negative/adaptive_depth/depth_oracle.py --docs lion_full/docs_top512.npz --sub msmarco_full --zip msmarco.zip \
      --dev-dir lion_depth_full --val-dir lion_prf/val --val-pos lion_distill/pos_rows.npy --out depth_oracle.json
"""

import argparse
import json
import os

import numpy as np
import scipy.sparse as sp

from seismic_utils import Searcher
from utils import entropy, fit_logreg, load_rel, paired_p, row, rr_at10


def gate_features(qv, scores):
    s = scores[:10] if len(scores) else np.zeros(1)
    s = np.pad(s, (0, max(0, 10 - len(s))))
    s1 = s[0] if s[0] > 0 else 1e-6
    w = np.sort(qv)[::-1]
    return np.array(
        [
            s[0],
            s[0] - s[1],
            (s[0] - s[1]) / s1,
            s[0] / max(s[9], 1e-6),
            entropy(s / s1 * 10),
            len(qv),
            float(np.log1p(qv.sum())),
            w[:10].sum() / max(qv.sum(), 1e-6),
            w[0],
        ]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--dev-dir", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--val-pos", required=True)
    ap.add_argument("--cut", type=int, default=10)
    ap.add_argument("--hf", type=float, default=1.0)
    ap.add_argument("--n-postings", type=int, default=4000)
    ap.add_argument("--build-threads", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    load = lambda d, n: sp.load_npz(os.path.join(d, f"queries_{n}.npz")).tocsr()
    names = ["L0_r256", "L1_r256", "L2_r256", "teacher"]
    dev = {n: load(a.dev_dir, n) for n in names}
    val = {n: load(a.val_dir, n) for n in ["L1_r256", "L2_r256"]}
    n_val = val["L1_r256"].shape[0]
    val_rel = [{int(p)} if p >= 0 else set() for p in np.load(a.val_pos)[-n_val:]]

    dev_rel = load_rel(a.sub, a.zip)
    mask = np.array([len(r) > 0 for r in dev_rel])

    docs = sp.load_npz(a.docs).tocsr()
    docs.sort_indices()
    S = Searcher(docs, a)
    del docs

    def run(qm, rels):
        out = [S.search(*row(qm, i), 10) for i in range(qm.shape[0])]
        rr = np.array([rr_at10(o[0].tolist(), rels[i]) for i, o in enumerate(out)])
        return out, rr

    res, rr, top = {}, {}, {}
    for n in names:
        top[n], rr[n] = run(dev[n], dev_rel)
        res[n] = float(rr[n][mask].mean())
        print(f"{n}: MRR@10 {res[n]:.4f}", flush=True)

    same_top = np.array(
        [set(top["L1_r256"][i][0].tolist()) == set(top["L2_r256"][i][0].tolist()) for i in range(len(dev_rel))]
    )
    jac = np.array(
        [len(set(top["L1_r256"][i][0].tolist()) & set(top["L2_r256"][i][0].tolist())) / 10 for i in range(len(dev_rel))]
    )
    d12 = rr["L2_r256"] - rr["L1_r256"]
    print(
        f"\nL1 vs L2: same top-10 set for {same_top.mean():.1%} of queries, mean top-10 overlap {jac.mean():.2f}; "
        f"equal RR@10 for {(d12[mask] == 0).mean():.1%}, L2 better for {(d12[mask] > 0).mean():.1%}, "
        f"L1 better for {(d12[mask] < 0).mean():.1%}",
        flush=True,
    )
    res["agreement"] = {
        "same_top10": float(same_top.mean()),
        "jaccard_top10": float(jac.mean()),
        "rr_equal": float((d12[mask] == 0).mean()),
        "l2_better": float((d12[mask] > 0).mean()),
        "l1_better": float((d12[mask] < 0).mean()),
    }

    for depths in (["L1_r256", "L2_r256"], ["L0_r256", "L1_r256", "L2_r256"]):
        best = np.max([rr[d] for d in depths], axis=0)
        pick = np.array([next(j for j, d in enumerate(depths) if rr[d][i] >= best[i]) for i in range(len(dev_rel))])
        share = {d: float((pick[mask] == j).mean()) for j, d in enumerate(depths)}
        # Oracle depth: the shallowest encoder with RR >= RR(L2).
        pick2 = np.array(
            [next(j for j, d in enumerate(depths) if rr[d][i] >= rr["L2_r256"][i]) for i in range(len(dev_rel))]
        )
        share2 = {d: float((pick2[mask] == j).mean()) for j, d in enumerate(depths)}
        key = "+".join(d.split("_")[0] for d in depths)
        res[f"oracle_{key}"] = {
            "MRR_best": float(best[mask].mean()),
            "share_best": share,
            "share_not_worse_than_L2": share2,
        }
        print(
            f"oracle {key}: best-of-depths MRR@10 {best[mask].mean():.4f}, shares {share}; "
            f"not worse than L2 (MRR = {rr['L2_r256'][mask].mean():.4f}): shares {share2}",
            flush=True,
        )

    # Fit the L1-to-L2 gate on held-out training queries.
    tv1, rv1 = run(val["L1_r256"], val_rel)
    _, rv2 = run(val["L2_r256"], val_rel)
    Xv = np.array([gate_features(row(val["L1_r256"], i)[1], tv1[i][1]) for i in range(n_val)])
    yv = (rv2 > rv1).astype(float)
    print(
        f"\nvalidation: L1 {rv1.mean():.4f}, L2 {rv2.mean():.4f}; L2 better for {yv.mean():.1%}, "
        f"worse for {(rv2 < rv1).mean():.1%}",
        flush=True,
    )
    gate = fit_logreg(Xv, yv)
    Xd = np.array([gate_features(row(dev["L1_r256"], i)[1], top["L1_r256"][i][1]) for i in range(len(dev_rel))])
    pr = gate(Xd)
    curve = []
    for share in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        k = int(round(share * len(pr)))  # the k queries with the highest P(L2 better) go to L2
        use = np.zeros(len(pr), bool)
        if k:
            use[np.argsort(-pr)[:k]] = True
        r = np.where(use, rr["L2_r256"], rr["L1_r256"])
        rand = np.zeros(len(pr), bool)
        rand[rng.permutation(len(pr))[:k]] = True
        r_rand = np.where(rand, rr["L2_r256"], rr["L1_r256"])
        curve.append(
            {
                "share_L2": share,
                "MRR@10": float(r[mask].mean()),
                "MRR@10_random": float(r_rand[mask].mean()),
                "p_vs_L2": paired_p((r - rr["L2_r256"])[mask], rng),
            }
        )
        print(
            f"gate: {share:.0%} of queries to L2 -> MRR@10 {r[mask].mean():.4f} "
            f"(random choice {r_rand[mask].mean():.4f}), vs L2 p = {curve[-1]['p_vs_L2']:.3f}",
            flush=True,
        )
    res["gate_curve"] = curve
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
