"""Fine-tune the student's low-rank head through an implicit sparse layer directly on 1 - reciprocal rank of a
target document, using blackbox (Vlastelica et al. 2020) or perturbed (Berthet et al. 2020) rank gradients.
Stages: pos (encode the labelled train passages, for --target qrels) and train (writes compact_<tag>.pt/.json).

  python experiments/negative/implicit_budget/lion_implicit.py --stage train --init compact_L2_r256 --tag L2_r256_rr \
      --enc ENC --sub SUB --zip ZIP --out OUT
"""

import argparse
import json
import os
import time
import zipfile

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from train_queries import train_qids


def ranks_desc(s):
    """Ranks by descending score, 1 = best. s: [B, P]."""
    order = torch.argsort(s, dim=1, descending=True)
    r = torch.empty_like(order)
    r.scatter_(1, order, torch.arange(1, s.shape[1] + 1, device=s.device).expand_as(order))
    return r.float()


class BlackboxRank(torch.autograd.Function):
    """Rank with the blackbox gradient: dL/ds = -(rank(s) - rank(s + lambda * dL/dr)) / lambda."""

    @staticmethod
    def forward(ctx, s, lam):
        r = ranks_desc(s)
        ctx.save_for_backward(s, r)
        ctx.lam = lam
        return r

    @staticmethod
    def backward(ctx, g):
        # The perturbation is scaled to the per-query score spread (as in Rolinek et al.); otherwise at deep ranks
        # dL/dr ~ 1/r^2 is too small to change any rank and the gradient is zero.
        s, r = ctx.saved_tensors
        gmax = g.abs().amax(1, keepdim=True).clamp_min(1e-12)
        lam = ctx.lam * s.std(1, keepdim=True).clamp_min(1e-6)
        r_lam = ranks_desc(s + lam * g / gmax)
        return -(r - r_lam) / lam * gmax, None


def rr_loss_blackbox(scores, pos, lam):
    r = BlackboxRank.apply(scores, lam)
    rp = r.gather(1, pos[:, None]).squeeze(1)
    return (1.0 - 1.0 / rp).mean(), rp


def rr_loss_perturbed(scores, pos, sigma, n):
    """E_Z[L(rank(s + sigma Z))] with the Monte-Carlo gradient E_Z[L * Z] / sigma (no pass through rank)."""
    B, P = scores.shape
    Z = torch.randn(n, B, P, device=scores.device)
    with torch.no_grad():
        rp = torch.stack(
            [ranks_desc(scores.detach() + sigma * Z[k]).gather(1, pos[:, None]).squeeze(1) for k in range(n)]
        )
        Lk = 1.0 - 1.0 / rp  # [n, B]
        grad = (Lk[:, :, None] * Z).mean(0) / sigma  # [B, P]
        grad = grad - grad.mean(1, keepdim=True)  # variance reduction; a constant shift does not change ranks
    surrogate = (scores * grad).sum(1).mean()
    value = Lk.mean().detach()
    return surrogate - surrogate.detach() + value, rp.mean(0)


def sparse_projection(u, tau, c):
    """argmin_{w >= 0} 1/2 ||w - u||^2 + tau c^T w = ReLU(u - tau c) (closed-form proximal step)."""
    return F.relu(u - tau * c)


def stage_pos(a):
    from models.lion import Enc, encode_by_budget

    qids, pos = train_qids(a.sub, a.zip, a.n)
    need = {pos[q] for q in qids}
    texts = {}
    with zipfile.ZipFile(a.zip) as z:
        with z.open(next(n for n in z.namelist() if n.endswith("corpus.jsonl"))) as f:
            for l in f:
                d = json.loads(l)
                if d["_id"] in need:
                    texts[d["_id"]] = (d.get("title", "") + " " + d["text"]).strip()
    m = Enc(a.backend, a.repo, a.model).to("cuda").eval()
    m.m.to(torch.bfloat16)
    m.side = "doc"

    class Side:
        def encode(self, input_ids, attention_mask):
            return m.encode(input_ids, attention_mask)

    with torch.no_grad():
        P = encode_by_budget(Side(), m.tok, [texts[pos[q]] for q in qids], 192, 4096, "cuda", log_every=200)
    sp.save_npz(os.path.join(a.out, "pos_docs.npz"), P)
    print(f"positive passages: {P.shape[0]}, {P.nnz / P.shape[0]:.0f} terms", flush=True)


def doc_cost(docs, kind):
    if kind == "uniform":
        return None
    df = np.bincount(docs.indices, minlength=docs.shape[1]).astype(np.float32)
    c = df / max(df.mean(), 1.0)
    return torch.as_tensor(c)


def stage_train(a):
    from budget_proj import project_torch
    from models.compact import build, head_module
    from models.lion import load_prep
    from utils import coo_rows

    texts, tq, cand, docs = load_prep(a)
    pos_rows = None
    if a.pool == "full":  # full-corpus candidates and documents (budget_prep.py) instead of the 200k subset
        docs = sp.load_npz(a.full_docs).tocsr()
        cand = np.load(os.path.join(a.out, "cand_full.npy"))
        pos_rows = np.load(os.path.join(a.out, "pos_rows.npy"))
        print(f"full corpus: {docs.shape[0]} documents, candidates {cand.shape}", flush=True)
    cfg = json.load(open(os.path.join(a.out, a.init + ".json")))
    m, _ = build(a, cfg)
    m.load_state_dict(torch.load(os.path.join(a.out, a.init + ".pt"), map_location="cpu"), strict=False)
    m = m.to(a.device).train()
    for p_ in m.parameters():
        p_.requires_grad = False
    parent, attr = head_module(m)
    head = getattr(parent, attr)
    for p_ in head.parameters():
        p_.requires_grad = True
    tau = torch.nn.Parameter(torch.tensor(float(a.tau0), device=a.device))
    params = list(head.parameters()) + ([tau] if a.learn_tau else [])
    cost = doc_cost(docs, a.cost)
    cost = cost.to(a.device) if cost is not None else torch.ones(docs.shape[1], device=a.device)
    posd = None
    if a.target in ("qrels", "mix") and pos_rows is None:
        posd = sp.load_npz(os.path.join(a.out, "pos_docs.npz")).tocsr()
    pos_mat = (lambda idx: docs[pos_rows[idx]]) if pos_rows is not None else (lambda idx: posd[idx])
    n_val = a.n_val if pos_rows is not None else 0  # validation uses held-out train queries, never dev
    n_tr = len(texts) - n_val

    def project(u):
        if a.proj == "budget":
            return project_torch(u, a.beta, cost)
        return sparse_projection(u, tau.clamp_min(0.0), cost)  # tau < 0 would densify the vector

    def validate():
        """MRR@10 of the labelled passage among the teacher's full-corpus candidates, on held-out queries."""
        rr, nt = [], []
        with torch.no_grad():
            for st in range(n_tr, len(texts), a.bs):
                vi = np.arange(st, min(st + a.bs, len(texts)))
                b = m.tok(
                    [texts[i] for i in vi], padding=True, truncation=True, max_length=a.max_len_q, return_tensors="pt"
                ).to(a.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device == "cuda"):
                    u = m.encode(b["input_ids"], b["attention_mask"])
                w = project(u.float())
                pool = np.unique(cand[vi].ravel())
                pool = pool[~np.isin(pool, pos_rows[vi])]  # the positive passage appears only as its own row
                Dm = sp.vstack([docs[pool], docs[pos_rows[vi]]], format="csr")
                sc = torch.sparse.mm(coo_rows(Dm, a.device), w.T).T
                p = torch.arange(len(pool), len(pool) + len(vi), device=a.device)
                r = (sc > sc.gather(1, p[:, None])).sum(1) + 1
                rr += torch.where(r <= 10, 1.0 / r.float(), torch.zeros_like(r, dtype=torch.float)).tolist()
                nt += (w > 0).sum(1).tolist()
        m.train()
        return float(np.mean(rr)), float(np.mean(nt))

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * max(0.0, 1 - s / a.steps))
    rng = np.random.default_rng(1)
    order, ptr, t0 = rng.permutation(n_tr), 0, time.time()
    best = None
    if n_val:
        v0, t_ = validate()
        best = (v0, 0, {k: v.detach().clone() for k, v in head.state_dict().items()}, float(tau.item()))
        print(f"  {a.tag}: validation before training: MRR@10 {v0:.4f}, terms {t_:.1f}", flush=True)
    run = {"loss": 0.0, "mrr": 0.0, "n": 0}
    for step in range(1, a.steps + 1):
        if ptr + a.bs > len(order):
            order, ptr = rng.permutation(n_tr), 0
        bi = order[ptr : ptr + a.bs]
        ptr += a.bs
        b = m.tok(
            [texts[i] for i in bi], padding=True, truncation=True, max_length=a.max_len_q, return_tensors="pt"
        ).to(a.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device == "cuda"):
            u = m.encode(b["input_ids"], b["attention_mask"])
        w = project(u.float())
        pool = np.unique(cand[bi].ravel())
        need_pos = a.target in ("qrels", "mix")
        if need_pos and pos_rows is not None:  # the positive passage appears only as its own row, not in the pool
            pool = pool[~np.isin(pool, pos_rows[bi])]
        Dmat = docs[pool]
        where = {d: k for k, d in enumerate(pool)}
        if need_pos:
            Dmat = sp.vstack([Dmat, pos_mat(bi)], format="csr")
            pos_q = torch.arange(len(pool), len(pool) + len(bi), device=a.device)
            if pos_rows is not None:
                where.update({int(d): len(pool) + j for j, d in enumerate(pos_rows[bi])})
        pos_t = torch.as_tensor([where[cand[i, 0]] for i in bi], device=a.device)  # teacher's best document
        dp = coo_rows(Dmat, a.device)
        scores = torch.sparse.mm(dp, w.T).T  # [B, P]

        def rr_loss(pos):
            if a.method == "blackbox":
                return rr_loss_blackbox(scores, pos, a.lam)
            return rr_loss_perturbed(scores, pos, a.sigma, a.n_samples)

        if a.target == "teacher":
            loss, rp = rr_loss(pos_t)
        elif a.target == "qrels":
            loss, rp = rr_loss(pos_q)
        else:
            lt, _ = rr_loss(pos_t)
            lq, rp = rr_loss(pos_q)
            loss = a.alpha * lt + (1 - a.alpha) * lq
        if a.w_kl > 0:
            t = torch.as_tensor(tq[bi].toarray(), device=a.device)
            st = torch.sparse.mm(coo_rows(docs[pool], a.device), t.T).T
            kl = F.kl_div(
                F.log_softmax(scores[:, : len(pool)], 1), F.log_softmax(st, 1), log_target=True, reduction="batchmean"
            )
            loss = loss + a.w_kl * kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            run["loss"] += loss.item()
            run["mrr"] += (1.0 / rp).where(rp <= 10, torch.zeros_like(rp)).mean().item()
            run["n"] += 1
        if step % 100 == 0 or step == a.steps:
            print(
                f"  {a.tag}: step {step}, loss {run['loss'] / run['n']:.4f}, "
                f"pool MRR@10 {run['mrr'] / run['n']:.4f}, tau {tau.item():.4f}, "
                f"terms {(w > 0).sum(1).float().mean():.1f}, {(time.time() - t0) / 60:.1f} min",
                flush=True,
            )
            run = {"loss": 0.0, "mrr": 0.0, "n": 0}
        if n_val and (step % a.val_every == 0 or step == a.steps):
            v, t_ = validate()
            print(f"  {a.tag}: step {step}, validation MRR@10 {v:.4f}, terms {t_:.1f}", flush=True)
            if v > best[0]:
                best = (v, step, {k: x.detach().clone() for k, x in head.state_dict().items()}, float(tau.item()))
    if best is not None:  # best validation checkpoint; may be the initial model (step 0)
        head.load_state_dict(best[2])
        with torch.no_grad():
            tau.fill_(best[3])
        print(f"  {a.tag}: selected step {best[1]} (validation MRR@10 {best[0]:.4f})", flush=True)
    keep = ("layers", "lm_head", "decoder")
    torch.save(
        {k: v for k, v in m.state_dict().items() if any(x in k for x in keep)},
        os.path.join(a.out, f"compact_{a.tag}.pt"),
    )
    cost_file = os.path.join(a.out, "cost_df.npy")
    if a.cost == "df":
        np.save(cost_file, cost.detach().cpu().numpy())
    cfg_out = dict(
        cfg,
        proj=a.proj,
        beta=a.beta if a.proj == "budget" else None,
        pool=a.pool,
        best_step=best[1] if best else None,
        val_mrr=best[0] if best else None,
        method=a.method,
        target=a.target,
        alpha=a.alpha if a.target == "mix" else None,
        tau=float(max(tau.item(), 0.0)),
        cost=a.cost,
        init=a.init,
        cost_file=cost_file if a.cost == "df" else None,
    )
    json.dump(cfg_out, open(os.path.join(a.out, f"compact_{a.tag}.json"), "w"))
    print(f"saved compact_{a.tag}; tau = {tau.item():.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pos", "train"], required=True)
    ap.add_argument("--backend", choices=["lion", "ada", "hf"], default="lion")
    ap.add_argument("--repo", default="scaling-retriever")
    ap.add_argument("--model")
    ap.add_argument("--enc", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100000, help="as in lion_distill.py --stage prep")
    ap.add_argument("--init", default="compact_L2_r256", help="starting student (compact_<tag> in --out)")
    ap.add_argument("--tag", default="L2_r256_rr")
    ap.add_argument("--method", choices=["blackbox", "perturbed"], default="blackbox")
    ap.add_argument(
        "--target",
        choices=["teacher", "qrels", "mix"],
        default="teacher",
        help="teacher: teacher's best indexed document; qrels: labelled train passage; mix: alpha-weighted sum",
    )
    ap.add_argument("--alpha", type=float, default=0.5, help="--target mix: weight of the teacher target")
    ap.add_argument("--lam", type=float, default=1.0, help="blackbox lambda, in units of the query's score std")
    ap.add_argument("--sigma", type=float, default=0.5, help="noise of the perturbed optimiser")
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--cost", choices=["uniform", "df"], default="uniform")
    ap.add_argument("--tau0", type=float, default=0.0)
    ap.add_argument("--learn-tau", action="store_true")
    ap.add_argument("--w-kl", type=float, default=0.0)
    ap.add_argument(
        "--pool", choices=["sub", "full"], default="sub", help="full: full-corpus candidates (budget_prep.py)"
    )
    ap.add_argument("--full-docs", help="--pool full: full-corpus documents (lion_full/docs_top512.npz)")
    ap.add_argument(
        "--proj",
        choices=["relu", "budget"],
        default="relu",
        help="relu: ReLU(u - tau c); budget: projection with c^T w <= beta c^T u (budget_proj.py)",
    )
    ap.add_argument("--beta", type=float, default=0.7, help="--proj budget: share of c^T u kept by the layer")
    ap.add_argument("--n-val", type=int, default=2000, help="--pool full: held-out train queries for step selection")
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max-len-q", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    {"pos": stage_pos, "train": stage_train}[a.stage](a)


if __name__ == "__main__":
    main()
