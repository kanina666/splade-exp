"""Compact query encoders for the Lion-SP-1B index: truncated layers + low-rank head (--head-rank), top-k-aware
training (--qtopk), optional search-cost penalty (--reg) and MLP width pruning (--mlp-keep). Uses the data written
by `lion_distill.py --stage prep`; the eval stage reports exact-search MRR@10 for full and top-k-pruned queries.

  python src/distill/lion_compact.py --stage train --layers 2 --head-rank 256 --tag L2_r256 --enc ENC --sub SUB --zip ZIP --out OUT
  python src/distill/lion_compact.py --stage eval --enc ENC --sub SUB --zip ZIP --out OUT
"""

import argparse
import copy
import glob
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from models.compact import build, lowrank_head, slice_mlp
from models.lion import Enc, enc_texts, load_prep
from utils import coo_rows

TOPKS = [16, 32, 64, 128]


def calibrate_mlp(m, texts, keep, max_len_q, bs, device):
    """MLP neurons to keep per layer, ranked by mean |silu(gate(x)) * up(x)| over calibration query tokens."""
    acts, hooks = {}, []
    for i, layer in enumerate(m.layers()):

        def hook(mod, inp, out, i=i):
            a_ = inp[0].detach().float().abs()  # down_proj input = silu(gate) * up, [B, T, I]
            acts[i] = acts.get(i, 0) + a_.sum((0, 1))

        hooks.append(layer.mlp.down_proj.register_forward_hook(hook))
    m.eval()
    with torch.no_grad():
        for st in range(0, len(texts), bs):
            b = m.tok(texts[st : st + bs], padding=True, truncation=True, max_length=max_len_q, return_tensors="pt").to(
                device
            )
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                m.encode(b["input_ids"], b["attention_mask"])
    for h in hooks:
        h.remove()
    m.train()
    out = []
    for i in range(len(list(m.layers()))):
        n = int(round(keep * acts[i].numel()))
        out.append(sorted(torch.topk(acts[i], n).indices.tolist()))
    return out


def topk_mask(s, k):
    if not k or k >= s.shape[1]:
        return s
    thr = torch.topk(s, k, dim=1).values[:, -1:]
    return s * (s >= thr)


def topc_share(w, c):
    """Share of query mass in its c heaviest terms (SEISMIC only traverses the top query_cut terms)."""
    return (w.topk(c, dim=1).values.sum(1) / w.sum(1).clamp_min(1e-6)).mean()


def query_cost_reg(s, t, kind, c):
    """Search-cost penalty on student queries s (B x V), normalised by the teacher queries t of the same batch.

    flops: SPLADE FLOPS regulariser sum_j (mean_i s_ij)^2 relative to the teacher's;
    l1:    query mass relative to the teacher's;
    topc:  1 - share of mass in the top-c terms.
    """
    if kind == "flops":
        return s.mean(0).pow(2).sum() / t.mean(0).pow(2).sum().clamp_min(1e-6)
    if kind == "l1":
        return (s.sum(1) / t.sum(1).clamp_min(1e-6)).mean()
    if kind == "topc":
        return 1.0 - topc_share(s, c)
    raise ValueError(kind)


def stage_train(a):
    texts, tq, cand, docs = load_prep(a)
    cfg = {"layers": a.layers, "head_rank": a.head_rank, "qtopk": a.qtopk, "lr": a.lr, "steps": a.steps}
    if a.reg != "none":
        cfg.update(reg=a.reg, w_reg=a.w_reg, reg_c=a.reg_c, init=a.init)
    init_cfg = json.load(open(os.path.join(a.out, a.init + ".json"))) if a.init else {}
    if init_cfg.get("mlp_idx"):  # the initial model is already width-pruned: build it with its neurons
        cfg["mlp_idx"] = init_cfg["mlp_idx"]
    m, kept = build(a, cfg)
    if a.init:
        m.load_state_dict(torch.load(os.path.join(a.out, a.init + ".pt"), map_location="cpu"), strict=False)
    m = m.to(a.device).train()
    if a.mlp_keep and a.mlp_keep < 1.0:
        # Pruning is staged: --init from the previous stage, --mlp-keep is relative to that stage's width.
        idx_rel = calibrate_mlp(m, texts[: a.calib], a.mlp_keep, a.max_len_q, a.bs, a.device)
        prev = cfg.get("mlp_idx")
        cfg["mlp_idx"] = [[prev[i][j] for j in rel] if prev else rel for i, rel in enumerate(idx_rel)]
        slice_mlp(m, idx_rel)
        m = m.to(a.device).train()
        print(f"{a.tag}: MLP pruned to {[len(x) for x in cfg['mlp_idx']]} neurons per layer", flush=True)
    params = [p for p in m.parameters() if p.requires_grad]
    print(
        f"{a.tag}: {sum(p.numel() for p in params) / 1e6:.0f}M trainable parameters; "
        f"head energy kept at rank {a.head_rank}: {kept:.3f}",
        flush=True,
    )
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * max(0.0, 1 - s / a.steps))
    rng = np.random.default_rng(0)
    order, pos, t0 = rng.permutation(len(texts)), 0, time.time()
    for step in range(1, a.steps + 1):
        if pos + a.bs > len(order):
            order, pos = rng.permutation(len(texts)), 0
        bi = order[pos : pos + a.bs]
        pos += a.bs
        b = m.tok(
            [texts[i] for i in bi], padding=True, truncation=True, max_length=a.max_len_q, return_tensors="pt"
        ).to(a.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device == "cuda"):
            s = m.encode(b["input_ids"], b["attention_mask"])
        s = s.float()
        t = torch.as_tensor(tq[bi].toarray(), device=a.device)
        dp = coo_rows(docs[np.unique(cand[bi].ravel())], a.device)
        st = torch.sparse.mm(dp, t.T).T
        ss = torch.sparse.mm(dp, topk_mask(s, a.qtopk).T).T
        kl = F.kl_div(F.log_softmax(ss, 1), F.log_softmax(st, 1), log_target=True, reduction="batchmean")
        mse = ((s - t) ** 2).sum(1).div(t.pow(2).sum(1).clamp_min(1e-6)).mean()
        loss = kl + a.w_mse * mse
        reg = query_cost_reg(s, t, a.reg, a.reg_c) if a.reg != "none" else torch.zeros((), device=s.device)
        loss = loss + a.w_reg * reg
        if not torch.isfinite(loss):
            print(f"  {a.tag}: step {step}, non-finite loss, stopping", flush=True)
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == a.steps:
            print(
                f"  {a.tag}: step {step}, KL {kl.item():.4f}, MSE {mse.item():.4f}, reg {reg.item():.4f}, "
                f"mass in top-{a.reg_c} {topc_share(s, a.reg_c).item():.3f} "
                f"(teacher {topc_share(t, a.reg_c).item():.3f}), "
                f"terms {(s > 0).sum(1).float().mean():.1f}, "
                f"{(time.time() - t0) / 60:.1f} min",
                flush=True,
            )
    keep = ("layers", "lm_head", "decoder")
    torch.save(
        {k: v for k, v in m.state_dict().items() if any(x in k for x in keep)},
        os.path.join(a.out, f"compact_{a.tag}.pt"),
    )
    if cfg.get("mlp_idx"):
        cfg["mlp_idx"] = [[int(j) for j in x] for x in cfg["mlp_idx"]]
    json.dump(cfg, open(os.path.join(a.out, f"compact_{a.tag}.json"), "w"))


def prune_rows(q, k):
    q = q.tocsr(copy=True)
    for i in range(q.shape[0]):
        s, e = q.indptr[i], q.indptr[i + 1]
        if e - s > k:
            v = q.data[s:e]
            v[np.argsort(-v)[k:]] = 0.0
    q.eliminate_zeros()
    return q


def stage_eval(a):
    from evaluation.evaluator import Evaluator

    ev = Evaluator(a.enc, a.sub, a.zip)
    q_texts = ev.q_texts
    base = Enc(a.backend, a.repo, a.model)
    variants = [("teacher", None, None)]
    for k in (2, 4, 8):
        p = os.path.join(a.out, f"student_L{k}.pt")
        if os.path.exists(p):
            variants.append((f"L{k}", {"layers": k, "head_rank": 0}, p))
    for j in sorted(glob.glob(os.path.join(a.out, "compact_*.json"))):
        tag = os.path.basename(j)[len("compact_") : -len(".json")]
        if tag == "eval":  # compact_eval.json holds the results of this stage, not a model
            continue
        variants.append((tag, json.load(open(j)), j[:-5] + ".pt"))
    results = []
    for name, cfg, path in variants:
        if cfg is None:
            m = copy.deepcopy(base)
        else:
            m = copy.deepcopy(base)
            m.truncate(cfg["layers"])
            if cfg.get("head_rank"):
                lowrank_head(m, cfg["head_rank"])
            if cfg.get("mlp_idx"):
                slice_mlp(m, cfg["mlp_idx"])
            m.load_state_dict(torch.load(path), strict=False)
        m = m.to(a.device).eval()
        q = enc_texts(m, q_texts, a.max_len_q, 64, a.device)
        if cfg and cfg.get("tau", 0) > 0:  # implicit sparse layer from lion_implicit.py: w = ReLU(u - tau c)
            cvec = np.load(cfg["cost_file"]) if cfg.get("cost_file") else np.ones(q.shape[1], dtype=np.float32)
            q.data = np.maximum(q.data - cfg["tau"] * cvec[q.indices], 0.0)
            q.eliminate_zeros()
        r = {"variant": name}
        lat = []
        with torch.no_grad():
            for i, t in enumerate(q_texts[:205]):
                b = m.tok([t], truncation=True, max_length=a.max_len_q, return_tensors="pt").to(a.device)
                if a.device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device == "cuda"):
                    w = m.encode(b["input_ids"], b["attention_mask"]).float()
                torch.nonzero(w[0]).cpu()
                if i >= 5:
                    lat.append((time.perf_counter_ns() - t0) / 1000)
        r["gpu_bs1_ms"] = round(float(np.median(lat)) / 1000, 2)
        full = ev.quality(q)
        r["MRR_full"], r["overlap_full"], r["terms"] = full["MRR@10"], full["overlap@10_vs_ref"], full["nnz_q"]
        for k in TOPKS:
            qq = ev.quality(prune_rows(q, k))
            r[f"MRR_top{k}"] = qq["MRR@10"]
        d = os.path.join(a.out, "enc", name)
        os.makedirs(d, exist_ok=True)
        sp.save_npz(os.path.join(d, "queries.npz"), q)
        if not os.path.exists(os.path.join(d, "docs.npz")):
            os.symlink(os.path.abspath(os.path.join(a.enc, "docs.npz")), os.path.join(d, "docs.npz"))
        print(json.dumps(r, ensure_ascii=False), flush=True)
        results.append(r)
        del m
        if a.device == "cuda":
            torch.cuda.empty_cache()
    print("\n=== Compact query encoders for the Lion-SP-1B index (200k subset; exact-search MRR@10) ===")
    print(
        f"{'variant':<16} {'GPU bs1, ms':>11} {'terms':>7} {'MRR full':>10} "
        + " ".join(f"{'top-' + str(k):>8}" for k in TOPKS)
        + f" {'top-10 as teacher':>21}"
    )
    for r in results:
        print(
            f"{r['variant']:<16} {r['gpu_bs1_ms']:>11.2f} {r['terms']:>7.1f} {r['MRR_full']:>10.4f} "
            + " ".join(f"{r[f'MRR_top{k}']:>8.4f}" for k in TOPKS)
            + f" {r['overlap_full']:>21.3f}"
        )
    print("\ntop-k: MRR when only the k heaviest query terms are kept (roughly what query_cut does in SEISMIC).")
    json.dump(results, open(os.path.join(a.out, "compact_eval.json"), "w"), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "eval"], required=True)
    ap.add_argument("--backend", choices=["lion", "ada", "hf"], default="lion")
    ap.add_argument("--repo", default="scaling-retriever")
    ap.add_argument("--model")
    ap.add_argument("--enc", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="compact")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--head-rank", type=int, default=0)
    ap.add_argument("--qtopk", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--w-mse", type=float, default=1.0)
    ap.add_argument(
        "--reg",
        choices=["none", "flops", "l1", "topc"],
        default="none",
        help="search-cost penalty on student queries (query_cost_reg)",
    )
    ap.add_argument("--w-reg", type=float, default=0.0)
    ap.add_argument("--reg-c", type=int, default=10, help="number of top terms for topc and for logging (as query_cut)")
    ap.add_argument("--init", help="fine-tune from compact_<...> (name without .pt) instead of training from scratch")
    ap.add_argument("--mlp-keep", type=float, default=1.0, help="fraction of MLP neurons to keep")
    ap.add_argument("--calib", type=int, default=2000, help="number of queries for MLP neuron calibration")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max-len-q", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    {"train": stage_train, "eval": stage_eval}[a.stage](a)


if __name__ == "__main__":
    main()
