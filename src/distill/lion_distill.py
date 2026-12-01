"""Fast query encoders for a fixed Lion-SP-1B document index (MS MARCO 200k subset): per-token weight tables and
truncated L{k} students distilled with KL over index-document scores (+ relative MSE to the teacher vector).
Stages: prep -> table -> student (--layers k) -> eval. --backend hf runs a small BERT-SPLADE for code checks.

  python src/distill/lion_distill.py --stage student --layers 2 --enc ENC --sub SUB --zip msmarco.zip --out OUT
"""

import argparse
import copy
import json
import os
import time
import zipfile

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from models.lion import LION, Enc, enc_texts, load_prep
from utils import coo_rows


def query_token_ids(tok, texts, max_len):
    special = set(tok.all_special_ids)
    out = []
    for t in texts:
        ids = tok(t, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
        out.append(np.array(sorted(set(ids) - special), dtype=np.int64))
    return out


def stage_prep(a):
    dev_ids = {json.loads(l)["_id"] for l in open(os.path.join(a.sub, "queries.jsonl"), encoding="utf-8")}
    with zipfile.ZipFile(a.zip) as z:
        with z.open(next(n for n in z.namelist() if n.endswith("qrels/train.tsv"))) as f:
            next(f)
            train = sorted({l.decode().split("\t")[0] for l in f} - dev_ids)
        with z.open(next(n for n in z.namelist() if n.endswith("queries.jsonl"))) as f:
            text = {}
            for l in f:
                q = json.loads(l)
                text[q["_id"]] = q["text"]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(train), size=min(a.n, len(train)), replace=False)
    texts = [text[train[i]] for i in pick]
    teacher = Enc(a.backend, a.repo, a.model).to(a.device).eval()
    t0 = time.time()
    tq = enc_texts(teacher, texts, a.max_len_q, 256, a.device)
    print(
        f"teacher encoded {len(texts)} train queries in {time.time() - t0:.0f} s, "
        f"{tq.nnz / tq.shape[0]:.1f} terms/query",
        flush=True,
    )
    docs = sp.load_npz(os.path.join(a.enc, "docs.npz")).tocsr()
    d = torch.sparse_csr_tensor(
        torch.as_tensor(docs.indptr, dtype=torch.int64),
        torch.as_tensor(docs.indices, dtype=torch.int64),
        torch.as_tensor(docs.data, dtype=torch.float32),
        size=docs.shape,
    ).to(a.device)
    cand = np.zeros((len(texts), a.topk), dtype=np.int32)
    for st in range(0, len(texts), 64):
        q = torch.as_tensor(tq[st : st + 64].toarray(), device=a.device)
        cand[st : st + 64] = torch.topk(torch.sparse.mm(d, q.T), a.topk, dim=0).indices.T.cpu().numpy()
    os.makedirs(a.out, exist_ok=True)
    json.dump(texts, open(os.path.join(a.out, "texts.json"), "w", encoding="utf-8"))
    sp.save_npz(os.path.join(a.out, "teacher_q.npz"), tq)
    np.save(os.path.join(a.out, "cand.npy"), cand)
    print("data ready", flush=True)


def stage_table(a):
    texts, tq, cand, docs = load_prep(a)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(LION if a.backend == "lion" else a.model)
    V = tq.shape[1]
    toks = query_token_ids(tok, texts, a.max_len_q)
    # Training-free initialisation: the teacher's mean weight of a token over the queries that contain it.
    s, c = np.zeros(V), np.zeros(V)
    for i, ids in enumerate(toks):
        if ids.size:
            s[ids] += tq[i, ids].toarray().ravel()
            c[ids] += 1
    avg = np.where(c > 0, s / np.maximum(c, 1), 0.0).astype(np.float32)
    glob = float(avg[c > 0].mean()) if (c > 0).any() else 1.0
    avg[c == 0] = glob
    np.save(os.path.join(a.out, "table_avg.npy"), avg)
    print(f"mean table: {(c > 0).sum()} tokens observed, mean weight {glob:.3f}", flush=True)
    # w = softplus(theta), theta initialised with the inverse softplus of the mean table.
    theta = torch.nn.Parameter(torch.log(torch.expm1(torch.as_tensor(np.maximum(avg, 1e-3)))).to(a.device))
    opt = torch.optim.Adam([theta], lr=a.table_lr)
    rng = np.random.default_rng(0)
    order, pos = rng.permutation(len(texts)), 0
    for step in range(1, a.table_steps + 1):
        if pos + a.bs > len(order):
            order, pos = rng.permutation(len(texts)), 0
        bi = order[pos : pos + a.bs]
        pos += a.bs
        pool = np.unique(cand[bi].ravel())
        dp = coo_rows(docs[pool], a.device)
        t = torch.as_tensor(tq[bi].toarray(), device=a.device)
        rows = np.concatenate([np.full(len(toks[i]), j) for j, i in enumerate(bi)])
        cols = np.concatenate([toks[i] for i in bi])
        w = F.softplus(theta)
        sq = torch.zeros(len(bi), V, device=a.device)
        sq[torch.as_tensor(rows, device=a.device), torch.as_tensor(cols, device=a.device)] = w[
            torch.as_tensor(cols, device=a.device)
        ]
        st, ss = torch.sparse.mm(dp, t.T).T, torch.sparse.mm(dp, sq.T).T
        loss = F.kl_div(F.log_softmax(ss, 1), F.log_softmax(st, 1), log_target=True, reduction="batchmean")
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0 or step == a.table_steps:
            print(f"  table: step {step}, KL {loss.item():.4f}", flush=True)
    np.save(os.path.join(a.out, "table_trained.npy"), F.softplus(theta).detach().cpu().numpy())


def stage_student(a):
    texts, tq, cand, docs = load_prep(a)
    m = Enc(a.backend, a.repo, a.model)
    m.truncate(a.layers)
    m = m.to(a.device).train()
    params = [p for p in m.parameters() if p.requires_grad]
    print(f"student L{a.layers}: {sum(p.numel() for p in params) / 1e6:.0f}M trainable parameters", flush=True)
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
        st, ss = torch.sparse.mm(dp, t.T).T, torch.sparse.mm(dp, s.T).T
        kl = F.kl_div(F.log_softmax(ss, 1), F.log_softmax(st, 1), log_target=True, reduction="batchmean")
        mse = ((s - t) ** 2).sum(1).div(t.pow(2).sum(1).clamp_min(1e-6)).mean()
        loss = kl + mse
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == a.steps:
            print(
                f"  L{a.layers}: step {step}, KL {kl.item():.4f}, MSE {mse.item():.4f}, "
                f"terms {(s > 0).sum(1).float().mean():.1f}, {(time.time() - t0) / 60:.1f} min",
                flush=True,
            )
    torch.save(
        {k: v for k, v in m.state_dict().items() if "layers" in k}, os.path.join(a.out, f"student_L{a.layers}.pt")
    )


def stage_eval(a):
    from evaluation.evaluator import Evaluator

    ev = Evaluator(a.enc, a.sub, a.zip)  # reference queries.npz = the teacher's, so overlap means "as the teacher"
    q_texts = ev.q_texts
    results = []
    teacher = Enc(a.backend, a.repo, a.model)
    variants = [("teacher", None)]
    variants += [
        (n, None)
        for n in ("table-avg", "table-trained")
        if os.path.exists(os.path.join(a.out, n.replace("-", "_") + ".npy"))
    ]
    variants += [(f"L{k}", k) for k in a.eval_layers if os.path.exists(os.path.join(a.out, f"student_L{k}.pt"))]
    for name, k in variants:
        r = {"variant": name}
        if name.startswith("table"):
            w = np.load(os.path.join(a.out, name.replace("-", "_") + ".npy"))
            special = set(teacher.tok.all_special_ids)

            def enc1(text):
                ids = np.array(
                    sorted(
                        set(
                            teacher.tok(text, truncation=True, max_length=a.max_len_q, add_special_tokens=False)[
                                "input_ids"
                            ]
                        )
                        - special
                    ),
                    dtype=np.int64,
                )
                return ids, w[ids]

            rows, cols, vals = [], [], []
            for i, t in enumerate(q_texts):
                c, v = enc1(t)
                rows.append(np.full(len(c), i))
                cols.append(c)
                vals.append(v)
            q = sp.csr_matrix(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(q_texts), w.shape[0])
            )
            lat = []
            for t in q_texts[:500]:
                t0 = time.perf_counter_ns()
                enc1(t)
                lat.append((time.perf_counter_ns() - t0) / 1000)
            r["cpu1_us"] = round(float(np.median(lat)), 1)
        else:
            m = copy.deepcopy(teacher)
            if k is not None:
                m.truncate(k)
                m.load_state_dict(torch.load(os.path.join(a.out, f"student_L{k}.pt")), strict=False)
            m = m.to(a.device).eval()
            q = enc_texts(m, q_texts, a.max_len_q, 64, a.device)
            if a.timing:
                lat = []
                with torch.no_grad():
                    for i, t in enumerate(q_texts[:205]):
                        b = m.tok([t], truncation=True, max_length=a.max_len_q, return_tensors="pt").to(a.device)
                        t0 = time.perf_counter_ns()
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device == "cuda"):
                            w = m.encode(b["input_ids"], b["attention_mask"]).float()
                        torch.nonzero(w[0]).cpu()
                        if i >= 5:
                            lat.append((time.perf_counter_ns() - t0) / 1000)
                r["gpu_bs1_us"] = round(float(np.median(lat)), 1)
            del m
            torch.cuda.empty_cache() if a.device == "cuda" else None
        r.update(ev.quality(q))
        d = os.path.join(a.out, "enc", name)
        os.makedirs(d, exist_ok=True)
        sp.save_npz(os.path.join(d, "queries.npz"), q)
        if not os.path.exists(os.path.join(d, "docs.npz")):
            os.symlink(os.path.abspath(os.path.join(a.enc, "docs.npz")), os.path.join(d, "docs.npz"))
        print(json.dumps(r, ensure_ascii=False), flush=True)
        results.append(r)
    print("\n=== Query encoders for the Lion-SP-1B index (200k subset) ===")
    print(
        f"{'variant':<14} {'MRR@10':>7} {'top-10 as teacher':>21} {'terms':>7} "
        f"{'GPU bs1, us':>13} {'CPU 1t, us':>12}"
    )
    for r in results:
        print(
            f"{r['variant']:<14} {r['MRR@10']:>7.4f} {r['overlap@10_vs_ref']:>21.3f} {r['nnz_q']:>7.1f} "
            f"{r.get('gpu_bs1_us', float('nan')):>13.0f} {r.get('cpu1_us', float('nan')):>12.0f}"
        )
    json.dump(results, open(os.path.join(a.out, "eval.json"), "w"), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "table", "student", "eval"], required=True)
    ap.add_argument("--backend", choices=["lion", "ada", "hf"], default="lion")
    ap.add_argument("--repo", default="scaling-retriever")
    ap.add_argument("--model", help="path to a small model (only for --backend hf)")
    ap.add_argument(
        "--enc", required=True, help="directory with the teacher's docs.npz and queries.npz (lion_check.py)"
    )
    ap.add_argument("--sub", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--max-len-q", type=int, default=32)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--table-steps", type=int, default=3000)
    ap.add_argument("--table-lr", type=float, default=0.05)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--eval-layers", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    {"prep": stage_prep, "table": stage_table, "student": stage_student, "eval": stage_eval}[a.stage](a)


if __name__ == "__main__":
    main()
