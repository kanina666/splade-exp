"""Lion-SP-1B on the MS MARCO 200k subset: encode docs/queries with exact-search MRR@10 (--stage encode),
or single-query encoding latency on GPU bf16 and CPU fp32 (--stage time). Needs the authors' scaling-retriever
code (--repo) and HF_TOKEN with access to meta-llama/Llama-3.2-1B.

  python src/evaluation/lion_check.py --stage encode --repo scaling-retriever --sub SUB --zip msmarco.zip --out-dir OUT
"""

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import torch

from models.lion import LION, encode_by_budget, load_lion_sparse
from utils import read_jsonl


def load(repo, device, dtype):
    from transformers import AutoTokenizer

    model = load_lion_sparse(repo).to(device=device, dtype=dtype).eval()
    tok = AutoTokenizer.from_pretrained(LION)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["encode", "time"], required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-len", type=int, default=192, help="as in the authors' code")
    ap.add_argument("--budget", type=int, default=4096, help="batch x length (tokens) per GPU batch")
    ap.add_argument("--n-time-gpu", type=int, default=200)
    ap.add_argument("--n-time-cpu", type=int, default=20)
    args = ap.parse_args()
    assert os.environ.get("HF_TOKEN"), "set HF_TOKEN (access to meta-llama/Llama-3.2-1B)"
    os.makedirs(args.out_dir, exist_ok=True)
    q_texts = [q["text"] for q in read_jsonl(os.path.join(args.sub, "queries.jsonl"))]

    if args.stage == "encode":
        model, tok = load(args.repo, "cuda", torch.bfloat16)
        docs = read_jsonl(os.path.join(args.sub, "corpus.jsonl"))
        d_texts = [(d.get("title", "") + " " + d["text"]).strip() for d in docs]
        t0 = time.time()
        d = encode_by_budget(model, tok, d_texts, args.max_len, args.budget, "cuda", log_every=500)
        t_docs = time.time() - t0
        q = encode_by_budget(model, tok, q_texts, args.max_len, args.budget, "cuda")
        sp.save_npz(os.path.join(args.out_dir, "docs.npz"), d)
        sp.save_npz(os.path.join(args.out_dir, "queries.npz"), q)
        print(
            f"docs {d.shape}: {d.nnz / d.shape[0]:.1f} nnz/doc, encoding {t_docs / 60:.1f} min; "
            f"queries: {q.nnz / q.shape[0]:.1f} terms/query",
            flush=True,
        )
        from evaluation.evaluator import Evaluator

        ev = Evaluator(args.out_dir, args.sub, args.zip)
        print("exact search:", json.dumps(ev.quality(q), ensure_ascii=False), flush=True)
        return

    res = {}

    def timing(model, tok, device, n):
        lat = []
        for i, t in enumerate(q_texts[: n + 5]):
            b = tok([t], truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
            t0 = time.perf_counter_ns()
            with torch.no_grad():
                w = model.encode(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).float()
                nz = torch.nonzero(w[0]).squeeze(1)
                _ = (nz.cpu(), w[0, nz].cpu())
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= 5:
                lat.append((time.perf_counter_ns() - t0) / 1e6)
        return round(float(np.median(lat)), 1), round(float(np.percentile(lat, 95)), 1)

    model, tok = load(args.repo, "cuda", torch.bfloat16)
    res["gpu_bf16_ms"] = timing(model, tok, "cuda", args.n_time_gpu)
    print("GPU bf16, ms (median, p95):", res["gpu_bf16_ms"], flush=True)
    del model
    torch.cuda.empty_cache()
    model, tok = load(args.repo, "cpu", torch.float32)
    for th in (1, 4):
        torch.set_num_threads(th)
        res[f"cpu{th}_ms"] = timing(model, tok, "cpu", args.n_time_cpu)
        print(f"CPU fp32 {th} thread(s), ms (median, p95):", res[f"cpu{th}_ms"], flush=True)
    with open(os.path.join(args.out_dir, "query_time.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
