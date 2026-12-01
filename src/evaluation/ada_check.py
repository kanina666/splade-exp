"""AdaSparse-1B on the MS MARCO 200k subset: encode docs (d_thres) and queries (q_thres) in the lion_check.py format,
report exact-search quality and single-query latency on GPU bf16 / CPU fp32. Needs the AdaSparse code (--repo,
github.com/ViViVidam/AdaSparse) and HF_TOKEN with access to meta-llama/Llama-3.2-1B.

  python src/evaluation/ada_check.py --repo AdaSparse --sub msmarco_200000 --zip msmarco.zip --out-dir msmarco_200000_ada
"""

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import torch

from models.lion import Enc, encode_by_budget
from utils import read_jsonl


class Side:
    """Adapter for encode_by_budget(): model.encode(input_ids=..., attention_mask=...) with the given threshold side."""

    def __init__(self, enc, side):
        self.enc, self.side = enc, side

    def encode(self, input_ids, attention_mask):
        self.enc.side = self.side
        return self.enc.encode(input_ids, attention_mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--max-len-q", type=int, default=32)
    ap.add_argument("--budget", type=int, default=4096)
    a = ap.parse_args()
    assert os.environ.get("HF_TOKEN"), "set HF_TOKEN"
    os.makedirs(a.out_dir, exist_ok=True)
    q_texts = [q["text"] for q in read_jsonl(os.path.join(a.sub, "queries.jsonl"))]
    m = Enc("ada", a.repo).to("cuda").eval()
    m.m.to(torch.bfloat16)
    with torch.no_grad():
        if not os.path.exists(os.path.join(a.out_dir, "queries.npz")):
            docs = read_jsonl(os.path.join(a.sub, "corpus.jsonl"))
            texts = [(d.get("title", "") + " " + d["text"]).strip() for d in docs]
            t0 = time.time()
            D = encode_by_budget(Side(m, "doc"), m.tok, texts, a.max_len, a.budget, "cuda", log_every=500)
            t_docs = time.time() - t0
            Q = encode_by_budget(Side(m, "query"), m.tok, q_texts, a.max_len_q, a.budget, "cuda")
            sp.save_npz(os.path.join(a.out_dir, "docs.npz"), D)
            sp.save_npz(os.path.join(a.out_dir, "queries.npz"), Q)
            print(
                f"docs {D.shape}: {D.nnz / D.shape[0]:.1f} terms/doc, encoding {t_docs / 60:.1f} min; "
                f"queries: {Q.nnz / Q.shape[0]:.1f} terms/query",
                flush=True,
            )
        from evaluation.evaluator import Evaluator

        ev = Evaluator(a.out_dir, a.sub, a.zip)
        print(
            "exact search:",
            json.dumps(ev.quality(sp.load_npz(os.path.join(a.out_dir, "queries.npz"))), ensure_ascii=False),
            flush=True,
        )

        def timing(device, n):
            lat = []
            for i, t in enumerate(q_texts[: n + 5]):
                b = m.tok([t], truncation=True, max_length=a.max_len_q, return_tensors="pt").to(device)
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                w = Side(m, "query").encode(b["input_ids"], b["attention_mask"]).float()
                nz = torch.nonzero(w[0]).squeeze(1)
                _ = (nz.cpu(), w[0, nz].cpu())
                if i >= 5:
                    lat.append((time.perf_counter_ns() - t0) / 1e6)
            return round(float(np.median(lat)), 1), round(float(np.percentile(lat, 95)), 1)

        res = {"gpu_bf16_ms": timing("cuda", 200)}
        print("GPU bf16, ms (median, p95):", res["gpu_bf16_ms"], flush=True)
        m.to("cpu").float()
        for th in (1, 4):
            torch.set_num_threads(th)
            res[f"cpu{th}_ms"] = timing("cpu", 20)
            print(f"CPU fp32 {th} thread(s), ms (median, p95):", res[f"cpu{th}_ms"], flush=True)
    json.dump(res, open(os.path.join(a.out_dir, "query_time.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
