"""End-to-end latency, part 1: cost of turning a query text into a sparse vector (batch = 1, median and p95).
Variants: full SPLADE on CPU fp32 (1/4 threads) and int8, the first 4/2 BERT layers (lower bound for a small
encoder, no quality), GPU fp32/fp16, and inference-free table lookup. Full variants also get exact-search MRR@10
and top-10 overlap with the reference queries.npz.

  python src/evaluation/e2e_encode.py --model naver/splade-cocondenser-ensembledistil --enc ENC --sub SUB --zip msmarco.zip --out e2e_encode.json
"""

import argparse
import copy
import json
import os
import warnings

import numpy as np
import scipy.sparse as sp
import torch

from models.splade import Splade, tokenizer_for
from utils import encode_all, exact_top_k, load_qrels, read_jsonl, rr_at_k, time_fn


def truncated(model, n_layers):
    m = copy.deepcopy(model)
    base = getattr(m.mlm, m.mlm.base_model_prefix)
    base.encoder.layer = torch.nn.ModuleList(list(base.encoder.layer)[:n_layers])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--enc", required=True, help="directory with docs.npz and queries.npz (reference vectors)")
    ap.add_argument("--sub", required=True, help="directory with corpus.jsonl and queries.jsonl")
    ap.add_argument("--zip", required=True)
    ap.add_argument("--n-time", type=int, default=300)
    ap.add_argument("--max-len-q", type=int, default=64)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")  # torch deprecation warnings for the quantization API

    q_texts = read_jsonl(os.path.join(args.sub, "queries.jsonl"), "text")
    q_ids = read_jsonl(os.path.join(args.sub, "queries.jsonl"), "_id")
    doc_ids = read_jsonl(os.path.join(args.sub, "corpus.jsonl"), "_id")
    docs_t = sp.load_npz(os.path.join(args.enc, "docs.npz")).tocsr().T.tocsr()
    q_ref = sp.load_npz(os.path.join(args.enc, "queries.npz")).tocsr()
    qrels = load_qrels(args.zip, "dev")
    ref_top = exact_top_k(q_ref, docs_t, args.k)

    def quality(qmat):
        tops = exact_top_k(qmat, docs_t, args.k)
        mrr, n, overlap = 0.0, 0, []
        for qi, t in enumerate(tops):
            overlap.append(len(set(t.tolist()) & set(ref_top[qi].tolist())) / args.k)
            rel = qrels.get(q_ids[qi])
            if rel:
                mrr += rr_at_k([doc_ids[j] for j in t], rel, len(t))
                n += 1
        return {"MRR@10": round(mrr / max(n, 1), 4), "overlap@10_vs_ref": round(float(np.mean(overlap)), 4)}

    tok = tokenizer_for(args.model)
    base_cpu = Splade(args.model).eval()
    timing_texts = q_texts[: args.n_time]
    results = []

    def encoder(model, device, amp=False):
        @torch.no_grad()
        def enc(text):
            b = tok([text], truncation=True, max_length=args.max_len_q, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                w = model(b["input_ids"], b["attention_mask"])
            w = w.float()
            if device != "cpu":
                torch.cuda.synchronize()
            nz = torch.nonzero(w[0]).squeeze(1)
            return nz.cpu().numpy(), w[0, nz].cpu().numpy()

        return enc

    def record(name, enc, with_quality):
        med, p95 = time_fn(enc, timing_texts)
        r = {"variant": name, "median_us": med, "p95_us": p95}
        if with_quality:
            r.update(quality(encode_all(enc, q_texts, q_ref.shape[1])))
        print(json.dumps(r, ensure_ascii=False), flush=True)
        results.append(r)

    torch.set_num_threads(1)
    record("cpu-fp32-1t", encoder(base_cpu, "cpu"), True)
    torch.set_num_threads(4)
    record("cpu-fp32-4t", encoder(base_cpu, "cpu"), False)
    torch.set_num_threads(1)
    q8 = torch.quantization.quantize_dynamic(copy.deepcopy(base_cpu), {torch.nn.Linear}, dtype=torch.qint8)
    record("cpu-int8-1t", encoder(q8, "cpu"), True)
    for n_layers in (4, 2):
        record(f"cpu-L{n_layers}-1t", encoder(truncated(base_cpu, n_layers), "cpu"), False)

    if torch.cuda.is_available():
        gpu = copy.deepcopy(base_cpu).to("cuda")
        record("gpu-fp32", encoder(gpu, "cuda"), False)
        record("gpu-fp16", encoder(gpu, "cuda", amp=True), True)

    # Random weights: only the latency of tokenisation + table lookup matters for this lower bound.
    table = np.random.default_rng(0).random(q_ref.shape[1]).astype(np.float32)

    def inference_free(text):
        ids = tok(text, truncation=True, max_length=args.max_len_q)["input_ids"]
        u = np.unique(np.asarray(ids, dtype=np.int64))
        return u, table[u]

    record("inference-free", inference_free, False)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
