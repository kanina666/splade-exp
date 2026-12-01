"""Inference-free SPLADE (OpenSearch doc-v2-distill) on a corpus subset: documents by the model (special tokens
zeroed), queries by IDF lookup. Writes docs.npz / queries.npz as encode_corpus.py and the single-query encoding
latency in the e2e_encode.json format.

  python src/data/encode_if.py --sub SUB --out-dir ENC_IF --timing-out if_encode.json --fp16
"""

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import torch

from models.inference_free import encode_queries, encode_query, load_idf
from models.splade import Splade, encode_to_csr, tokenizer_for
from utils import read_jsonl

MODEL = "opensearch-project/opensearch-neural-sparse-encoding-doc-v2-distill"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--idf-file", help="local idf.json (default: taken from the model repository)")
    ap.add_argument("--sub", required=True, help="directory with corpus.jsonl and queries.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--timing-out", required=True)
    ap.add_argument("--max-len-d", type=int, default=512)
    ap.add_argument("--max-len-q", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--n-time", type=int, default=500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument(
        "--double-log",
        action="store_true",
        help="OpenSearch v3 activation: log(1 + log(1 + relu(x))) instead of log(1 + relu(x))",
    )
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tok = tokenizer_for(args.model)
    model = Splade(args.model).to(args.device).eval()
    vocab = model.mlm.config.vocab_size
    special = np.array(tok.all_special_ids)

    docs = read_jsonl(os.path.join(args.sub, "corpus.jsonl"))
    doc_texts = [(d.get("title", "") + " " + d["text"]).strip() for d in docs]
    print(f"encoding {len(doc_texts)} documents on {args.device}", flush=True)
    d_mat = encode_to_csr(
        model, tok, doc_texts, args.max_len_d, args.batch_size, args.device, fp16=args.fp16, log_every=500
    )
    d_mat.data[np.isin(d_mat.indices, special)] = 0.0
    d_mat.eliminate_zeros()
    if args.double_log:  # max and log1p are monotone, so log1p on the stored weights is exactly the v3 activation
        d_mat.data = np.log1p(d_mat.data)
    del model

    idf = load_idf(args.model, tok, vocab, args.idf_file)
    q_texts = [q["text"] for q in read_jsonl(os.path.join(args.sub, "queries.jsonl"))]
    q_mat = encode_queries(tok, idf, q_texts, args.max_len_q, vocab)
    sp.save_npz(os.path.join(args.out_dir, "docs.npz"), d_mat)
    sp.save_npz(os.path.join(args.out_dir, "queries.npz"), q_mat)
    print(
        f"docs {d_mat.shape}, mean nnz {d_mat.nnz / d_mat.shape[0]:.1f}; "
        f"queries {q_mat.shape}, mean nnz {q_mat.nnz / q_mat.shape[0]:.1f}",
        flush=True,
    )

    timing_texts = q_texts[: args.n_time]
    for t in timing_texts[:20]:
        encode_query(tok, idf, t, args.max_len_q)
    lat = []
    for t in timing_texts:
        t0 = time.perf_counter_ns()
        encode_query(tok, idf, t, args.max_len_q)
        lat.append((time.perf_counter_ns() - t0) / 1000.0)
    r = {
        "variant": "if-idf-real",
        "median_us": round(float(np.median(lat)), 1),
        "p95_us": round(float(np.percentile(lat, 95)), 1),
    }
    print(json.dumps(r, ensure_ascii=False))
    with open(args.timing_out, "w", encoding="utf-8") as f:
        json.dump([r], f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
