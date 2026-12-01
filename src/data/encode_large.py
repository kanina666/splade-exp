"""Encode a large corpus (full MS MARCO, 8.8M passages) shard by shard, resuming after interruptions: shards go to
OUT/shards/NNNN.npz, then are merged into OUT/docs.npz, and queries are encoded into OUT/queries.npz.
--kind splade encodes both sides with SPLADE; --kind if is inference-free (IDF queries).

  python src/data/encode_large.py --kind if --sub msmarco_full --out-dir msmarco_full_if --fp16
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import torch

from models.inference_free import encode_queries, load_idf
from models.splade import Splade, encode_to_csr, tokenizer_for

DEFAULT = {
    "splade": "naver/splade-cocondenser-ensembledistil",
    "if": "opensearch-project/opensearch-neural-sparse-encoding-doc-v2-distill",
}


@torch.no_grad()
def encode_budget(model, tok, texts, max_len, budget, max_bs, device, fp16):
    """encode_to_csr with batches bounded by a token budget (batch x length <= budget).

    Long documents go in small batches, so the batch x length x vocab activation does not blow up GPU memory
    on the tail of the corpus.
    """
    enc = tok(texts, truncation=True, max_length=max_len)
    ids, att = enc["input_ids"], enc["attention_mask"]
    lens = np.array([len(x) for x in ids])
    order = np.argsort(lens, kind="stable")
    batches, cur, cur_max = [], [], 0
    for j in order:
        m = max(cur_max, lens[j])
        if cur and ((len(cur) + 1) * m > budget or len(cur) >= max_bs):
            batches.append(cur)
            cur, m = [], lens[j]
        cur.append(j)
        cur_max = m
    if cur:
        batches.append(cur)
    use_amp = fp16 and str(device).startswith("cuda")
    rows = []
    for b in batches:
        feats = tok.pad(
            {"input_ids": [ids[j] for j in b], "attention_mask": [att[j] for j in b]}, return_tensors="pt"
        ).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            w = model(feats["input_ids"], feats["attention_mask"])
        w = w.float()
        r, c = torch.nonzero(w > 0, as_tuple=True)
        v = w[r, c]
        rows.append(sp.csr_matrix((v.cpu().numpy(), (r.cpu().numpy(), c.cpu().numpy())), shape=(len(b), w.shape[1])))
        del w, feats
    mat = sp.vstack(rows, format="csr")
    flat = np.concatenate([np.asarray(b) for b in batches])
    return mat[np.argsort(flat)]


def iter_docs(path, shard):
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            buf.append((d.get("title", "") + " " + d["text"]).strip())
            if len(buf) == shard:
                yield buf
                buf = []
    if buf:
        yield buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["splade", "if"], required=True)
    ap.add_argument("--model")
    ap.add_argument("--sub", required=True, help="directory with corpus.jsonl and queries.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", type=int, default=250000)
    ap.add_argument("--batch-size", type=int, default=128, help="maximum batch size")
    ap.add_argument("--token-budget", type=int, default=16384, help="upper bound on batch x length (tokens)")
    ap.add_argument("--max-len-d", type=int, default=None, help="default 256 for splade, 512 for if")
    ap.add_argument("--max-len-q", type=int, default=64)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    model_name = args.model or DEFAULT[args.kind]
    max_len_d = args.max_len_d or (256 if args.kind == "splade" else 512)
    shard_dir = os.path.join(args.out_dir, "shards")
    os.makedirs(shard_dir, exist_ok=True)

    tok = tokenizer_for(model_name)
    model = Splade(model_name).to(args.device).eval()
    vocab = model.mlm.config.vocab_size
    special = np.array(tok.all_special_ids)
    t0, done = time.time(), 0
    for i, texts in enumerate(iter_docs(os.path.join(args.sub, "corpus.jsonl"), args.shard)):
        path = os.path.join(shard_dir, f"{i:04d}.npz")
        if os.path.exists(path):
            done += len(texts)
            continue
        m = encode_budget(model, tok, texts, max_len_d, args.token_budget, args.batch_size, args.device, args.fp16)
        if args.kind == "if":
            m.data[np.isin(m.indices, special)] = 0.0
            m.eliminate_zeros()
        sp.save_npz(path + ".tmp.npz", m, compressed=False)
        os.replace(path + ".tmp.npz", path)
        done += len(texts)
        el = time.time() - t0
        print(f"shard {i}: {done} documents, {m.nnz / m.shape[0]:.1f} nnz/doc, {el / 60:.1f} min elapsed", flush=True)

    parts = sorted(glob.glob(os.path.join(shard_dir, "[0-9][0-9][0-9][0-9].npz")))
    docs = sp.vstack([sp.load_npz(p) for p in parts], format="csr")
    sp.save_npz(os.path.join(args.out_dir, "docs.npz"), docs, compressed=False)
    print(f"docs {docs.shape}, mean nnz {docs.nnz / docs.shape[0]:.1f}", flush=True)
    del docs

    q_texts = []
    with open(os.path.join(args.sub, "queries.jsonl"), encoding="utf-8") as f:
        q_texts = [json.loads(line)["text"] for line in f]
    if args.kind == "splade":
        q = encode_to_csr(model, tok, q_texts, args.max_len_q, args.batch_size, args.device, fp16=args.fp16)
    else:
        idf = load_idf(model_name, tok, vocab)
        q = encode_queries(tok, idf, q_texts, args.max_len_q, vocab)
    sp.save_npz(os.path.join(args.out_dir, "queries.npz"), q)
    print(
        f"queries {q.shape}, mean {q.nnz / q.shape[0]:.1f} terms; total {(time.time() - t0) / 3600:.1f} h", flush=True
    )


if __name__ == "__main__":
    main()
