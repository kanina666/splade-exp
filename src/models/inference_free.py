"""Inference-free SPLADE queries (OpenSearch doc-v2-distill): query weight of a token = its IDF from the model's idf.json."""

import json

import numpy as np
import scipy.sparse as sp


def load_idf(model, tok, vocab_size, idf_file=None):
    """IDF vector over the vocabulary; special tokens get 0. idf_file defaults to idf.json of the model repo."""
    if idf_file is None:
        from huggingface_hub import hf_hub_download

        idf_file = hf_hub_download(repo_id=model, filename="idf.json")
    idf = np.zeros(vocab_size, dtype=np.float32)
    for token, w in json.load(open(idf_file, encoding="utf-8")).items():
        idf[tok.convert_tokens_to_ids(token)] = w
    idf[tok.all_special_ids] = 0.0
    return idf


def encode_query(tok, idf, text, max_len):
    """Unique non-special query tokens with positive IDF and their IDF weights."""
    ids = tok(text, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
    u = np.unique(np.asarray(ids, dtype=np.int64))
    v = idf[u]
    keep = v > 0
    return u[keep], v[keep]


def encode_queries(tok, idf, texts, max_len, vocab):
    rows, cols, vals = [], [], []
    for i, t in enumerate(texts):
        c, v = encode_query(tok, idf, t, max_len)
        rows.append(np.full(len(c), i))
        cols.append(c)
        vals.append(v)
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(texts), vocab)
    )
