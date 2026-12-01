"""Lion-SP-1B / AdaSparse-1B loading, layer truncation and batched encoding into scipy CSR."""

import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

LION = "hzeng/Lion-SP-1B-llama3-marco-mntp"
ADA = "Johonson/adasparse-1B"  # AdaSparse-1B: Lion-like model with learned thresholds q_thres / d_thres


def load_lion_sparse(repo):
    """LlamaBiSparse.load_from_lora from the authors' code, minus the access_token argument.

    With transformers 4.43 that argument breaks from_pretrained; the Hugging Face token is taken from HF_TOKEN.
    """
    sys.path.insert(0, os.path.abspath(repo))
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from scaling_retriever.modeling.bidirectional_llama import LlamaBiForMNTP
    from scaling_retriever.modeling.llm_encoder import LlamaBiSparse

    base_name = json.load(open(hf_hub_download(LION, "adapter_config.json")))["base_model_name_or_path"]
    base = LlamaBiForMNTP.from_pretrained(base_name)
    merged = PeftModel.from_pretrained(base, LION).merge_and_unload()
    return LlamaBiSparse(merged)


@torch.no_grad()
def encode_by_budget(model, tok, texts, max_len, budget, device, log_every=0):
    """Encode texts with model.encode in length-sorted batches of at most `budget` tokens (batch x max length)."""
    enc = tok(texts, truncation=True, max_length=max_len)
    ids, att = enc["input_ids"], enc["attention_mask"]
    lens = np.array([len(x) for x in ids])
    order = np.argsort(lens, kind="stable")
    batches, cur, cur_max = [], [], 0
    for j in order:
        m = max(cur_max, lens[j])
        if cur and (len(cur) + 1) * m > budget:
            batches.append(cur)
            cur, m = [], lens[j]
        cur.append(j)
        cur_max = m
    if cur:
        batches.append(cur)
    rows, t0 = [], time.time()
    for bi, b in enumerate(batches):
        f = tok.pad({"input_ids": [ids[j] for j in b], "attention_mask": [att[j] for j in b]}, return_tensors="pt").to(
            device
        )
        w = model.encode(input_ids=f["input_ids"], attention_mask=f["attention_mask"]).float()
        r, c = torch.nonzero(w > 0, as_tuple=True)
        rows.append(
            sp.csr_matrix((w[r, c].cpu().numpy(), (r.cpu().numpy(), c.cpu().numpy())), shape=(len(b), w.shape[1]))
        )
        if log_every and (bi + 1) % log_every == 0:
            done = sum(len(x) for x in batches[: bi + 1])
            print(f"  {done}/{len(texts)}, {(time.time() - t0) / 60:.1f} min elapsed", flush=True)
    mat = sp.vstack(rows, format="csr")
    flat = np.concatenate([np.asarray(b) for b in batches])
    return mat[np.argsort(flat)]


class IdentityLayer(torch.nn.Module):
    """No-op decoder layer, so that a 0-layer student is embeddings -> norm -> head."""

    def forward(self, hidden_states, *args, **kwargs):
        pkv = kwargs.get("past_key_value")
        return (hidden_states, None, pkv) if kwargs.get("output_attentions") else (hidden_states, pkv)


class Enc(torch.nn.Module):
    """Common interface over Lion, AdaSparse and BERT-SPLADE: encode(ids, mask) -> B x V weights."""

    def __init__(self, backend, repo=None, path=None):
        super().__init__()
        self.backend = backend
        self.side = "query"  # ada only: apply q_thres (queries) or d_thres (documents)
        if backend == "lion":
            from transformers import AutoTokenizer

            self.m = load_lion_sparse(repo)
            self.tok = AutoTokenizer.from_pretrained(LION)
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
        elif backend == "ada":
            from transformers import AutoTokenizer

            sys.path.insert(0, os.path.abspath(repo))
            from scaling_retriever.modeling.llm_encoder import LlamaBiSparse

            self.m = LlamaBiSparse.load_from_lora(ADA)
            # With use_bow=True, training returns [weights, word mask] (2 x B x V).
            # The STop regularizer uses the mask.
            self.m.base_model.config.use_bow = False
            self.tok = AutoTokenizer.from_pretrained(ADA)
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
        else:
            from models.splade import Splade, tokenizer_for

            self.m, self.tok = Splade(path), tokenizer_for(path)

    def encode(self, ids, mask):
        if self.backend == "lion":
            return self.m.encode(input_ids=ids, attention_mask=mask)
        if self.backend == "ada":
            r = self.m.encode(input_ids=ids, attention_mask=mask)
            if r.dim() == 1:  # the authors' encode calls squeeze(), which drops the batch dim for a single text
                r = r.unsqueeze(0)
            if getattr(self.m.base_model.config, "load_threshold", False):
                th = self.m.base_model.q_thres if self.side == "query" else self.m.base_model.d_thres
                r = th(r)  # as in the authors' query_encode / doc_encode; soft threshold in training mode
            return r
        return self.m(ids, mask)

    def layers(self):
        return self.m.base_model.model.layers if self.backend in ("lion", "ada") else self.m.mlm.bert.encoder.layer

    def truncate(self, k):
        if self.backend in ("lion", "ada"):
            kept = list(self.m.base_model.model.layers)[:k]
            # At k=0, an identity layer avoids the empty-layer cache error in to_legacy_cache.
            self.m.base_model.model.layers = torch.nn.ModuleList(kept if k > 0 else [IdentityLayer()])
            self.m.base_model.config.num_hidden_layers = max(k, 1)
            self.m.base_model.config.use_cache = False
            self.m.base_model.model.config.use_cache = False
        else:
            self.m.mlm.bert.encoder.layer = torch.nn.ModuleList(list(self.m.mlm.bert.encoder.layer)[:k])
        for p in self.parameters():
            p.requires_grad = False
        for p in self.layers().parameters():
            p.requires_grad = True

    @property
    def vocab(self):
        return self.m.base_model.config.vocab_size if self.backend in ("lion", "ada") else self.m.mlm.config.vocab_size


def enc_texts(model, texts, max_len, bs, device):
    rows = []
    with torch.no_grad():
        for st in range(0, len(texts), bs):
            b = model.tok(
                texts[st : st + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt"
            ).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                w = model.encode(b["input_ids"], b["attention_mask"]).float()
            r, c = torch.nonzero(w > 0, as_tuple=True)
            rows.append(
                sp.csr_matrix(
                    (w[r, c].cpu().numpy(), (r.cpu().numpy(), c.cpu().numpy())), shape=(w.shape[0], w.shape[1])
                )
            )
    return sp.vstack(rows, format="csr")


def load_prep(a):
    """Distillation data written by `lion_distill.py --stage prep`: texts, teacher queries, candidates, docs."""
    texts = json.load(open(os.path.join(a.out, "texts.json"), encoding="utf-8"))
    return (
        texts,
        sp.load_npz(os.path.join(a.out, "teacher_q.npz")).tocsr(),
        np.load(os.path.join(a.out, "cand.npy")),
        sp.load_npz(os.path.join(a.enc, "docs.npz")).tocsr(),
    )
