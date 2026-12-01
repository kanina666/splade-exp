"""Lion-SP teacher and compressed query encoders on large corpora (full MS MARCO, BEIR): exact top-100 per query,
computed shard by shard (resumable, splittable across GPUs) without storing full document vectors.
Stages: fetch_beir, queries, docs, rescore (reuse saved pruned shards), merge (MRR@10, nDCG@10, R@100, paired test).

  python src/evaluation/lion_eval_large.py --stage docs --sub msmarco_full --out lion_full --repo scaling-retriever --part 0 --parts 2
  python src/evaluation/lion_eval_large.py --stage merge --sub msmarco_full --out lion_full --base L2_r256
"""

import argparse
import copy
import glob
import gzip
import json
import math
import os
import re
import shutil
import time

import numpy as np
import scipy.sparse as sp

from utils import load_graded_qrels, paired_test, prune_rows, read_jsonl, rr_at_k

TOPK = 100


def doc_text(d):
    return (d.get("title", "") + " " + d["text"]).strip()


def iter_shards(path, size):
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            buf.append(doc_text(json.loads(line)))
            if len(buf) == size:
                yield buf
                buf = []
    if buf:
        yield buf


def stage_fetch_beir(a):
    """BeIR repositories on Hugging Face store files as jsonl, jsonl.gz or parquet; take whichever is present."""
    from huggingface_hub import HfApi, hf_hub_download

    os.makedirs(a.sub, exist_ok=True)
    api = HfApi()

    def find(repo, kind):
        files = api.list_repo_files(repo, repo_type="dataset")
        pick = [f for f in files if re.search(rf"(^|/){kind}[^/]*\.(jsonl|jsonl\.gz|parquet)$", f)]
        if not pick:
            raise RuntimeError(f"no '{kind}' files in {repo}; repository files: {files}")
        pick.sort(key=lambda f: (not f.endswith(".jsonl.gz"), not f.endswith(".jsonl"), f))
        ext = pick[0].split(".", 1)[1] if pick[0].endswith((".jsonl", ".jsonl.gz")) else "parquet"
        return [hf_hub_download(repo, f, repo_type="dataset") for f in pick if f.endswith(ext.split(".")[-1])]

    def records(paths):
        for path in paths:
            if path.endswith(".parquet"):
                import pyarrow.parquet as pq

                for batch in pq.ParquetFile(path).iter_batches(batch_size=10000):
                    for r in batch.to_pylist():
                        yield {k: ("" if v is None else str(v)) for k, v in r.items()}
            else:
                op = gzip.open if path.endswith(".gz") else open
                with op(path, "rt", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            yield json.loads(line)

    qrels_path = hf_hub_download(f"BeIR/{a.beir}-qrels", "test.tsv", repo_type="dataset")
    shutil.copy(qrels_path, os.path.join(a.sub, "qrels.tsv"))
    keep = {l.split("\t")[0] for l in open(qrels_path, encoding="utf-8")}
    nd = 0
    with open(os.path.join(a.sub, "corpus.jsonl"), "w", encoding="utf-8") as out:
        for r in records(find(f"BeIR/{a.beir}", "corpus")):
            out.write(
                json.dumps({"_id": r["_id"], "title": r.get("title", ""), "text": r["text"]}, ensure_ascii=False) + "\n"
            )
            nd += 1
    nq = 0
    with open(os.path.join(a.sub, "queries.jsonl"), "w", encoding="utf-8") as out:
        for r in records(find(f"BeIR/{a.beir}", "queries")):
            if r["_id"] in keep:
                out.write(json.dumps({"_id": r["_id"], "text": r["text"]}, ensure_ascii=False) + "\n")
                nq += 1
    print(f"{a.beir}: {nd} documents, {nq} queries", flush=True)


def load_base(a, device="cuda"):
    import torch

    from models.lion import Enc

    return Enc("lion", a.repo).to(device).eval(), torch


def build_variant(base, name, ddir):
    import torch

    from models.compact import lowrank_head, slice_mlp

    if name == "teacher":
        return base, None
    m = copy.deepcopy(base)
    k = re.fullmatch(r"L(\d+)", name)
    if k:
        cfg, path = {"layers": int(k.group(1)), "head_rank": 0}, os.path.join(ddir, f"student_{name}.pt")
    else:
        cfg = json.load(open(os.path.join(ddir, f"compact_{name}.json")))
        path = os.path.join(ddir, f"compact_{name}.pt")
    m.truncate(cfg["layers"])
    if cfg.get("head_rank"):
        lowrank_head(m, cfg["head_rank"])
    if cfg.get("mlp_idx"):
        slice_mlp(m, cfg["mlp_idx"])
    m.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
    return m.eval(), cfg


def apply_tau(q, cfg):
    """Implicit sparse layer of lion_implicit.py: budget projection or threshold ReLU(u - tau c)."""
    if cfg and cfg.get("proj") == "budget":
        # budget_proj lives in experiments/negative/implicit_budget; the scripts that train such variants
        # put that directory on PYTHONPATH.
        from budget_proj import project_csr

        c = np.load(cfg["cost_file"]) if cfg.get("cost_file") else None
        return project_csr(q, cfg["beta"], c)
    if not cfg or not cfg.get("tau"):
        return q
    c = np.load(cfg["cost_file"]) if cfg.get("cost_file") else np.ones(q.shape[1], dtype=np.float32)
    q = q.tocsr(copy=True)
    q.data = np.maximum(q.data - cfg["tau"] * c[q.indices], 0.0).astype(q.data.dtype)
    q.eliminate_zeros()
    return q


def stage_queries(a):
    from models.lion import enc_texts

    # Keep inactive variants on CPU to limit peak GPU memory.
    base, torch = load_base(a, "cpu")
    texts = [q["text"] for q in read_jsonl(os.path.join(a.sub, "queries.jsonl"))]
    os.makedirs(a.out, exist_ok=True)
    for name in a.variants.split(","):
        out = os.path.join(a.out, f"queries_{name}.npz")
        if os.path.exists(out):
            continue
        m, cfg = build_variant(base, name, a.distill)
        if m is base:  # copy, so that bf16 rounding does not touch the weights the students are built from
            m = copy.deepcopy(base)
        m.to("cuda", dtype=torch.bfloat16)
        q = apply_tau(enc_texts(m, texts, a.max_len_q, a.q_bs, "cuda"), cfg)
        sp.save_npz(out, q)
        print(f"queries {name}: {q.shape[0]}, {q.nnz / q.shape[0]:.0f} terms", flush=True)
        del m
        torch.cuda.empty_cache()


def topk_scores(D, q, torch, device="cuda"):
    """Top-100 rows of shard D (CSR, docs x vocab) for each query of q (CSR): scores and in-shard row numbers."""
    Dt = torch.sparse_csr_tensor(
        torch.as_tensor(D.indptr, dtype=torch.int64),
        torch.as_tensor(D.indices, dtype=torch.int64),
        torch.as_tensor(D.data, dtype=torch.float32),
        size=D.shape,
        device=device,
    )
    k = min(TOPK, D.shape[0])
    vals, idx = [], []
    for st in range(0, q.shape[0], 256):
        qc = torch.as_tensor(q[st : st + 256].toarray(), dtype=torch.float32, device=device)
        v, i = torch.topk(torch.sparse.mm(Dt, qc.T), k, dim=0)
        vals.append(v.T.cpu().numpy())
        idx.append(i.T.cpu().numpy().astype(np.int32))
        del qc
    del Dt
    return np.vstack(vals).astype(np.float32), np.vstack(idx)


def stage_rescore(a):
    import torch

    names = a.variants.split(",")
    queries = {n: sp.load_npz(os.path.join(a.out, f"queries_{n}.npz")).tocsr() for n in names}
    allq = sp.vstack([queries[n] for n in names], format="csr")
    spans, lo = {}, 0
    for n in names:
        spans[n] = (lo, lo + queries[n].shape[0])
        lo += queries[n].shape[0]
    sdir = os.path.join(a.out, "shards")
    os.makedirs(sdir, exist_ok=True)
    if os.path.isdir(a.docs_dir):  # directory of NNNNN.npz shards
        files = sorted(glob.glob(os.path.join(a.docs_dir, "*.npz")))
        parts = [(int(os.path.basename(f)[:-4]), f) for f in files]
        get = lambda f: sp.load_npz(f).tocsr()
    else:  # a single merged file, sliced by --shard
        full = sp.load_npz(a.docs_dir).tocsr()
        parts = [(s, s) for s in range(math.ceil(full.shape[0] / a.shard))]
        get = lambda s: full[s * a.shard : (s + 1) * a.shard]
    t0 = time.time()
    parts = [(s, f) for s, f in parts if s % a.parts == a.part]
    for k, (s, f) in enumerate(parts):
        out = os.path.join(sdir, f"{s:05d}.npz")
        if os.path.exists(out):
            continue
        D = get(f)
        res = {}
        v, i = topk_scores(D, allq, torch, a.device)  # all variants in one matrix: the shard goes to GPU once
        for n, (lo, hi) in spans.items():
            res[f"{n}|{a.keep_label}|v"], res[f"{n}|{a.keep_label}|i"] = v[lo:hi], i[lo:hi] + s * a.shard
        res["nnz"] = np.array([D.nnz, D.shape[0]])
        np.savez(out + ".tmp.npz", **res)
        os.replace(out + ".tmp.npz", out)
        if k == 0 or (k + 1) % 20 == 0 or k + 1 == len(parts):
            el = time.time() - t0
            print(
                f"shard {k + 1}/{len(parts)}, {el / 60:.0f} min, "
                f"~{el / (k + 1) * (len(parts) - k - 1) / 3600:.1f} h left",
                flush=True,
            )


def stage_docs(a):
    from models.lion import encode_by_budget

    base, torch = load_base(a)
    base.m.to(torch.bfloat16)
    names = a.variants.split(",")
    while not all(os.path.exists(os.path.join(a.out, f"queries_{n}.npz")) for n in names):
        print("waiting for query encoding...", flush=True)
        time.sleep(120)
    queries = {}
    for n in names:
        q = sp.load_npz(os.path.join(a.out, f"queries_{n}.npz")).tocsr()
        queries[n] = q
    keeps = [0] + [int(k) for k in a.keeps.split(",")]
    sdir = os.path.join(a.out, "shards")
    kdir = os.path.join(a.out, f"docs_top{a.save_keep}") if a.save_keep else None
    os.makedirs(sdir, exist_ok=True)
    if kdir:
        os.makedirs(kdir, exist_ok=True)

    t0, done = time.time(), 0
    n_total = sum(1 for _ in open(os.path.join(a.sub, "corpus.jsonl"), encoding="utf-8"))
    n_shards = math.ceil(n_total / a.shard)
    mine = [s for s in range(n_shards) if s % a.parts == a.part]
    for s, texts in enumerate(iter_shards(os.path.join(a.sub, "corpus.jsonl"), a.shard)):
        out = os.path.join(sdir, f"{s:05d}.npz")
        if s % a.parts != a.part or os.path.exists(out):
            continue
        D = encode_by_budget(base.m, base.tok, texts, a.max_len, a.budget, "cuda")
        res = {}
        for keep in keeps:
            Dk = D if keep == 0 else prune_rows(D, keep)
            if kdir and keep == a.save_keep:
                sp.save_npz(os.path.join(kdir, f"{s:05d}.npz"), Dk)
            for n, q in queries.items():
                v, i = topk_scores(Dk, q, torch)
                res[f"{n}|{keep}|v"], res[f"{n}|{keep}|i"] = v, i + s * a.shard
        res["nnz"] = np.array([D.nnz, D.shape[0]])
        np.savez(out + ".tmp.npz", **res)
        os.replace(out + ".tmp.npz", out)
        done += 1
        el = time.time() - t0
        left = len([x for x in mine if not os.path.exists(os.path.join(sdir, f"{x:05d}.npz"))])
        print(
            f"shard {s + 1}/{n_shards}: {D.nnz / D.shape[0]:.0f} terms/doc; {el / 60:.0f} min, "
            f"~{el / done * left / 3600:.1f} h left on this GPU",
            flush=True,
        )


def stage_merge(a):
    files = sorted(glob.glob(os.path.join(a.out, "shards", "*.npz")))
    n_total = sum(1 for _ in open(os.path.join(a.sub, "corpus.jsonl"), encoding="utf-8"))
    need = math.ceil(n_total / a.shard)
    if len(files) < need:
        print(f"{len(files)} of {need} shards ready, too early to merge", flush=True)
        return
    doc_ids = [json.loads(l)["_id"] for l in open(os.path.join(a.sub, "corpus.jsonl"), encoding="utf-8")]
    q_ids = [q["_id"] for q in read_jsonl(os.path.join(a.sub, "queries.jsonl"))]
    qrels = load_graded_qrels(a.sub, a.zip)
    parts = [np.load(f) for f in files]
    nnz = sum(p["nnz"][0] for p in parts) / sum(p["nnz"][1] for p in parts)
    keys = sorted({k.rsplit("|", 1)[0] for k in parts[0].files if "|" in k})
    rows, rr_all = [], {}
    for key in keys:
        V = np.concatenate([p[key + "|v"] for p in parts], axis=1)
        I = np.concatenate([p[key + "|i"] for p in parts], axis=1)
        order = np.argsort(-V, axis=1)[:, :TOPK]
        I = np.take_along_axis(I, order, axis=1)
        mrr, ndcg, rec, n, rr_q = 0.0, 0.0, 0.0, 0, []
        for qi, qid in enumerate(q_ids):
            rel = qrels.get(qid)
            if not rel:
                continue
            n += 1
            ranked = [doc_ids[j] for j in I[qi]]
            pos = {d for d, g in rel.items() if g > 0}
            rr = rr_at_k(ranked, pos, 10)
            mrr += rr
            rr_q.append(rr)
            dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(r + 2) for r, d in enumerate(ranked[:10]))
            ideal = sorted(rel.values(), reverse=True)[:10]
            idcg = sum((2**g - 1) / math.log2(r + 2) for r, g in enumerate(ideal))
            ndcg += dcg / idcg if idcg > 0 else 0.0
            rec += len(pos & set(ranked)) / max(1, len(pos))
        rr_all[key] = np.array(rr_q)
        name, keep = key.split("|")
        qf = os.path.join(a.out, f"queries_{name}.npz")
        nq = sp.load_npz(qf) if os.path.exists(qf) else None
        # Preserve the original JSON keys for existing result readers.
        rows.append(
            {
                "термов": round(nq.nnz / nq.shape[0], 1) if nq is not None else None,
                "запрос": name,
                "документы": "все термы" if keep == "0" else f"top-{keep}",
                "MRR@10": round(mrr / n, 4),
                "nDCG@10": round(ndcg / n, 4),
                "R@100": round(rec / n, 4),
                "запросов": n,
            }
        )
    print(f"\n=== {a.name or a.sub}: {n_total} documents, {nnz:.0f} terms/doc (unpruned); exact search ===")
    print(f"{'query':<22} {'documents':<11} {'terms':>7} {'MRR@10':>7} {'nDCG@10':>8} {'R@100':>7}")
    for r in rows:
        docs_label = "all terms" if r["документы"] == "все термы" else r["документы"]
        print(
            f"{r['запрос']:<22} {docs_label:<11} {str(r['термов']):>7} {r['MRR@10']:>7.4f} "
            f"{r['nDCG@10']:>8.4f} {r['R@100']:>7.4f}"
        )
    json.dump(rows, open(os.path.join(a.out, "results.json"), "w"), ensure_ascii=False, indent=1)
    np.savez(os.path.join(a.out, "per_query_rr.npz"), **{k.replace("|", "__"): v for k, v in rr_all.items()})
    if a.base:
        rng = np.random.default_rng(0)
        print(f"\npaired test of MRR@10 against {a.base} (same documents): difference, 95% bootstrap CI, p-value")
        for key, x in rr_all.items():
            name, keep = key.split("|")
            b = rr_all.get(f"{a.base}|{keep}")
            if name == a.base or b is None:
                continue
            d = x - b
            boot, p = paired_test(d, rng, 5000)
            print(
                f"{name:<18} {('all terms' if keep == '0' else 'top-' + keep):<10} {d.mean():+.4f} "
                f"[{np.percentile(boot, 2.5):+.4f}; {np.percentile(boot, 97.5):+.4f}]  p = {p:.3f}",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fetch_beir", "queries", "docs", "rescore", "merge"], required=True)
    ap.add_argument("--sub", required=True, help="directory with corpus.jsonl, queries.jsonl (and qrels.tsv)")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--zip", help="msmarco.zip, for dev qrels when --sub has no qrels.tsv")
    ap.add_argument("--beir", help="BEIR dataset name for fetch_beir (scifact, nfcorpus, arguana, fiqa, scidocs...)")
    ap.add_argument("--repo", default="scaling-retriever")
    ap.add_argument("--distill", help="lion_distill directory with the students")
    ap.add_argument("--variants", default="teacher,L2,L4,L2_r256")
    ap.add_argument("--keeps", default="512,256", help="document pruning levels, besides the unpruned one")
    ap.add_argument("--save-keep", type=int, default=0, help="save documents pruned to N terms")
    ap.add_argument("--shard", type=int, default=50000)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--max-len-q", type=int, default=32)
    ap.add_argument("--budget", type=int, default=4096)
    ap.add_argument("--q-bs", type=int, default=64, help="query encoding batch size (smaller for long queries)")
    ap.add_argument("--name")
    ap.add_argument("--base", help="merge: query variant to run the paired significance test against")
    ap.add_argument("--docs-dir", help="rescore: directory of saved document shards (NNNNN.npz) or a single .npz")
    ap.add_argument("--keep-label", default="512", help="rescore: table label for these documents (top-N pruning)")
    ap.add_argument("--device", default="cuda", help="rescore: cuda or cpu")
    a = ap.parse_args()
    {
        "fetch_beir": stage_fetch_beir,
        "queries": stage_queries,
        "docs": stage_docs,
        "rescore": stage_rescore,
        "merge": stage_merge,
    }[a.stage](a)


if __name__ == "__main__":
    main()
