"""MS MARCO passage subset from the BEIR archive: --n-queries dev queries, all their relevant passages and random
passages up to --n-docs. Writes corpus.jsonl and queries.jsonl (BEIR format) to --out-dir; the ~1 GB archive is
downloaded once to --zip and the corpus is streamed without unpacking.

  python src/data/prepare_msmarco.py --zip /data/$USER/msmarco.zip --out-dir msmarco_200k --n-docs 200000 --n-queries 2000
"""

import argparse
import json
import os
import random
import urllib.request
import zipfile

from utils import load_qrels

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/msmarco.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="msmarco.zip", help="where to download the archive (or where it already is)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-docs", type=int, default=200000)
    ap.add_argument("--n-queries", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not os.path.exists(args.zip):
        print("downloading", URL)
        urllib.request.urlretrieve(URL, args.zip)
    os.makedirs(args.out_dir, exist_ok=True)
    rnd = random.Random(args.seed)

    qrels = load_qrels(args.zip, "dev")
    with zipfile.ZipFile(args.zip) as z:
        names = z.namelist()
        find = lambda suffix: next(n for n in names if n.endswith(suffix))
        qids = sorted(qrels)
        rnd.shuffle(qids)
        qids = set(qids[: args.n_queries])
        relevant = set().union(*(qrels[q] for q in qids))
        if len(relevant) > args.n_docs:
            raise SystemExit(f"{len(relevant)} relevant passages exceed --n-docs")

        n_rand = args.n_docs - len(relevant)
        picked_rel, reservoir, seen = [], [], 0
        with z.open(find("corpus.jsonl")) as f:
            for line in f:
                did = json.loads(line)["_id"]
                if did in relevant:
                    picked_rel.append(line)
                    continue
                seen += 1  # reservoir sampling: uniform n_rand out of all non-relevant passages
                if len(reservoir) < n_rand:
                    reservoir.append(line)
                else:
                    j = rnd.randrange(seen)
                    if j < n_rand:
                        reservoir[j] = line
        docs = picked_rel + reservoir
        rnd.shuffle(docs)
        with open(os.path.join(args.out_dir, "corpus.jsonl"), "wb") as out:
            out.writelines(docs)

        n_q = 0
        with z.open(find("queries.jsonl")) as f, open(os.path.join(args.out_dir, "queries.jsonl"), "wb") as out:
            for line in f:
                if json.loads(line)["_id"] in qids:
                    out.write(line)
                    n_q += 1

    print(
        f"done: {len(docs)} passages ({len(picked_rel)} relevant), {n_q} queries; "
        f"{seen + len(picked_rel)} passages in the full corpus"
    )


if __name__ == "__main__":
    main()
