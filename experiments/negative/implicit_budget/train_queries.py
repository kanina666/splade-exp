"""Train-query sample shared by lion_implicit.py and budget_prep.py (same as `lion_distill.py --stage prep`)."""

import json
import os
import zipfile

import numpy as np


def train_qids(sub200k, zip_path, n):
    """n MS MARCO train queries with a positive passage, excluding the subset's dev queries (seed 0).

    Returns the sampled query ids and {query_id: first positive doc_id}.
    """
    dev_ids = {json.loads(l)["_id"] for l in open(os.path.join(sub200k, "queries.jsonl"), encoding="utf-8")}
    with zipfile.ZipFile(zip_path) as z:
        with z.open(next(x for x in z.namelist() if x.endswith("qrels/train.tsv"))) as f:
            next(f)
            pos = {}
            for l in f:
                q, d, sc = l.decode().rstrip("\n").split("\t")[:3]
                if int(sc) > 0:
                    pos.setdefault(q, d)
    train = sorted(set(pos) - dev_ids)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(train), size=min(n, len(train)), replace=False)
    return [train[i] for i in pick], pos
