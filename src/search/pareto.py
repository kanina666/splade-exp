"""Latency-quality Pareto fronts and the plain/adaptive SEISMIC grid shared by pareto_eval.py and rerank_eval.py."""

import numpy as np

# Plain SEISMIC: query_cut x heap_factor. Adaptive SEISMIC: max query_cut x heap_factor x stop_eps x min_terms.
CUTS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
HFS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
A_CUTS = [5, 8, 10, 15, 20, 30]
A_HFS = [0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
A_EPS = [0.0, 0.001, 0.01, 0.02, 0.05, 0.1]
A_MIN = [1, 2, 3]


def front_by_latency(lat, qual):
    """Step front: for each latency, the best quality among configs that are not slower. Returns (lat, qual)."""
    o = np.argsort(lat)
    fl, fq, best = [], [], -np.inf
    for i in o:
        if qual[i] > best + 1e-12:
            fl.append(lat[i])
            fq.append(qual[i])
            best = qual[i]
    return np.array(fl), np.array(fq)


def best_under(fl, fq, budget):
    """Best quality on the front within a latency budget (nan if none)."""
    i = np.searchsorted(fl, budget, side="right") - 1
    return fq[i] if i >= 0 else np.nan
