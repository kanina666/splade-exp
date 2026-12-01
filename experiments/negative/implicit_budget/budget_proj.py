"""Implicit sparse layer with a budget: projection onto a weighted simplex,
w(u) = argmin_{w >= 0} 1/2 ||w - u||^2 s.t. c^T w <= beta * c^T u_+, solved in closed form w_i = max(u_i - theta c_i, 0)
with theta found by sorting u_i / c_i (as in simplex projection, Duchi et al. 2008).
"""

import numpy as np


def theta_np(u, c, B):
    """theta for a single vector (u > 0, c > 0, arrays of equal length)."""
    if (c * u).sum() <= B:
        return 0.0
    r = u / c
    o = np.argsort(-r)
    cu, c2 = np.cumsum((c * u)[o]), np.cumsum((c * c)[o])
    th = (cu - B) / c2
    m = int(np.sum(r[o] > th))  # the condition holds on a prefix
    return float(max(th[m - 1], 0.0))


def project_csr(q, beta, cost=None):
    """Apply the projection to every row of a scipy CSR query matrix."""
    q = q.tocsr(copy=True)
    for i in range(q.shape[0]):
        s, e = q.indptr[i], q.indptr[i + 1]
        if e == s:
            continue
        u = np.maximum(q.data[s:e].astype(np.float64), 0.0)
        c = np.ones_like(u) if cost is None else cost[q.indices[s:e]].astype(np.float64)
        th = theta_np(u, c, beta * float((c * u).sum()))
        q.data[s:e] = np.maximum(u - th * c, 0.0)
    q.eliminate_zeros()
    return q


def project_torch(u, beta, c):
    """Batched projection with gradient: u [B, V] (>= 0 after the head activation), c [V] > 0.

    The active set S is found without gradient; theta is then recomputed on S with gradient, which gives the
    implicit-function derivative dw_S/du_S = I - c_S c_S^T / ||c_S||^2.
    """
    import torch

    u = u.clamp_min(0.0)
    with torch.no_grad():
        B = beta * (u * c).sum(1, keepdim=True)
        r = u / c
        rs, o = torch.sort(r, dim=1, descending=True)
        cs = c.expand_as(u).gather(1, o)
        cu, c2 = torch.cumsum(cs * rs * cs, 1), torch.cumsum(cs * cs, 1)
        th = (cu - B) / c2
        m = (rs > th).sum(1, keepdim=True).clamp_min(1)
        th0 = th.gather(1, m - 1).clamp_min(0.0)
        S = (r > th0).float()
    B = beta * (u * c).sum(1, keepdim=True)  # the budget depends on u, so it carries gradient too
    th_g = ((S * c * u).sum(1, keepdim=True) - B) / (S * c * c).sum(1, keepdim=True).clamp_min(1e-12)
    th_g = th_g.clamp_min(0.0)
    return (u - th_g * c).clamp_min(0.0) * S
