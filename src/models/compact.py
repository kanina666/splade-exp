"""Compact query encoders: truncated layers, low-rank vocabulary head and pruned MLP width."""

import torch

from models.lion import Enc


def head_module(m):
    return (m.m.base_model, "lm_head") if m.backend in ("lion", "ada") else (m.m.mlm.cls.predictions, "decoder")


def lowrank_head(m, r):
    """Replace the hidden -> vocab head by hidden -> r -> vocab, initialised by truncated SVD.

    Returns the share of the head's spectral energy kept at rank r.
    """
    parent, attr = head_module(m)
    lin = getattr(parent, attr)
    W = lin.weight.detach().float()  # V x H
    U, S, Vh = torch.linalg.svd(W.to("cuda" if torch.cuda.is_available() else "cpu"), full_matrices=False)
    first = torch.nn.Linear(W.shape[1], r, bias=False)
    second = torch.nn.Linear(r, W.shape[0], bias=lin.bias is not None)
    with torch.no_grad():
        first.weight.copy_(Vh[:r].cpu())
        second.weight.copy_((U[:, :r] * S[:r]).cpu())
        if lin.bias is not None:
            second.bias.copy_(lin.bias)
    kept = float((S[:r] ** 2).sum() / (S**2).sum())
    setattr(parent, attr, torch.nn.Sequential(first, second))
    for p in getattr(parent, attr).parameters():
        p.requires_grad = True
    return kept


def slice_mlp(m, mlp_idx):
    """Keep only neurons mlp_idx[i] in the MLP of layer i.

    Llama MLP is down(silu(gate(x)) * up(x)): outputs of gate/up and inputs of down are sliced.
    """
    for layer, idx in zip(m.layers(), mlp_idx):
        if idx is None:
            continue
        idx = torch.as_tensor(idx, dtype=torch.long)
        mlp = layer.mlp
        for name in ("gate_proj", "up_proj"):
            lin = getattr(mlp, name)
            new = torch.nn.Linear(lin.in_features, len(idx), bias=lin.bias is not None, dtype=lin.weight.dtype)
            with torch.no_grad():
                new.weight.copy_(lin.weight[idx])
                if lin.bias is not None:
                    new.bias.copy_(lin.bias[idx])
            setattr(mlp, name, new)
        lin = mlp.down_proj
        new = torch.nn.Linear(len(idx), lin.out_features, bias=lin.bias is not None, dtype=lin.weight.dtype)
        with torch.no_grad():
            new.weight.copy_(lin.weight[:, idx])
            if lin.bias is not None:
                new.bias.copy_(lin.bias)
        mlp.down_proj = new
        if hasattr(mlp, "intermediate_size"):
            mlp.intermediate_size = len(idx)
        for prm in mlp.parameters():
            prm.requires_grad = True


def build(a, cfg):
    m = Enc(a.backend, a.repo, a.model)
    m.truncate(cfg["layers"])
    kept = lowrank_head(m, cfg["head_rank"]) if cfg["head_rank"] else 1.0
    if cfg.get("mlp_idx"):
        slice_mlp(m, cfg["mlp_idx"])
    return m, kept
