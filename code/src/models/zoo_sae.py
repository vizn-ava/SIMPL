"""Loading and encoding for the standard SAE families (ReLU, Gated, JumpReLU, BatchTopK), matching scripts/sae_baseline_zoo.py."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ReluSAE(nn.Module):

    def __init__(self, d: int, k: int):
        super().__init__()
        self.enc = nn.Linear(d, k)
        self.D = nn.Parameter(torch.randn(d, k) * (1.0 / d ** 0.5))
        self.b_dec = nn.Parameter(torch.zeros(d))

    def encode(self, x):
        return F.relu(self.enc(x - self.b_dec))


class JumpReluSAE(nn.Module):

    def __init__(self, d: int, k: int):
        super().__init__()
        self.enc = nn.Linear(d, k)
        self.log_theta = nn.Parameter(torch.full((k,), float(np.log(0.1))))
        self.D = nn.Parameter(torch.randn(d, k) * (1.0 / d ** 0.5))
        self.b_dec = nn.Parameter(torch.zeros(d))

    def encode(self, x):
        pre = self.enc(x - self.b_dec)
        return pre * (pre > self.log_theta.exp()).float()


ZOO_KINDS = ("relu", "gated", "jump", "batchtopk")


def load_zoo_model(kind: str, n_proto: int, path, feat_dim: int = 1024):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if kind in ("relu", "batchtopk"):
        m = ReluSAE(feat_dim, n_proto)
    elif kind == "jump":
        m = JumpReluSAE(feat_dim, n_proto)
    elif kind == "gated":
        from src.models.gated_sae import GatedSAE
        m = GatedSAE(feat_dim, n_proto, bias=True)
    else:
        raise ValueError(kind)
    m.load_state_dict(state)
    m.eval()
    return m


@torch.no_grad()
def encode_zoo(model, kind: str, X: np.ndarray, *, in_scale: float = 1.0,
               topk: int = 0, bs: int = 512) -> np.ndarray:
    Xt = F.normalize(torch.tensor(np.asarray(X, np.float32)), dim=1,
                     eps=1e-8) * in_scale
    outs = []
    for i in range(0, len(Xt), bs):
        xb = Xt[i:i + bs]
        if kind == "gated":
            z, _, _ = model.encode(xb)
        else:
            z = model.encode(xb)
        z = z.clamp_min(0)
        if topk and topk < z.shape[1]:
            vals, idx = torch.topk(z, topk, dim=-1)
            mask = torch.zeros_like(z)
            mask.scatter_(-1, idx, 1.0)
            z = z * mask
        w = z / z.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        outs.append(w.numpy())
    return np.concatenate(outs, 0)
