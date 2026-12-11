"""Gated sparse autoencoder (Rajamanoharan et al., 2024), replacing the softplus DictFactorization baseline."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedSAE(nn.Module):

    def __init__(self, feat_dim: int, n_atoms: int, bias: bool = True):
        super().__init__()
        self.feat_dim = feat_dim
        self.n_atoms = n_atoms
        self.D = nn.Parameter(torch.randn(feat_dim, n_atoms) * (1.0 / feat_dim ** 0.5))
        # encoder: gate + magnitude
        self.W_gate = nn.Linear(feat_dim, n_atoms, bias=True)
        self.W_mag = nn.Linear(feat_dim, n_atoms, bias=True)
        self.bias = nn.Parameter(torch.zeros(feat_dim)) if bias else None
        nn.init.constant_(self.W_gate.bias, -2.0)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gate = torch.sigmoid(self.W_gate(x))
        mag = F.relu(self.W_mag(x))
        code = gate * mag
        return code, gate, mag

    def decode(self, code: torch.Tensor) -> torch.Tensor:
        recon = code @ self.D.T
        if self.bias is not None:
            recon = recon + self.bias
        return recon

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        code, gate, _ = self.encode(x)
        recon = self.decode(code)
        return recon, code, gate

    def loss(
        self,
        x: torch.Tensor,
        *,
        l1_gate: float = 0.05,
        l2_recon: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        recon, code, gate = self.forward(x)
        l_recon = F.mse_loss(recon, x)
        l_sparse = gate.mean()
        total = l2_recon * l_recon + l1_gate * l_sparse
        stats = {
            "recon": float(l_recon.item()),
            "sparse": float(l_sparse.item()),
            "active_atoms": float((gate > 0.5).float().sum(dim=1).mean().item()),
        }
        return total, stats


class TopKSAE(nn.Module):

    def __init__(self, feat_dim: int, n_atoms: int, topk: int = 4):
        super().__init__()
        self.topk = topk
        self.sae = GatedSAE(feat_dim, n_atoms, bias=True)

    def encode_topk(self, x: torch.Tensor) -> torch.Tensor:
        _, code, _ = self.sae.encode(x)
        if self.topk >= code.shape[1]:
            return code
        vals, idx = torch.topk(code, self.topk, dim=-1)
        mask = torch.zeros_like(code)
        mask.scatter_(-1, idx, 1.0)
        return code * mask

    def forward(self, x: torch.Tensor):
        code = self.encode_topk(x)
        recon = self.sae.decode(code)
        return recon, code


class ArchetypalDictionary(nn.Module):

    def __init__(self, n_ref: int, feat_dim: int, n_atoms: int):
        super().__init__()
        self.n_ref = n_ref
        self.alpha = nn.Parameter(torch.zeros(n_atoms, n_ref))  # (K, N_ref)
        self.register_buffer("T_ref", torch.zeros(n_ref, feat_dim))

    def set_reference(self, T_ref: torch.Tensor):
        self.T_ref.copy_(T_ref)

    def get_D(self) -> torch.Tensor:
        """D: (F, K)"""
        w = F.softmax(self.alpha, dim=1)  # (K, N_ref)
        # D[k] = sum_i w[k,i] * T_ref[i]
        D = w @ self.T_ref  # (K, F)
        return D.T  # (F, K)

    def decode(self, code: torch.Tensor) -> torch.Tensor:
        D = self.get_D()
        return code @ D.T
