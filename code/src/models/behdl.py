"""BehDL module: Layer-1 gated SAE, functional loss, and causal/random masking."""
from __future__ import annotations

from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.gated_sae import GatedSAE


class MaskMode(str, Enum):
    RANDOM = "random"
    CAUSAL = "causal"
    MIDDLE = "middle"


class BehDLLayer1(nn.Module):

    def __init__(self, feat_dim: int, n_atoms: int = 32):
        super().__init__()
        self.sae = GatedSAE(feat_dim, n_atoms)

    def forward(self, x: torch.Tensor):
        return self.sae(x)

    def segment_loss(
        self,
        x: torch.Tensor,
        *,
        l1_gate: float = 0.05,
        l2_recon: float = 1.0,
        r_reid: torch.Tensor | None = None,
        y_person: torch.Tensor | None = None,
        lambda_reid: float = 0.0,
    ) -> tuple[torch.Tensor, dict]:
        recon, code, gate = self.sae(x)
        l_recon = F.mse_loss(recon, x)
        l_sparse = gate.mean()
        total = l2_recon * l_recon + l1_gate * l_sparse
        stats = {"recon": float(l_recon.item()), "sparse": float(l_sparse.item())}

        if lambda_reid > 0 and r_reid is not None and y_person is not None:
            logits = r_reid @ code.T if r_reid.shape[0] == code.shape[1] else code
            pass

        return total, stats


def apply_event_mask(
    X: torch.Tensor,
    mask_ratio: float = 0.25,
    mode: MaskMode = MaskMode.RANDOM,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L, d = X.shape
    k = max(1, int(L * mask_ratio))
    mask = torch.zeros(B, L, dtype=torch.bool, device=X.device)

    for b in range(B):
        if mode == MaskMode.CAUSAL:
            idx = torch.arange(L - k, L)
        elif mode == MaskMode.MIDDLE:
            start = (L - k) // 2
            idx = torch.arange(start, start + k)
        else:  # RANDOM
            idx = torch.randperm(L, generator=generator)[:k]
        mask[b, idx] = True

    X_vis = X.clone()
    X_vis[mask.unsqueeze(-1).expand_as(X)] = 0.0
    return X_vis, mask


def reconstruct_from_visible_sae(
    sae: GatedSAE,
    X_vis_flat: torch.Tensor,
) -> torch.Tensor:
    recon, _, _ = sae(X_vis_flat)
    return recon
