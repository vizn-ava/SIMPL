"""SIMPL encoder (code name GA-SAE): mirror-descent sparse autoencoder on the simplex.

Encoder: exponentiated-gradient (entropic mirror-descent) steps keep codes on the
probability simplex; top-k sparsification is applied at inference.
Dictionary: unit-norm columns (oblique manifold); gradients are projected onto the
tangent space before each Adam step and columns are re-normalized afterwards."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GASAE(nn.Module):
    def __init__(
        self,
        feat_dim: int = 1024,
        n_proto: int = 64,
        topk: int = 6,
        n_steps: int = 6,
        eta: float = 1.0,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.n_proto = n_proto
        self.topk = topk
        self.n_steps = n_steps
        self.eta = eta
        self.D = nn.Parameter(torch.randn(feat_dim, n_proto) * (1.0 / feat_dim ** 0.5))
        self.init_proj = nn.Linear(feat_dim, n_proto, bias=True)
        self._renorm_D()

    @torch.no_grad()
    def _renorm_D(self):
        self.D.copy_(F.normalize(self.D, dim=0, eps=1e-8))

    def init_from_samples(self, X: torch.Tensor):
        """Initialize dictionary columns from random training samples (unit norm)."""
        n = X.shape[0]
        k = min(self.n_proto, n)
        idx = torch.randperm(n, device=X.device)[:k]
        cols = F.normalize(X[idx], dim=1, eps=1e-8).T  # (F, k)
        with torch.no_grad():
            self.D[:, :k].copy_(cols)
            if k < self.n_proto:
                rest = torch.randn(self.feat_dim, self.n_proto - k, device=X.device)
                self.D[:, k:].copy_(F.normalize(rest, dim=0, eps=1e-8))
            self._renorm_D()

    def encode(self, x: torch.Tensor, sparsify: bool = True) -> torch.Tensor:
        """x: (B, F) L2-normalized → w: (B, K) simplex (optionally top-k)."""
        w = F.softmax(self.init_proj(x), dim=-1)
        for _ in range(self.n_steps):
            # recon residual r = D w - x ; grad_w = D^T r
            recon = w @ self.D.T
            r = recon - x
            g = r @ self.D
            w = w * torch.exp(-self.eta * g)
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        if sparsify and self.topk < self.n_proto:
            vals, idx = torch.topk(w, self.topk, dim=-1)
            mask = torch.zeros_like(w)
            mask.scatter_(-1, idx, 1.0)
            w = w * mask
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return w

    def decode(self, w: torch.Tensor) -> torch.Tensor:
        return w @ self.D.T

    def forward(self, x: torch.Tensor):
        w = self.encode(x, sparsify=True)
        recon = self.decode(w)
        return recon, w

    def loss(self, x: torch.Tensor, entropy_w: float = 0.001, divers_w: float = 0.01):
        # Dense codes during training: train-time top-k makes atoms die early.
        w = self.encode(x, sparsify=False)
        recon = self.decode(w)
        l_recon = (1.0 - (recon * x).sum(dim=-1)).mean()
        ent = -(w * (w + 1e-8).log()).sum(dim=-1).mean()
        # Usage diversity: negative entropy of the batch-mean code; minimizing it spreads
        # usage over all prototypes.
        usage = w.mean(dim=0)
        usage = usage / usage.sum().clamp_min(1e-8)
        divers = (usage * (usage + 1e-8).log()).sum()
        total = l_recon + entropy_w * ent + divers_w * divers
        with torch.no_grad():
            eff = float(torch.exp(-(w * (w + 1e-8).log()).sum(-1)).mean().item())
            mean_dir = F.normalize(x.mean(0, keepdim=True), dim=1)
            base = (1.0 - (mean_dir * x).sum(-1)).mean()
            explained = float(1.0 - l_recon.item() / max(base.item(), 1e-8))
        stats = {
            "recon": float(l_recon.item()),
            "entropy": float(ent.item()),
            "eff_proto": eff,
            "explained_var": explained,
        }
        return total, stats

    def adam_step_oblique(self, opt: torch.optim.Optimizer):
        """Adam step with tangential projection on D columns, then renorm."""
        if self.D.grad is not None:
            with torch.no_grad():
                # D: (F,K), grad same; drop the radial component of each column's gradient
                radial = (self.D.grad * self.D).sum(dim=0, keepdim=True) * self.D
                self.D.grad.sub_(radial)
        opt.step()
        self._renorm_D()


def train_gasae(
    X: torch.Tensor,
    *,
    n_proto: int = 64,
    topk: int = 6,
    n_steps: int = 6,
    eta: float = 1.0,
    epochs: int = 300,
    batch_size: int = 256,
    lr: float = 2e-3,
    entropy_w: float = 0.001,
    divers_w: float = 0.05,
    seed: int = 0,
    device: str | None = None,
    log_every: int = 50,
) -> tuple[GASAE, dict]:
    """X: (N, F) numpy or tensor, will be L2-normalized."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    if not torch.is_tensor(X):
        X = torch.tensor(X, dtype=torch.float32)
    X = F.normalize(X.float(), dim=1, eps=1e-8).to(device)
    model = GASAE(X.shape[1], n_proto, topk, n_steps, eta).to(device)
    model.init_from_samples(X)
    opt = torch.optim.Adam(list(model.parameters()), lr=lr)
    n = X.shape[0]
    history = []
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        total_loss = 0.0
        n_batches = 0
        last_stats = {}
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = X[idx]
            opt.zero_grad()
            loss, stats = model.loss(xb, entropy_w=entropy_w, divers_w=divers_w)
            loss.backward()
            model.adam_step_oblique(opt)
            total_loss += float(loss.item())
            n_batches += 1
            last_stats = stats
        row = {"epoch": ep, "loss": total_loss / max(n_batches, 1), **last_stats}
        history.append(row)
        if ep % log_every == 0 or ep == 1 or ep == epochs:
            print(
                f"  [GA-SAE] ep {ep}/{epochs} loss={row['loss']:.4f} "
                f"recon={row['recon']:.4f} expl={row['explained_var']:.3f} "
                f"eff={row['eff_proto']:.2f}",
                flush=True,
            )
    meta = {
        "n_proto": n_proto, "topk": topk, "n_steps": n_steps, "eta": eta,
        "epochs": epochs, "lr": lr, "entropy_w": entropy_w, "divers_w": divers_w,
        "seed": seed, "n_train": n, "device": device,
        "final": history[-1] if history else {},
    }
    return model.cpu(), meta
