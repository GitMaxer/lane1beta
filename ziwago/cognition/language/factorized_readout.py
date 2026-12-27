"""Opt-in 2-stage factorized linear spike readout (cluster x within-cluster token).

Solves the S^515 hypersphere crowding ceiling (CE_min >= 8.59 at beta=1 over
50,257 unit-sphere columns) while keeping the decoder purely linear on the
exact same post-Mesh feature vector — no external LLM or hidden template table.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


class FactorizedSpikeReadout:
    """Two-level cosine readout: ``log P(t|x) = log P(c(t)|x) + log P(t|c(t),x)``."""

    def __init__(self, d_features: int = 516, n_vocab: int = 50257,
                 n_clusters: int = 256, *,
                 cluster_scale: float = 6.0,
                 token_scale: float = 6.0,
                 learning_rate: float = 0.05,
                 seed: int = 2026):
        for name, val in (("d_features", d_features), ("n_vocab", n_vocab), ("n_clusters", n_clusters)):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive integer")
        if n_clusters > n_vocab:
            raise ValueError("n_clusters cannot exceed n_vocab")
        for name, val in (("cluster_scale", cluster_scale), ("token_scale", token_scale), ("learning_rate", learning_rate)):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        self.d_features = d_features
        self.n_vocab = n_vocab
        self.n_clusters = n_clusters
        self.cluster_scale = float(cluster_scale)
        self.token_scale = float(token_scale)
        self.learning_rate = float(learning_rate)
        self.cluster_size = math.ceil(n_vocab / n_clusters)

        gen = torch.Generator().manual_seed(int(seed))
        wc = torch.randn(d_features, n_clusters, generator=gen, dtype=torch.float32)
        self.w_cluster = wc / wc.norm(dim=0, keepdim=True).clamp_min(1e-12)
        wt = torch.randn(d_features, n_vocab, generator=gen, dtype=torch.float32)
        self.w_token = wt / wt.norm(dim=0, keepdim=True).clamp_min(1e-12)
        self.updates = 0

    def cluster_of(self, token_id: int) -> tuple[int, int]:
        if isinstance(token_id, bool) or not isinstance(token_id, int) or not 0 <= token_id < self.n_vocab:
            raise ValueError(f"token_id must lie in [0, {self.n_vocab})")
        cid = token_id // self.cluster_size
        return cid, token_id - cid * self.cluster_size

    def cluster_bounds(self, cluster_id: int) -> tuple[int, int]:
        if isinstance(cluster_id, bool) or not isinstance(cluster_id, int) or not 0 <= cluster_id < self.n_clusters:
            raise ValueError(f"cluster_id must lie in [0, {self.n_clusters})")
        lo = cluster_id * self.cluster_size
        hi = min(self.n_vocab, lo + self.cluster_size)
        return lo, hi

    def _check_x(self, features: torch.Tensor) -> torch.Tensor:
        if not isinstance(features, torch.Tensor) or features.ndim != 1 or features.numel() != self.d_features:
            raise ValueError(f"Expected 1D feature vector of length {self.d_features}")
        x = features.detach().to(device=self.w_cluster.device, dtype=torch.float32)
        if not bool(torch.isfinite(x).all()):
            raise ValueError("Features must be finite")
        return x

    def log_prob_token(self, features: torch.Tensor, token_id: int) -> float:
        x = self._check_x(features)
        cid, local_idx = self.cluster_of(token_id)
        lo, hi = self.cluster_bounds(cid)
        c_logits = self.cluster_scale * (x @ self.w_cluster)
        t_logits = self.token_scale * (x @ self.w_token[:, lo:hi])
        log_pc = float(F.log_softmax(c_logits, dim=0)[cid].item())
        log_pt = float(F.log_softmax(t_logits, dim=0)[local_idx].item())
        return log_pc + log_pt

    def full_log_probs(self, features: torch.Tensor) -> torch.Tensor:
        x = self._check_x(features)
        c_logp = F.log_softmax(self.cluster_scale * (x @ self.w_cluster), dim=0)
        out = x.new_empty(self.n_vocab)
        for cid in range(self.n_clusters):
            lo, hi = self.cluster_bounds(cid)
            if lo >= hi:
                continue
            out[lo:hi] = c_logp[cid] + F.log_softmax(self.token_scale * (x @ self.w_token[:, lo:hi]), dim=0)
        return out

    @torch.no_grad()
    def learn(self, features: torch.Tensor, target_token: int, *,
              task_modulation: float = 1.0) -> dict[str, float]:
        if not math.isfinite(task_modulation) or task_modulation < 0.0:
            raise ValueError("task_modulation must be finite and nonnegative")
        x = self._check_x(features)
        if float(x.norm()) == 0.0 or task_modulation == 0.0:
            return {"updated": False, "loss": None}
        cid, local_idx = self.cluster_of(target_token)
        lo, hi = self.cluster_bounds(cid)

        c_logits = self.cluster_scale * (x @ self.w_cluster)
        c_logp = F.log_softmax(c_logits, dim=0)
        c_err = -c_logp.exp()
        c_err[cid] += 1.0

        t_slice = self.w_token[:, lo:hi]
        t_logits = self.token_scale * (x @ t_slice)
        t_logp = F.log_softmax(t_logits, dim=0)
        t_err = -t_logp.exp()
        t_err[local_idx] += 1.0

        loss = float(-(c_logp[cid] + t_logp[local_idx]).item())
        step = self.learning_rate * float(task_modulation)

        self.w_cluster.add_(torch.outer(x, c_err), alpha=step * self.cluster_scale)
        cnorm = self.w_cluster.norm(dim=0, keepdim=True).clamp_min(1e-12)
        self.w_cluster.div_(cnorm)

        t_slice.add_(torch.outer(x, t_err), alpha=step * self.token_scale)
        tnorm = t_slice.norm(dim=0, keepdim=True).clamp_min(1e-12)
        t_slice.div_(tnorm)

        self.updates += 1
        return {"updated": True, "loss": loss, "cluster_loss": float(-c_logp[cid].item()), "token_loss": float(-t_logp[local_idx].item())}

    def export_state(self) -> dict[str, object]:
        return {
            "d_features": self.d_features,
            "n_vocab": self.n_vocab,
            "n_clusters": self.n_clusters,
            "cluster_scale": self.cluster_scale,
            "token_scale": self.token_scale,
            "learning_rate": self.learning_rate,
            "w_cluster": self.w_cluster.detach().cpu().clone(),
            "w_token": self.w_token.detach().cpu().clone(),
            "updates": self.updates,
        }

    def load_state(self, state: dict[str, object]) -> None:
        if (state.get("d_features") != self.d_features
                or state.get("n_vocab") != self.n_vocab
                or state.get("n_clusters") != self.n_clusters):
            raise ValueError("Incompatible FactorizedSpikeReadout geometry")
        wc, wt = state.get("w_cluster"), state.get("w_token")
        if (not isinstance(wc, torch.Tensor) or tuple(wc.shape) != (self.d_features, self.n_clusters)
                or not isinstance(wt, torch.Tensor) or tuple(wt.shape) != (self.d_features, self.n_vocab)
                or not bool(torch.isfinite(wc).all() and torch.isfinite(wt).all())):
            raise ValueError("Invalid FactorizedSpikeReadout weights")
        self.w_cluster.copy_(wc.to(device=self.w_cluster.device, dtype=torch.float32))
        self.w_token.copy_(wt.to(device=self.w_token.device, dtype=torch.float32))
        self.cluster_scale = float(state["cluster_scale"])
        self.token_scale = float(state["token_scale"])
        self.learning_rate = float(state["learning_rate"])
        self.updates = int(state["updates"])
