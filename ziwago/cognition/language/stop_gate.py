"""Independent post-Mesh CONTINUE vs STOP linear population gate (opt-in).

Reads the exact same post-Mesh feature vector as SLL without introducing an
external LLM or post-hoc token mask. Designed to decouple the binary stopping
decision from 50,257-way hypersphere competition (see Wave39 EOS lens & #18).
"""
from __future__ import annotations

import math
import torch


class StopDecisionGate:
    """One-neuron logistic readout separating STOP (y=1) from CONTINUE (y=0)."""

    def __init__(self, d_features: int = 516, *, learning_rate: float = 0.05,
                 temperature: float = 4.0, seed: int = 2026):
        if isinstance(d_features, bool) or not isinstance(d_features, int) or d_features < 1:
            raise ValueError("d_features must be a positive integer")
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature must be finite and positive")
        self.d_features = d_features
        self.learning_rate = float(learning_rate)
        self.temperature = float(temperature)
        gen = torch.Generator().manual_seed(int(seed))
        w = torch.randn(d_features, generator=gen, dtype=torch.float32)
        self.weight = w / w.norm().clamp_min(1e-12)
        self.bias = torch.zeros((), dtype=torch.float32)
        self.updates = 0
        self.pos_updates = 0
        self.neg_updates = 0

    def _check_features(self, features: torch.Tensor) -> torch.Tensor:
        if not isinstance(features, torch.Tensor) or features.ndim != 1 or features.numel() != self.d_features:
            raise ValueError(f"Expected 1D feature vector of length {self.d_features}")
        x = features.detach().to(device=self.weight.device, dtype=torch.float32)
        if not bool(torch.isfinite(x).all()):
            raise ValueError("StopDecisionGate features must be finite")
        return x

    def stop_logit(self, features: torch.Tensor) -> float:
        x = self._check_features(features)
        return float((self.temperature * (x @ self.weight + self.bias)).item())

    def stop_probability(self, features: torch.Tensor) -> float:
        z = self.stop_logit(features)
        if z >= 0.0:
            return 1.0 / (1.0 + math.exp(-z))
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def should_stop(self, features: torch.Tensor, *, threshold: float = 0.5) -> bool:
        if not math.isfinite(threshold) or not 0.0 < threshold < 1.0:
            raise ValueError("threshold must lie in (0, 1)")
        return self.stop_probability(features) >= threshold

    @torch.no_grad()
    def learn(self, features: torch.Tensor, is_stop: bool, *,
              task_modulation: float = 1.0, pos_weight: float = 1.0) -> dict[str, float]:
        if type(is_stop) is not bool:
            raise TypeError("is_stop must be a bool")
        if not math.isfinite(task_modulation) or task_modulation < 0.0:
            raise ValueError("task_modulation must be finite and nonnegative")
        if not math.isfinite(pos_weight) or pos_weight <= 0.0:
            raise ValueError("pos_weight must be finite and positive")
        x = self._check_features(features)
        if float(x.norm()) == 0.0 or task_modulation == 0.0:
            return {"updated": False, "loss": None, "stop_prob": self.stop_probability(x)}
        z = float((self.temperature * (x @ self.weight + self.bias)).item())
        if z >= 0.0:
            p = 1.0 / (1.0 + math.exp(-z))
            loss = (math.log1p(math.exp(-z)) if is_stop else z + math.log1p(math.exp(-z)))
        else:
            ez = math.exp(z)
            p = ez / (1.0 + ez)
            loss = (-z + math.log1p(ez) if is_stop else math.log1p(ez))
        target = 1.0 if is_stop else 0.0
        scale = float(pos_weight) if is_stop else 1.0
        grad_z = (p - target) * scale * self.temperature
        step = self.learning_rate * float(task_modulation)
        self.weight.add_(x, alpha=-step * grad_z)
        wnorm = float(self.weight.norm().item())
        if wnorm > 1e-12:
            self.weight.div_(wnorm)
        self.bias.add_(-step * grad_z)
        self.updates += 1
        if is_stop:
            self.pos_updates += 1
        else:
            self.neg_updates += 1
        return {"updated": True, "loss": float(loss * scale), "stop_prob": float(p)}

    def export_state(self) -> dict[str, object]:
        return {
            "d_features": self.d_features,
            "learning_rate": self.learning_rate,
            "temperature": self.temperature,
            "weight": self.weight.detach().cpu().clone(),
            "bias": self.bias.detach().cpu().clone(),
            "updates": self.updates,
            "pos_updates": self.pos_updates,
            "neg_updates": self.neg_updates,
        }

    def load_state(self, state: dict[str, object]) -> None:
        if state.get("d_features") != self.d_features:
            raise ValueError("Incompatible StopDecisionGate width")
        w, b = state.get("weight"), state.get("bias")
        if (not isinstance(w, torch.Tensor) or tuple(w.shape) != (self.d_features,)
                or not isinstance(b, torch.Tensor) or b.numel() != 1
                or not bool(torch.isfinite(w).all() and torch.isfinite(b).all())):
            raise ValueError("Invalid StopDecisionGate weights")
        self.weight.copy_(w.to(device=self.weight.device, dtype=torch.float32))
        self.bias.copy_(b.to(device=self.bias.device, dtype=torch.float32).reshape(()))
        self.learning_rate = float(state["learning_rate"])
        self.temperature = float(state["temperature"])
        self.updates = int(state["updates"])
        self.pos_updates = int(state["pos_updates"])
        self.neg_updates = int(state["neg_updates"])
