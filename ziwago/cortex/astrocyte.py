"""Астроцитарный микродомен (REGENESIS, Закон 4).

Трёхсторонний синапс: астроцит интегрирует спайковую и NE-активность
микродомена в медленную Ca²⁺-динамику (τ≈2.5 с) с латеральной щелевой
диффузией. Глиотрансмиттер мультипликативно модулирует stp_gain реальных
синапсов L4→L2/3 (пресинаптическое высвобождение) и сдвигает кальциевый
порог плато дендрита — прямое действие на физику связей, а не канал
декодера.
"""
from __future__ import annotations

import math
import torch


class AstrocyteMicrodomain:
    """Медленная Ca²⁺-интеграция зоны → stp_gain и θ_Ca модуляция."""

    def __init__(self, n_neurons: int, tau_ca: float = 2500.0,
                 gamma_gli: float = 0.65, theta_ca: float = 0.20,
                 diffusion: float = 0.05, ne_boost: float = 1.5):
        self.n = n_neurons
        self.tau_ca = float(tau_ca)
        if not math.isfinite(self.tau_ca) or self.tau_ca <= 0.0:
            raise ValueError("tau_ca must be finite and positive.")
        if not math.isfinite(float(diffusion)) or float(diffusion) < 0.0:
            raise ValueError("diffusion must be finite and nonnegative.")
        if not math.isfinite(float(theta_ca)) or float(theta_ca) <= 0.0:
            raise ValueError("theta_ca must be finite and positive.")
        if not math.isfinite(float(gamma_gli)) or float(gamma_gli) < 0.0:
            raise ValueError("gamma_gli must be finite and nonnegative.")
        if not math.isfinite(float(ne_boost)):
            raise ValueError("ne_boost must be finite.")
        self.decay = math.exp(-1.0 / self.tau_ca)  # nominal one-ms decay, retained for telemetry
        self.gamma_gli = gamma_gli
        self.theta_ca = theta_ca
        self.diffusion = diffusion
        self.ne_boost = ne_boost
        self.reset_state(1)

    def reset_state(self, batch: int = 1, device=None, dtype=torch.float32):
        self.ca = torch.zeros(batch, self.n, device=device, dtype=dtype)

    def migrate_restored_state(self) -> dict[str, object]:
        """Materialize integration parameters missing from older object snapshots."""
        migrated: dict[str, object] = {}
        if not hasattr(self, "tau_ca"):
            decay = float(getattr(self, "decay", 0.0))
            tau = -1.0 / math.log(decay) if 0.0 < decay < 1.0 else 2500.0
            self.tau_ca = tau
            migrated["tau_ca"] = {"value": tau, "source": "legacy_decay" if 0.0 < decay < 1.0 else "runtime_default"}
        if not hasattr(self, "decay"):
            self.decay = math.exp(-1.0 / float(self.tau_ca))
            migrated["decay"] = {"value": self.decay, "source": "tau_ca"}
        if not hasattr(self, "diffusion"):
            self.diffusion = 0.05
            migrated["diffusion"] = {"value": self.diffusion, "source": "runtime_default"}
        return migrated

    # ------------------------------------------------------------------
    def step(self, spikes: torch.Tensor, ne: float = 0.0,
             dt: float = 1.0) -> torch.Tensor:
        """spikes [B,N] → gliotransmitter gate [N] ∈ [1, 1.5]."""
        dt_ms = float(dt)
        if not math.isfinite(dt_ms) or dt_ms < 0.0:
            raise ValueError("dt must be finite and nonnegative.")
        ne_value = float(ne)
        if not math.isfinite(ne_value):
            raise ValueError("ne must be finite.")
        if not hasattr(self, "tau_ca") or not hasattr(self, "diffusion"):
            self.migrate_restored_state()
        if not math.isfinite(float(self.tau_ca)) or float(self.tau_ca) <= 0.0:
            raise ValueError("restored tau_ca must be finite and positive.")
        if not math.isfinite(float(self.diffusion)) or float(self.diffusion) < 0.0:
            raise ValueError("restored diffusion must be finite and nonnegative.")
        if spikes.dim() == 1:
            spikes = spikes.unsqueeze(0)
        if spikes.dim() != 2 or spikes.shape[1] != self.n:
            raise ValueError(f"spikes must have shape [B, {self.n}].")
        if not bool(torch.isfinite(spikes).all()):
            raise ValueError("spikes must be finite.")
        if (self.ca is None or self.ca.shape[0] != spikes.shape[0]
                or self.ca.device != spikes.device or self.ca.dtype != spikes.dtype):
            self.reset_state(spikes.shape[0], device=spikes.device, dtype=spikes.dtype)
        drive = (0.35 + self.ne_boost * ne_value) * spikes
        if self.n > 2:
            # Zero-flux (reflecting) boundaries avoid coupling the first and
            # last units of a linear microdomain through an artificial wrap.
            left = torch.cat((self.ca[..., :1], self.ca[..., :-1]), dim=-1)
            right = torch.cat((self.ca[..., 1:], self.ca[..., -1:]), dim=-1)
            lap = 0.5 * (left + right) - self.ca
        else:
            lap = torch.zeros_like(self.ca)
        decay = math.exp(-dt_ms / self.tau_ca)
        diffusion_fraction = -math.expm1(-float(self.diffusion) * dt_ms)
        self.ca = (decay * (self.ca + diffusion_fraction * lap)
                   + (1.0 - decay) * drive * 50.0).clamp(0.0, 2.0)
        return self.current_gate()

    def current_gate(self) -> torch.Tensor | float:
        """Return the synaptic gate implied by the currently stored Ca field."""
        if self.ca is None:
            return 1.0
        glio = torch.tanh(self.ca / max(1e-6, self.theta_ca))
        return (1.0 + self.gamma_gli * glio).clamp(1.0, 1.5)   # [B,N]

    @torch.no_grad()
    def advance_idle(self, dt_ms: float) -> None:
        """Advance the astrocytic calcium microdomain without new spikes."""
        dt = float(dt_ms)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("dt_ms must be finite and nonnegative")
        if dt == 0.0 or self.ca is None:
            return
        decay = math.exp(-dt / float(self.tau_ca))
        if self.n > 2 and self.diffusion > 0.0:
            left = torch.cat((self.ca[..., :1], self.ca[..., :-1]), dim=-1)
            right = torch.cat((self.ca[..., 1:], self.ca[..., -1:]), dim=-1)
            lap = 0.5 * (left + right) - self.ca
            diffusion_fraction = -math.expm1(-float(self.diffusion) * dt)
            self.ca = (decay * (self.ca + diffusion_fraction * lap)).clamp(0.0, 2.0)
        else:
            self.ca = (self.ca * decay).clamp(0.0, 2.0)

    @torch.no_grad()
    def coagonist_occupancy(self, atp: float, idle_dt_ms: float = 0.0) -> float:
        """Experimental bounded read of the existing Ca owner, no new pool.

        Project the same silent rehydration as the column before reading a
        dormant zone. Local fractional ATP is the previously owned pool.
        This normalized Ca*ATP co-agonist hypothesis is not a calibrated
        D-serine concentration and never mutates astrocytic state.
        """
        from copy import copy
        if not math.isfinite(atp) or not 0 <= atp <= 1:
            raise ValueError("glial ATP must be in [0,1]")
        if (not math.isfinite(idle_dt_ms) or idle_dt_ms < 0
                or not math.isfinite(float(self.tau_ca)) or self.tau_ca <= 0
                or not math.isfinite(float(self.diffusion)) or self.diffusion < 0):
            raise ValueError("invalid glial idle projection")
        ca = self.ca
        if (not torch.is_tensor(ca) or ca.layout != torch.strided
                or not ca.is_floating_point() or ca.shape != (1, self.n)
                or not bool((torch.isfinite(ca) & (ca >= 0) & (ca <= 2)).all())):
            raise ValueError("invalid glial Ca owner")
        shadow = copy(self)
        shadow.ca = ca.detach().clone()
        shadow.advance_idle(idle_dt_ms)
        return float(shadow.ca.mean()) * 0.5 * atp

    def theta_ca_shift(self) -> float:
        """Сдвиг θ_Ca плато дендрита: активный астроцит облегчает
        Ca-плато → расширяет LTP-окно (D-серин из глии). Возвращается один
        скаляр на всю колонку — локальная неоднородность Ca здесь сводится к среднему.
        При максимальном Ca=2 сдвиг достигает −8 мВ."""
        if self.ca is None:
            return 0.0
        return -4.0 * float(self.ca.mean())

    def apply_theta_ca_shift(self, dendrite) -> float:
        """Применить текущий сдвиг к реальному порогу дендритного дерева."""
        shift = self.theta_ca_shift()
        apply_shift = getattr(dendrite, "apply_theta_ca_shift", None)
        if not callable(apply_shift):
            raise TypeError("dendrite must provide apply_theta_ca_shift(shift).")
        apply_shift(shift)
        return shift

    def apply_to_synapses(self, synapses, gate: torch.Tensor | float) -> int:
        """Установить текущий глиотрансмиттерный gain на переданных синапсах."""
        if torch.is_tensor(gate):
            if gate.numel() == 0:
                raise ValueError("gate must be nonempty and finite.")
            gain = float(gate.detach().float().mean().item())
            if not math.isfinite(gain):
                raise ValueError("gate must be nonempty and finite.")
        else:
            gain = float(gate)
            if not math.isfinite(gain):
                raise ValueError("gate must be finite.")
        touched = 0
        for synapse in synapses:
            setter = getattr(synapse, "set_stp_gain", None)
            if not callable(setter):
                raise TypeError("each synapse must provide set_stp_gain(value).")
            setter(gain)
            touched += 1
        return touched
