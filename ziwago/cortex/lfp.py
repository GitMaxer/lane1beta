"""Ламинарный локальный потенциал поля (LFP) и эфаптическая связь (Ziwago-Prime v3, Уровень 6).

Модельное приближение:
  1. LFP — это не частота спайков, а низкочастотно фильтрованный (τ_LFP ≈ 10 мс)
     токовый proxy, а не калиброванное extracellular voltage. Он строится из
     синаптических токов пирамидальных дендритов и перисоматического торможения:
       I_dipole(i) = I_FF(i) + I_FB(i) - 0.5 · I_inh(i)
  2. Рассчитанный `ephaptic_mv` ограничен ±1.5 мВ и входит в соматическое
     уравнение как `ephaptic_mv * g_l`; фактическое изменение V_s зависит от
     остальных проводимостей и dt. Так как поле обновляется после neuron.step(),
     оно воздействует на следующий кортикальный тик.
"""
from __future__ import annotations

import math
from typing import Dict

import torch


class EphapticLFP:
    """Ламинарный LFP-наблюдатель и генератор эфаптического поля колонки."""

    def __init__(self, n_neurons: int, layer_slices: Dict[str, slice],
                 tau_ms: float = 10.0, ephaptic_gain: float = 0.08):
        self.n = int(n_neurons)
        if self.n <= 0:
            raise ValueError("n_neurons must be positive.")
        tau_value = float(tau_ms)
        if not math.isfinite(tau_value) or tau_value <= 0.0:
            raise ValueError("tau_ms must be finite and positive.")
        gain_value = float(ephaptic_gain)
        if not math.isfinite(gain_value):
            raise ValueError("ephaptic_gain must be finite.")
        normalized_slices: Dict[str, slice] = {}
        for name, layer_slice in layer_slices.items():
            if not isinstance(layer_slice, slice):
                raise TypeError(f"layer slice {name!r} must be a slice.")
            start = 0 if layer_slice.start is None else int(layer_slice.start)
            stop = self.n if layer_slice.stop is None else int(layer_slice.stop)
            if (start < 0 or stop < start or stop > self.n
                    or layer_slice.step not in (None, 1)):
                raise ValueError(f"layer slice {name!r} must be a forward range within the population.")
            normalized_slices[name] = slice(start, stop)
        self.slices = normalized_slices
        self.tau_ms = max(1.0, tau_value)
        self.ephaptic_gain = gain_value
        self.layer_lfp: Dict[str, float] = {k: 0.0 for k in self.slices}
        self.history: Dict[str, list[float]] = {k: [] for k in self.slices}
        self.ephaptic_mv = torch.zeros(1, n_neurons)

    def reset_state(self, batch: int = 1, device=None,
                    dtype: torch.dtype = torch.float32) -> None:
        if int(batch) <= 0:
            raise ValueError("batch must be positive.")
        self.layer_lfp = {k: 0.0 for k in self.slices}
        for k in self.history:
            self.history[k].clear()
        self.ephaptic_mv = torch.zeros(int(batch), self.n, device=device, dtype=dtype)

    def step(self, i_ff: torch.Tensor, i_fb: torch.Tensor,
             i_inh: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
        """Update the current proxy and return a bounded field input [B, N].

        The ±1.5 mV bound applies to this input term; it is not a guaranteed
        soma-voltage displacement after the membrane conductance divider.
        """
        dt_ms = float(dt)
        if not math.isfinite(dt_ms) or dt_ms < 0.0:
            raise ValueError("dt must be finite and nonnegative.")
        tensors = (i_ff, i_fb, i_inh)
        if any(not isinstance(value, torch.Tensor) for value in tensors):
            raise TypeError("LFP currents must be torch tensors.")
        if i_ff.dim() != 2 or i_ff.shape[1] != self.n:
            raise ValueError(f"currents must have shape [B, {self.n}].")
        if not i_ff.is_floating_point():
            raise TypeError("LFP currents must use a floating-point dtype.")
        if any(value.shape != i_ff.shape for value in tensors[1:]):
            raise ValueError("all LFP current tensors must have the same shape.")
        if any(value.device != i_ff.device or value.dtype != i_ff.dtype
               for value in tensors[1:]):
            raise ValueError("all LFP current tensors must share device and dtype.")
        finite_inputs = (torch.isfinite(i_ff).all() & torch.isfinite(i_fb).all()
                         & torch.isfinite(i_inh).all())
        if not bool(finite_inputs.item()):
            raise ValueError("LFP currents must be finite.")
        if not math.isfinite(float(self.tau_ms)) or float(self.tau_ms) <= 0.0:
            raise ValueError("tau_ms state must be finite and positive.")
        if not math.isfinite(float(self.ephaptic_gain)):
            raise ValueError("ephaptic_gain state must be finite.")
        if any(name not in self.layer_lfp or name not in self.history
               for name in self.slices):
            raise ValueError("LFP layer state is incomplete.")
        if any(not isinstance(self.history[name], list) for name in self.slices):
            raise ValueError("LFP history state must contain lists.")
        if any(not math.isfinite(float(self.layer_lfp[name])) for name in self.slices):
            raise ValueError("LFP layer state must be finite.")

        b_sz = i_ff.shape[0]
        if b_sz <= 0:
            raise ValueError("LFP current batch must be nonempty.")
        if dt_ms == 0.0:
            state = self.ephaptic_mv
            if (not isinstance(state, torch.Tensor)
                    or state.shape != (b_sz, self.n)
                    or state.device != i_ff.device or state.dtype != i_ff.dtype):
                raise ValueError("dt=0 requires an LFP state matching the input batch/device/dtype.")
            return state

        dipole = (i_ff + i_fb - 0.5 * i_inh).mean(0)  # [N]
        alpha = math.exp(-dt_ms / self.tau_ms)
        next_layer_lfp: Dict[str, float] = {}
        for name, sl in self.slices.items():
            if sl.stop > sl.start:
                raw = float(dipole[sl].mean().item())
            else:
                raw = 0.0
            val = raw + (self.layer_lfp[name] - raw) * alpha
            if not math.isfinite(val):
                raise ValueError("LFP update produced a non-finite layer value.")
            next_layer_lfp[name] = val

        # Внеклеточный диполь между поверхностными (L23) и глубокими (L5/L6) слоями
        l_sup = next_layer_lfp.get("L23", 0.0)
        l_deep = 0.5 * (next_layer_lfp.get("L5", 0.0) + next_layer_lfp.get("L6", 0.0))
        trans_dipole = l_sup - l_deep

        eph_1d = torch.zeros(self.n, device=i_ff.device, dtype=i_ff.dtype)
        for name, sl in self.slices.items():
            if sl.stop > sl.start:
                local_field = next_layer_lfp[name] + 0.3 * trans_dipole
                eph_1d[sl] = math.tanh(self.ephaptic_gain * local_field) * 1.5
        next_ephaptic_mv = eph_1d.unsqueeze(0).expand(b_sz, -1).contiguous()

        # Commit only after all inputs and derived values have passed validation.
        for name, value in next_layer_lfp.items():
            self.layer_lfp[name] = value
            hist = self.history[name]
            hist.append(value)
            if len(hist) > 256:
                del hist[:len(hist) - 256]
        self.ephaptic_mv = next_ephaptic_mv
        return self.ephaptic_mv

    @torch.no_grad()
    def advance_idle(self, dt: float) -> None:
        """Let laminar field and its ephaptic consequence decay during dormancy."""
        dt_ms = float(dt)
        if not math.isfinite(dt_ms) or dt_ms < 0.0:
            raise ValueError("dt must be finite and nonnegative")
        if dt_ms == 0.0:
            return
        decay = math.exp(-dt_ms / self.tau_ms)
        for name in self.layer_lfp:
            value = float(self.layer_lfp[name]) * decay
            self.layer_lfp[name] = value
            hist = self.history[name]
            hist.append(value)
            if len(hist) > 256:
                del hist[:len(hist) - 256]
        l_sup = self.layer_lfp.get("L23", 0.0)
        l_deep = 0.5 * (self.layer_lfp.get("L5", 0.0)
                        + self.layer_lfp.get("L6", 0.0))
        trans_dipole = l_sup - l_deep
        eph_1d = torch.zeros(self.n, device=self.ephaptic_mv.device,
                            dtype=self.ephaptic_mv.dtype)
        for name, sl in self.slices.items():
            if sl.stop > sl.start:
                field = self.layer_lfp[name] + 0.3 * trans_dipole
                eph_1d[sl] = math.tanh(self.ephaptic_gain * field) * 1.5
        self.ephaptic_mv = eph_1d.unsqueeze(0).expand(
            self.ephaptic_mv.shape[0], -1).contiguous()
