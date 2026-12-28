"""Базальные ганглии (§II.3.3): последовательный DDM + Go/NoGo/STN + TD-RPE.

Экземпляр представляет одного агента и принимает один кортикальный контекст
за вызов. Для батчей разных агентов нужны отдельные экземпляры: аккумулятор,
eligibility и TD-состояние являются динамическим состоянием конкретного агента.

DDM-выбор:
  dx_i/dt = (w_Go,i - w_NoGo,i)·I_ctx - leak·x_i + ξ
  a(t)    = a_0 + k_STN·H(softmax(v)) - α_OX·OX + α_ADO·ADO + 5-HT·θ_HT
  Первый x_i > a(t) → действие; затем аккумулятор сбрасывается.

Обучение (Frank 2005):
  δ = r + γ·V(s') - V(s)                    — TD-ошибка → фазический DA
  Δw_Go   = α·δ·e_pre·[D1]                  — выбранная строка действия
  Δw_NoGo = α·(-δ)·e_pre·[D2]
"""
from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass
from typing import Optional

import torch

from ..config import BasalGangliaCfg
from ..core.local_rng import randn_like


@dataclass
class BGOut:
    action: torch.Tensor      # [1], выбранный индекс или -1, на устройстве ctx
    decided: bool
    decision_ms: float        # длительность текущего выбора (до решения или commit)
    conflict: float
    threshold: float
    value: torch.Tensor       # [1], скаляр V(s) критика на устройстве ctx


class BasalGanglia:
    """Последовательный Go/NoGo DDM + STN + TD-критик для одного агента."""

    def __init__(self, cfg: BasalGangliaCfg, seed: int = 0):
        if cfg.n_actions < 2:
            raise ValueError("BasalGangliaCfg.n_actions must be at least 2")
        if cfg.weight_min >= cfg.weight_max:
            raise ValueError("Basal ganglia weight_min must be below weight_max")
        if not math.isfinite(cfg.eligibility_tau_ms) or cfg.eligibility_tau_ms <= 0.0:
            raise ValueError("eligibility_tau_ms must be finite and positive")

        self.cfg = cfg
        self._seed = int(seed)
        self._noise_seed = self._seed + 23
        self._noise_streams = {}
        g = torch.Generator(device="cpu").manual_seed(self._seed)
        self.w_go = torch.randn(cfg.n_actions, cfg.n_actions, generator=g) * 0.1
        self.w_nogo = torch.randn(cfg.n_actions, cfg.n_actions, generator=g) * 0.1
        self.w_v = torch.zeros(cfg.n_actions)   # критик V(s)
        self.acc = torch.zeros(cfg.n_actions)
        self.e_pre = torch.zeros(cfg.n_actions) # eligibility след
        self.v_prev = 0.0
        self._context_dim: Optional[int] = None
        self._pending_ms = 0.0
        self._last_action: Optional[int] = None

    @staticmethod
    def _validate_context(ctx: torch.Tensor) -> torch.Tensor:
        """Validate one context without allocating or moving the owner state."""
        if not torch.is_tensor(ctx):
            raise TypeError("ctx must be a torch.Tensor")
        if ctx.ndim == 1:
            ctx = ctx.unsqueeze(0)
        if ctx.ndim != 2 or ctx.shape[0] != 1:
            raise ValueError(
                "BasalGanglia is stateful per agent; ctx must have shape [N] or [1, N]"
            )
        if not ctx.is_floating_point():
            raise TypeError("ctx must use a floating-point dtype")
        if ctx.shape[-1] <= 0 or not bool(torch.isfinite(ctx).all()):
            raise ValueError("ctx must be non-empty and finite")
        return ctx

    def _prepare_context(self, ctx: torch.Tensor) -> torch.Tensor:
        """Validate one context and align state/weights to its device and dtype."""
        ctx = self._validate_context(ctx)
        context_dim = int(ctx.shape[-1])
        if self._context_dim is None:
            if context_dim != self.w_go.shape[1]:
                # A context width is not known at construction. Reinitialize once
                # from the caller's seed; never silently discard learned weights later.
                g = torch.Generator(device="cpu").manual_seed(self._seed)
                self.w_go = torch.randn(
                    self.cfg.n_actions, context_dim, generator=g
                ) * 0.1
                self.w_nogo = torch.randn(
                    self.cfg.n_actions, context_dim, generator=g
                ) * 0.1
            self.w_v = torch.zeros(context_dim)
            self.e_pre = torch.zeros(context_dim)
            self._context_dim = context_dim
        elif context_dim != self._context_dim:
            raise ValueError(
                f"context width changed from {self._context_dim} to {context_dim}; "
                "refusing to discard learned basal-ganglia weights"
            )

        device, dtype = ctx.device, ctx.dtype
        self.w_go = self.w_go.to(device=device, dtype=dtype)
        self.w_nogo = self.w_nogo.to(device=device, dtype=dtype)
        self.w_v = self.w_v.to(device=device, dtype=dtype)
        self.acc = self.acc.to(device=device, dtype=dtype)
        self.e_pre = self.e_pre.to(device=device, dtype=dtype)
        return ctx

    @staticmethod
    def _conflict(v: torch.Tensor) -> float:
        if v.ndim != 1 or v.numel() < 2:
            raise ValueError("conflict requires a 1-D vector with at least two actions")
        p = torch.softmax(v * 4.0, dim=-1)
        entropy = -(p * p.clamp_min(1e-8).log()).sum()
        return float((entropy / math.log(float(v.numel()))).item())

    def threshold(self, v: torch.Tensor, ox: float, ado: float,
                  ht: float, meta_boost: float = 0.0,
                  conflict: Optional[float] = None) -> float:
        """a(t) = a0 + k_STN·conflict - α_OX·OX + α_ADO·ADO + θ_5HT."""
        c = self.cfg
        conflict_value = self._conflict(v) if conflict is None else float(conflict)
        return (c.a0 + c.k_stn * conflict_value - c.alpha_ox * ox
                + c.alpha_ado * ado + c.ht_patience * ht
                + 0.25 * float(meta_boost))

    def step(self, ctx: torch.Tensor, ox: float, ado: float,
             ht: float, da_d2_shift: float = 0.0,
             meta_threshold_boost: float = 0.0,
             dt_ms: float = 1.0) -> BGOut:
        """Advance one DDM tick for ctx [N] or [1,N].

        ``decision_ms`` reports elapsed time for this choice process, including
        the current tick. A non-decision reports time spent accumulating so far.
        """
        dt = float(dt_ms)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt_ms must be finite and positive")
        for name, value in (("ox", ox), ("ado", ado), ("ht", ht),
                            ("da_d2_shift", da_d2_shift), ("meta_threshold_boost", meta_threshold_boost)):
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        # Context admission can initialize geometry or migrate every tensor.
        # Stage that operation on a shallow component view: _prepare_context
        # replaces attributes, and no existing tensor is mutated by the stage.
        staged = copy(self)
        staged._noise_streams = dict(self._noise_streams)
        ctx = staged._prepare_context(ctx)
        c = self.cfg

        go = (ctx @ staged.w_go.t()).squeeze(0)
        nogo = (ctx @ staged.w_nogo.t()).squeeze(0)
        v = go - nogo
        # Preserve the ordinary DDM arithmetic and threshold law exactly.
        v = v + (c.k_het * ado - 0.35 * float(da_d2_shift)) * nogo * -0.5
        drifted = staged.acc + dt * (v - c.leak * staged.acc)
        value = (ctx @ staged.w_v.unsqueeze(-1)).reshape(1)
        pending = self._pending_ms + dt
        noise_scale = c.sigma_ddm * math.sqrt(dt)
        if not math.isfinite(pending) or not math.isfinite(noise_scale):
            raise ValueError("derived DDM clock/noise scale is nonfinite")
        if not bool(torch.stack([torch.isfinite(t).all() for t in
                                (go, nogo, v, v * 4.0, drifted, value, staged.e_pre)]).all()):
            raise ValueError("derived DDM tensor is nonfinite")
        conflict = self._conflict(v)
        a_t = self.threshold(v, ox, ado, ht,
                             meta_boost=meta_threshold_boost,
                             conflict=conflict)
        if not math.isfinite(conflict) or not math.isfinite(a_t):
            raise ValueError("derived DDM conflict/threshold is nonfinite")

        # Stage owned random draws on a cloned stream. A failed noise/addition
        # must not consume a sample or create a live stream. Preserve the
        # existing generator object's identity on a successful commit.
        device = staged.acc.device
        key = str(device)
        original_gen = self._noise_streams.get(key)
        if original_gen is not None and self._noise_seed is not None:
            cloned_gen = torch.Generator(device=device)
            cloned_gen.set_state(original_gen.get_state())
            staged._noise_streams[key] = cloned_gen
        # The normal BasalGanglia owns a seeded stream. Keep compatibility
        # with legacy explicit default-RNG mode on CPU/CUDA, including refusal
        # rollback. As before, such a stream is shared and not thread-isolated.
        legacy_rng = self._noise_seed is None
        legacy_state = None
        if legacy_rng:
            if device.type == "cpu":
                legacy_state = torch.get_rng_state()
            elif device.type == "cuda":
                legacy_state = torch.cuda.get_rng_state(device)
            else:
                raise ValueError("legacy default DDM RNG supports CPU/CUDA only")
        try:
            noise = randn_like(staged.acc, staged) * noise_scale
            next_acc = drifted + noise
            if not bool(torch.stack((torch.isfinite(noise).all(),
                                     torch.isfinite(next_acc).all())).all()):
                raise ValueError("derived DDM noise/accumulator is nonfinite")
            win = int(next_acc.argmax().item())
            decided = bool(next_acc[win].item() > a_t)
            action = torch.full((1,), -1, device=ctx.device, dtype=torch.long)
            if decided:
                action[0] = win
                next_acc.zero_()
        except Exception:
            if legacy_state is not None:
                if device.type == "cpu":
                    torch.set_rng_state(legacy_state)
                else:
                    torch.cuda.set_rng_state(legacy_state, device)
            raise

        if not legacy_rng:
            new_gen = staged._noise_streams[key]
            if original_gen is None:
                self._noise_streams[key] = new_gen
            else:
                original_gen.set_state(new_gen.get_state())
        self._context_dim = staged._context_dim
        self.w_go, self.w_nogo, self.w_v, self.e_pre = (
            staged.w_go, staged.w_nogo, staged.w_v, staged.e_pre)
        self.acc = next_acc
        self._pending_ms = 0.0 if decided else pending
        if decided:
            self._last_action = win
        return BGOut(action=action, decided=decided,
                     decision_ms=pending, conflict=conflict,
                     threshold=a_t, value=value)

    def reward(self, r: float, ctx_mean: torch.Tensor, da: float,
               ado: float) -> float:
        """Apply TD-RPE to the most recently committed action and return δ.

        The selected action is captured at commitment, before the DDM accumulator
        resets. Calling reward without a committed action is a contract error.
        """
        if self._last_action is None:
            raise RuntimeError("reward requires a committed action from step()")
        for name, value in (("reward", r), ("da", da), ("ado", ado)):
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        # A committed action already pins the context geometry. Validate the
        # prospective reward context without moving any live tensor: even .to()
        # could otherwise modify owner dtype/device before a derived overflow.
        ctx = self._validate_context(ctx_mean).squeeze(0).detach()
        if self._context_dim is None:
            raise RuntimeError("committed action has no pinned context")
        if ctx.numel() != self._context_dim:
            raise ValueError(
                f"context width changed from {self._context_dim} to {ctx.numel()}; "
                "refusing to discard learned basal-ganglia weights"
            )
        c = self.cfg
        action = self._last_action
        if type(action) is not int or not 0 <= action < c.n_actions:
            raise RuntimeError("committed action index is invalid")
        device, dtype = ctx.device, ctx.dtype
        w_go, w_nogo, w_v, acc, e_pre = (
            tensor.to(device=device, dtype=dtype) for tensor in
            (self.w_go, self.w_nogo, self.w_v, self.acc, self.e_pre))

        # Finite scalar inputs do not imply finite arithmetic in the actual
        # tensor dtype. Stage the complete reward transition before publishing
        # any update. Validate raw Go/NoGo deltas BEFORE clipping so saturation
        # cannot conceal overflow. This keeps the original valid reward law and
        # most-recent-commit semantics; no FIFO/policy or learning-rate change.
        v_now = float(ctx @ w_v)
        delta = float(r) + c.gamma_td * v_now - self.v_prev
        decay = math.exp(-1.0 / c.eligibility_tau_ms)
        d2 = 1.0 - c.k_het * float(ado)
        if not all(math.isfinite(value) for value in (v_now, delta, decay, d2)):
            raise ValueError("derived reward scalar is nonfinite")

        next_e_pre = e_pre * decay + ctx
        act_vec = torch.zeros(c.n_actions, device=device, dtype=dtype)
        act_vec[action] = 1.0
        outer = torch.outer(act_vec, next_e_pre)
        next_go = w_go.clone().add_(c.alpha_rl * delta * outer * float(da))
        next_nogo = w_nogo.clone().add_(c.alpha_rl * (-delta) * outer * d2)
        next_v = w_v.clone().add_(c.alpha_rl * delta * ctx)
        if not bool(torch.stack([torch.isfinite(t).all() for t in
                                (acc, next_e_pre, next_go, next_nogo, next_v)]).all()):
            raise ValueError("derived reward tensor is nonfinite")
        next_go.clamp_(min=c.weight_min, max=c.weight_max)
        next_nogo.clamp_(min=c.weight_min, max=c.weight_max)
        if not bool(torch.stack([torch.isfinite(t).all() for t in
                                (next_go, next_nogo)]).all()):
            raise ValueError("reward weight clamp is nonfinite")

        # Commit only after arithmetic admission. Same dtype/device preserves
        # the established live weight object identities and in-place semantics.
        w_go.copy_(next_go)
        w_nogo.copy_(next_nogo)
        w_v.copy_(next_v)
        self.w_go, self.w_nogo, self.w_v, self.acc = w_go, w_nogo, w_v, acc
        self.e_pre = next_e_pre
        self.v_prev = v_now
        self._last_action = None
        return float(delta)

    def reset_state(self) -> None:
        """Reset transient decision/TD state while retaining learned weights."""
        self.acc.zero_()
        self.e_pre.zero_()
        self.v_prev = 0.0
        self._pending_ms = 0.0
        self._last_action = None
