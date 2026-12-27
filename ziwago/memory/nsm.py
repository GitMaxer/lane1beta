"""Модуль нарративного Я (NSM, ARCH-NSM-001): автобиография и настроение.

Эпизод e_k = (h_k, t_k, v_k, s_k): bipolar VSA-контекст скрытого состояния,
абсолютное время, аффективная валентность v_k = tanh(∫ da_phasic) ∈ [-1, 1] и
салиентность s_k ∈ [0, 1]. Настроение M(t) — экспоненциально взвешенное среднее
валентностей (часовой масштаб τ_M), строго ограничено [-1, 1] (NSM-3). Вектор
самости v_self — нормированная сумма bipolar-binding эпизодов с ключом роли
(XOR в биполярном домене, без FFT — NSM-2).

Влияние на порождение речи — ТОЛЬКО bounded additive prior (NSM-4): модуль
выдаёт мягкое аддитивное смещение, зажатое поэлементно в ±prior_bound; жёсткое
форсирование токенов (hard token clamping) запрещено и не реализуется. Пустое
состояние нейтрально: M = 0, v_self = 0, prior = 0.

Живая проводка prior в дендритный bias ридаута и адаптер эпизодов гиппокампа —
отдельный pending-подшаг; здесь проверена математика модуля и границы prior.
Эпизоды хранятся в CPU-буферах; CUDA-контексты и запросы копируются в CPU,
а возвращаемые индексы, оценки и self-vector остаются CPU-тензорами.
"""
from __future__ import annotations

import math
import operator
from typing import Tuple

import torch


def _exact_ring_integer(value, name: str) -> int:
    """Identity/capacity receipts are discrete; never truncate real values."""
    if (isinstance(value, bool) or getattr(getattr(value, "dtype", None), "kind", None) == "b"
            or (isinstance(value, torch.Tensor) and
                (value.dtype == torch.bool or value.ndim != 0))):
        raise ValueError(f"NSM {name} must be an integer counter")
    try:
        return operator.index(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"NSM {name} must be an integer counter") from exc


def _real_context(value, *, device) -> torch.Tensor:
    raw = torch.as_tensor(value)
    if raw.layout != torch.strided or raw.is_complex():
        raise ValueError("episode or query context must be a dense real tensor")
    # Preserve the old explicit FP32 ingress for Python/NumPy inputs even
    # if an external caller changed torch's default floating dtype.
    return torch.as_tensor(value, dtype=torch.float32, device=device).detach().reshape(-1)


class NarrativeSelfModule:
    """Автобиографический таймлайн, настроение и вектор самости (opt-in)."""

    def __init__(self, d_vec: int = 64, max_episodes: int = 1024,
                 alpha: float = 0.5, tau_ep: float = 86400.0,
                 tau_m: float = 3600.0, eps: float = 1e-8,
                 prior_bound: float = 0.5, seed: int = 2026):
        if d_vec <= 0:
            raise ValueError("d_vec must be positive")
        if max_episodes <= 0:
            raise ValueError("max_episodes must be positive")
        if not math.isfinite(float(alpha)) or alpha < 0.0:
            raise ValueError("alpha must be non-negative")
        if (not math.isfinite(float(tau_ep)) or not math.isfinite(float(tau_m))
                or tau_ep <= 0.0 or tau_m <= 0.0):
            raise ValueError("tau_ep and tau_m must be positive")
        if not math.isfinite(float(eps)) or eps <= 0.0:
            raise ValueError("eps must be positive")
        if not math.isfinite(float(prior_bound)) or prior_bound < 0.0:
            raise ValueError("prior_bound must be non-negative")
        self.d_vec = int(d_vec)
        self.max_episodes = int(max_episodes)
        self.alpha = float(alpha)
        self.tau_ep = float(tau_ep)
        self.tau_m = float(tau_m)
        self.eps = float(eps)
        self.prior_bound = float(prior_bound)

        g = torch.Generator().manual_seed(int(seed))
        # Ортогональный ключ текущей роли (биполярный, фиксированный).
        self.role_key = torch.where(torch.randn(d_vec, generator=g) >= 0.0, 1.0, -1.0)
        # Фиксированные проекции additive prior (обучение — pending-проводка).
        self.w_self = torch.randn(d_vec, d_vec, generator=g) / math.sqrt(d_vec)
        self.w_mood = torch.randn(d_vec, generator=g) / math.sqrt(d_vec)

        # Кольцевой буфер эпизодов (NSM-5: последние K = max_episodes).
        self.H = torch.zeros(max_episodes, d_vec)
        # Absolute timestamps may exceed 2**24 seconds in a long-lived process;
        # float32 then loses multi-second resolution, so keep the clock in fp64.
        self.t = torch.zeros(max_episodes, dtype=torch.float64)
        self.v = torch.zeros(max_episodes)
        self.s = torch.zeros(max_episodes)
        self.count = 0
        self.ptr = 0

    # ------------------------------------------------------------------
    @staticmethod
    def _bipolar(x: torch.Tensor) -> torch.Tensor:
        """SBC-VSA биполярный код {-1, +1}^D (sign с конвенцией sign(0)=+1)."""
        return torch.where(x >= 0.0, 1.0, -1.0)

    def record_episode(self, h, t: float, v: float, s: float) -> None:
        """Зафиксировать полный эпизод (NSM-1: без усечённых выжимок)."""
        # The NSM owns CPU buffers. Copy small CUDA contexts to that explicit
        # storage device instead of allowing a later CPU/GPU matmul failure.
        h = _real_context(h, device=self.H.device)
        if h.numel() != self.d_vec:
            raise ValueError("episode context dimension mismatch")
        if not bool(torch.isfinite(h).all()):
            raise ValueError("episode context must be finite")
        t = float(t)
        v, s = float(v), float(s)
        if not math.isfinite(t) or t < 0.0:
            raise ValueError("episode timestamp must be finite and non-negative")
        if not math.isfinite(v) or not math.isfinite(s):
            raise ValueError("episode valence and salience must be finite")
        v = max(-1.0, min(1.0, v))
        s = max(0.0, min(1.0, s))
        i = self.ptr
        self.H[i] = h
        self.t[i] = t
        self.v[i] = v
        self.s[i] = s
        self.ptr = (self.ptr + 1) % self.max_episodes
        self.count = min(self.count + 1, self.max_episodes)

    def _active(self) -> torch.Tensor:
        """Индексы активных слотов в хронологическом порядке (старый → новый)."""
        if self.count == 0:
            return torch.zeros(0, dtype=torch.long)
        if self.count < self.max_episodes:
            return torch.arange(self.count)
        return torch.cat([torch.arange(self.ptr, self.max_episodes),
                          torch.arange(0, self.ptr)])

    def _active_at(self, t: float) -> torch.Tensor:
        """Historical queries cannot retrieve an episode not yet acquired."""
        idx = self._active()
        return idx[self.t[idx] <= t]

    # ------------------------------------------------------------------
    def mood(self, t: float) -> float:
        """M(t) = Σ v_k e^{-(t-t_k)/τ_M} / (Σ e^{-(t-t_k)/τ_M} + ε) ∈ [-1, 1]."""
        t = float(t)
        if not math.isfinite(t):
            raise ValueError("query time must be finite")
        idx = self._active_at(t)
        if idx.numel() == 0:
            return 0.0
        dt = (float(t) - self.t[idx]).clamp_min(0.0)
        decay = torch.exp(-dt / self.tau_m).to(dtype=self.v.dtype)
        num = float((self.v[idx] * decay).sum())
        den = float(decay.sum()) + self.eps
        return max(-1.0, min(1.0, num / den))

    def retrieve(self, q, t: float, top_k: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
        """Скоринг извлечения (ARCH-NSM-001 §2.2), целочисленный косинус без FFT.

        Score = [cos(h_q, h_k)]_+ · (1 + α|v_k|) · e^{-(t-t_k)/τ_ep}
                · max(0.25, 1 + M(t)·v_k).
        Возвращает (индексы эпизодов, scores) по убыванию релевантности.
        """
        t = float(t)
        if not math.isfinite(t):
            raise ValueError("query time must be finite")
        idx = self._active_at(t)
        if idx.numel() == 0 or int(top_k) <= 0:
            return torch.zeros(0, dtype=torch.long), torch.zeros(0)
        q = _real_context(q, device=self.H.device)
        if q.numel() != self.d_vec:
            raise ValueError("query dimension mismatch")
        if not bool(torch.isfinite(q).all()):
            raise ValueError("query context must be finite")
        bq = self._bipolar(q)
        bH = self._bipolar(self.H[idx])
        cos = (bH @ bq) / self.d_vec                 # integer cosine SBC-VSA
        cos_pos = cos.clamp_min(0.0)
        dt = (float(t) - self.t[idx]).clamp_min(0.0)
        recency = torch.exp(-dt / self.tau_ep)
        v = self.v[idx]
        amygdala = 1.0 + self.alpha * v.abs()        # эмоциональные помнятся лучше
        congruence = (1.0 + self.mood(t) * v).clamp_min(0.25)
        score = cos_pos * amygdala * recency * congruence
        k = min(int(top_k), idx.numel())
        top = torch.topk(score, k)
        return idx[top.indices], top.values

    def self_vector(self, t: float) -> torch.Tensor:
        """v_self = Normalize(Σ w(Δt)·(h_k ⊗ k_role)), binding = XOR (без FFT).

        w(Δt) = e^{-Δt/τ_ep}·(1 + α|v_k|): приоритет недавним и эмоциональным.
        Пустое состояние → нулевой вектор (нейтральная субъектная позиция).
        """
        t = float(t)
        if not math.isfinite(t):
            raise ValueError("query time must be finite")
        idx = self._active_at(t)
        if idx.numel() == 0:
            return torch.zeros(self.d_vec)
        dt = (t - self.t[idx]).clamp_min(0.0)
        decay = torch.exp(-dt / self.tau_ep).to(dtype=self.H.dtype)
        w = decay * (1.0 + self.alpha * self.v[idx].abs())
        bound = self._bipolar(self.H[idx]) * self.role_key.unsqueeze(0)
        acc = (w.unsqueeze(1) * bound).sum(0)
        norm = float(acc.norm())
        if norm <= self.eps:
            return torch.zeros(self.d_vec)
        return acc / norm

    def additive_prior(self, t: float, gain: float = 1.0) -> torch.Tensor:
        """Bounded additive bias (NSM-4): clamp(gain·(W_self v_self + w_mood M), ±bound).

        gain = 0 → нейтральный ноль (opt-in off). Пустое состояние → ноль.
        Поэлементное ограничение ±prior_bound исключает hard token clamping.
        """
        gain = float(gain)
        if not math.isfinite(gain):
            raise ValueError("NSM prior gain must be finite")
        if gain == 0.0:
            return torch.zeros(self.d_vec)
        vs = self.self_vector(t)
        m = self.mood(t)
        base = self.w_self @ vs + self.w_mood * m
        raw = gain * base
        prior = raw.clamp(-self.prior_bound, self.prior_bound)
        if not bool(torch.isfinite(prior).all()):
            # A finite huge gain may overflow the FP32 scalar conversion;
            # mathematically zero prior remains zero. Retry only invalid
            # arithmetic in FP64, preserving ordinary output bit-for-bit.
            if not bool(torch.isfinite(base).all()):
                raise ValueError("Nonfinite NSM prior drive")
            prior = (base.double() * gain).clamp(-self.prior_bound, self.prior_bound).to(base)
            if not bool(torch.isfinite(prior).all()):
                raise ValueError("Nonfinite NSM prior")
        return prior

    # ------------------------------------------------------------------
    def telemetry(self, t: float) -> dict:
        vs = self.self_vector(t)
        return {
            "n_episodes": int(self.count),
            "mood": round(self.mood(t), 6),
            "self_norm": round(float(vs.norm()), 6),
            "prior_bound": self.prior_bound,
        }

    def export_state_dict(self) -> dict:
        return {
            "d_vec": self.d_vec, "max_episodes": self.max_episodes,
            "alpha": self.alpha, "tau_ep": self.tau_ep, "tau_m": self.tau_m,
            "eps": self.eps, "prior_bound": self.prior_bound,
            "role_key": self.role_key.clone(),
            "w_self": self.w_self.clone(), "w_mood": self.w_mood.clone(),
            "H": self.H.clone(), "t": self.t.clone(),
            "v": self.v.clone(), "s": self.s.clone(),
            "count": self.count, "ptr": self.ptr,
        }

    def load_state_dict(self, sd: dict) -> None:
        if not isinstance(sd, dict):
            raise ValueError("NSM state must be a mapping")
        required = {
            "d_vec", "max_episodes", "alpha", "tau_ep", "tau_m", "eps",
            "prior_bound", "role_key", "w_self", "w_mood", "H", "t", "v",
            "s", "count", "ptr",
        }
        missing = sorted(required.difference(sd))
        if missing:
            raise ValueError(f"NSM state is missing required fields: {missing}")
        if (_exact_ring_integer(sd["d_vec"], "d_vec") != self.d_vec
                or _exact_ring_integer(sd["max_episodes"], "max_episodes") != self.max_episodes):
            raise ValueError("NSM state shape mismatch")
        scalars = {name: float(sd[name]) for name in
                   ("alpha", "tau_ep", "tau_m", "eps", "prior_bound")}
        if (not all(math.isfinite(value) for value in scalars.values())
                or scalars["alpha"] < 0.0 or scalars["tau_ep"] <= 0.0
                or scalars["tau_m"] <= 0.0 or scalars["eps"] <= 0.0
                or scalars["prior_bound"] < 0.0):
            raise ValueError("NSM state contains invalid scalar configuration")

        specs = {
            "role_key": ((self.d_vec,), torch.float32),
            "w_self": ((self.d_vec, self.d_vec), torch.float32),
            "w_mood": ((self.d_vec,), torch.float32),
            "H": ((self.max_episodes, self.d_vec), torch.float32),
            "t": ((self.max_episodes,), torch.float64),
            "v": ((self.max_episodes,), torch.float32),
            "s": ((self.max_episodes,), torch.float32),
        }
        tensors = {}
        for name, (shape, dtype) in specs.items():
            source = sd[name]
            raw = torch.as_tensor(source, device=self.H.device)
            if raw.layout != torch.strided or raw.is_complex():
                raise ValueError(f"NSM state tensor {name!r} must be dense and real")
            if tuple(raw.shape) != shape:
                raise ValueError(f"NSM state tensor {name!r} shape mismatch")
            # Non-tensor inputs may be Python double lists. Validate their
            # original precision rather than hiding bounds by default FP32
            # inference; explicit FP32 legacy timestamps still migrate.
            if not isinstance(source, torch.Tensor):
                raw = torch.as_tensor(source, dtype=torch.float64, device=self.H.device)
            if not bool(torch.isfinite(raw).all()):
                raise ValueError(f"NSM state tensor {name!r} must be finite")
            if name == "t" and bool((raw < 0.).any()):
                raise ValueError("NSM state timestamp must be non-negative")
            if name == "v" and bool(((raw < -1.) | (raw > 1.)).any()):
                raise ValueError("NSM state valence is outside [-1, 1]")
            if name == "s" and bool(((raw < 0.) | (raw > 1.)).any()):
                raise ValueError("NSM state salience is outside [0, 1]")
            if name == "role_key" and not bool(((raw == -1.) | (raw == 1.)).all()):
                raise ValueError("NSM state role_key must be bipolar")
            value = raw.to(dtype=dtype)
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"NSM state tensor {name!r} is not finite in its receiving dtype")
            tensors[name] = value.clone()

        count = _exact_ring_integer(sd["count"], "count")
        ptr = _exact_ring_integer(sd["ptr"], "ptr")
        if not 0 <= count <= self.max_episodes or not 0 <= ptr < self.max_episodes:
            raise ValueError("NSM state ring-buffer counters are out of range")
        if count < self.max_episodes and ptr != count:
            raise ValueError("NSM state ring-buffer pointer is inconsistent with count")
        if bool((tensors["v"] < -1.0).any()) or bool((tensors["v"] > 1.0).any()):
            raise ValueError("NSM state valence is outside [-1, 1]")
        if bool((tensors["s"] < 0.0).any()) or bool((tensors["s"] > 1.0).any()):
            raise ValueError("NSM state salience is outside [0, 1]")

        for name, value in scalars.items():
            setattr(self, name, value)
        for name, value in tensors.items():
            setattr(self, name, value)
        self.count, self.ptr = count, ptr
