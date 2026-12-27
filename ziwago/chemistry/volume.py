"""Объёмная передача (§II.3.2): NO-поле, 2-AG, H₂S→D-серин.

NO: газ, диффундирует от источника ~100 мкм за ~1 с; действует на все
синапсы в радиусе (гетеросинаптическая LTP — несвязанные синапсы
потенцируются «попутно»). Модель: источники — постсинаптические
нейроны с высоким Ca2+; поле — сумма функций Грина
  G(r,t) = exp(-r²/4Dt)/(4πDt)^{3/2} · exp(-t/τ_NO)

2-AG: ретроградный эндоканнабиноид (синтез по пост-Ca2+, супрессия
пресинаптического высвобождения P_release) + механизм «выталкивания
аттрактора»: длительная активность → усталость → выброс из аттрактора
(инсомния-свидетель при гиперактивации).

H₂S → D-серин → NMDA: астроглиальный путь; H₂S повышает доступность
ко-агониста NMDA (усиливает FB-пластичность при стрессе).
"""
from __future__ import annotations

import math

import torch


class VolumeTransmission:
    """Поля NO/2-AG/H2S по нейронам (позиция = индекс; радиус в соседях)."""

    def __init__(self, n: int, no_tau: float = 1000.0,
                 no_d: float = 0.33, radius: int = 16,
                 h2s_tau: float = 60000.0):
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            raise ValueError("n must be a positive integer")
        if not isinstance(radius, int) or isinstance(radius, bool) or radius < 0:
            raise ValueError("radius must be a nonnegative integer")
        no_tau = float(no_tau)
        no_d = float(no_d)
        h2s_tau = float(h2s_tau)
        if not math.isfinite(no_tau) or no_tau <= 0.0:
            raise ValueError("no_tau must be finite and positive")
        if not math.isfinite(no_d) or no_d <= 0.0:
            raise ValueError("no_d must be finite and positive")
        if not math.isfinite(h2s_tau) or h2s_tau <= 0.0:
            raise ValueError("h2s_tau must be finite and positive")
        self.n = n
        self.no = torch.zeros(n)          # NO-поле по позициям
        self.h2s = torch.zeros(n)         # H2S-поле
        self.ecb_field = torch.zeros(n)   # локальный 2-AG
        self.tau_no, self.d_no = no_tau, no_d
        self.radius = radius
        self.tau_h2s = h2s_tau
        # Ядро диффузии: G(Δr) ~ exp(-Δr²/(4Dt))
        kr = torch.arange(-radius, radius + 1, dtype=torch.float32)
        self.kernel = torch.exp(-kr.pow(2) / (4.0 * no_d * 50.0))
        self.kernel /= self.kernel.sum()
        # Усталость аттрактора (2-AG ejection)
        self.attract_dur = torch.zeros(n)
        self.last_eject = torch.zeros(n)

    def _match_batch_state(self, batch: int, *, device, dtype) -> None:
        """Validate and expand every field atomically; never merge trajectories."""
        matched = {}
        for name in ("no", "h2s", "ecb_field", "attract_dur", "last_eject"):
            raw = getattr(self, name)
            if not isinstance(raw, torch.Tensor):
                raise ValueError(f"invalid {name} state: expected a tensor")
            if not raw.is_floating_point():
                raise ValueError(f"invalid {name} state: expected floating point")
            if raw.ndim not in (1, 2) or raw.shape[-1] != self.n:
                raise ValueError(
                    f"invalid {name} state shape {tuple(raw.shape)}; expected [N] or [B, N] "
                    f"with N={self.n}"
                )
            value = raw.to(device=device, dtype=dtype)
            if value.ndim == 1:
                if batch == 1:
                    value = value.contiguous()
                else:
                    value = value.unsqueeze(0).expand(batch, -1).clone()
            elif value.ndim == 2 and value.shape[0] == 1 and batch > 1:
                value = value.expand(batch, -1).clone()
            elif value.ndim == 2 and value.shape[0] != batch:
                raise ValueError(
                    "VolumeTransmission cannot collapse or merge independent trajectories; "
                    f"state batch={value.shape[0]}, input batch={batch}"
                )
            elif value.ndim != 2:
                raise ValueError(f"invalid {name} state rank {value.ndim}")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"invalid {name} state: values must be finite")
            if bool((value < 0.0).any()):
                raise ValueError(f"invalid {name} state: values must be nonnegative")
            if name == "ecb_field" and bool((value > 2.0).any()):
                raise ValueError("invalid ecb_field state: values must be in [0, 2]")
            if name == "h2s" and bool((value > 1.0).any()):
                raise ValueError("invalid h2s state: values must be in [0, 1]")
            if name == "last_eject" and bool((value > 1.0).any()):
                raise ValueError("invalid last_eject state: values must be in [0, 1]")
            if batch == 1 and value.ndim == 2:
                value = value[0]
            matched[name] = value
        for name, value in matched.items():
            setattr(self, name, value)

    @staticmethod
    def _batched(value: torch.Tensor) -> torch.Tensor:
        return value.unsqueeze(0) if value.ndim == 1 else value

    # ------------------------------------------------------------------
    def step(self, ca: torch.Tensor, spikes: torch.Tensor,
             dt_ms: float = 1.0) -> torch.Tensor:
        """ca [B,N] пост-Ca2+ → источники NO; возвращает поле LTP."""
        dt = float(dt_ms)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("dt_ms must be finite and nonnegative")
        if dt == 0.0:
            return self.no
        if not isinstance(ca, torch.Tensor) or not isinstance(spikes, torch.Tensor):
            raise ValueError("ca and spikes must be tensors")
        if ca.ndim == 1:
            ca = ca.unsqueeze(0)
        if spikes.ndim == 1:
            spikes = spikes.unsqueeze(0)
        if (ca.ndim != 2 or spikes.ndim != 2 or ca.shape != spikes.shape
                or ca.shape[1] != self.n or ca.shape[0] < 1):
            raise ValueError(f"ca and spikes must have matching [B, {self.n}] shapes")
        if (not ca.is_floating_point() or not spikes.is_floating_point()
                or ca.device != spikes.device or ca.dtype != spikes.dtype):
            raise ValueError("ca and spikes must share a floating dtype and device")
        if not bool(torch.isfinite(ca).all()) or not bool(torch.isfinite(spikes).all()):
            raise ValueError("ca and spikes must be finite")
        if bool((ca < 0.0).any()):
            raise ValueError("ca must be nonnegative")
        if bool(((spikes < 0.0) | (spikes > 1.0)).any()):
            raise ValueError("spikes must be in [0, 1]")
        self._match_batch_state(ca.shape[0], device=ca.device, dtype=ca.dtype)
        src = ca                         # [B,N], never average independent organisms
        spike_rate = spikes
        # Источник NO при Ca2+ > порога; диффузия свёрткой + распад
        emit = (src > 0.5).to(src.dtype) * src
        no_decay = math.exp(-dt / self.tau_no)
        no_drive_integral = self.tau_no * (1.0 - no_decay)
        no_state = self._batched(self.no)
        no_candidate = no_state * no_decay
        if emit.any():
            conv = torch.nn.functional.conv1d(
                emit.unsqueeze(1), self.kernel.to(emit).view(1, 1, -1),
                padding=self.radius).squeeze(1)
            no_candidate = no_candidate + conv * no_drive_integral
        if not bool(torch.isfinite(no_candidate).all()):
            raise FloatingPointError("NO field update would produce non-finite values")
        # H₂S: медленное накопление от активности (астроцитарное)
        h2s_decay = math.exp(-dt / self.tau_h2s)
        h2s_candidate = (self._batched(self.h2s) * h2s_decay
                    + spike_rate * 0.001 * self.tau_h2s * (1.0 - h2s_decay))
        h2s_candidate = h2s_candidate.clamp(0.0, 1.0)
        if not bool(torch.isfinite(h2s_candidate).all()):
            raise FloatingPointError("H2S field update would produce non-finite values")
        # 2-AG: ретроградная супрессия — высокий Ca2+ → синтез
        ecb_tau = 10000.0
        ecb_decay = math.exp(-dt / ecb_tau)
        baseline = torch.sigmoid(torch.full_like(src, -4.0))
        ecb_rate = (torch.sigmoid((src - 0.5) * 8.0) - baseline).clamp_min(0.0) * 0.02
        ecb_candidate = (self._batched(self.ecb_field) * ecb_decay
                          + ecb_rate * ecb_tau * (1.0 - ecb_decay))
        ecb_candidate = ecb_candidate.clamp(0.0, 2.0)
        if not bool(torch.isfinite(ecb_candidate).all()):
            raise FloatingPointError("2-AG field update would produce non-finite values")
        # Fatigue threshold is elapsed active time in milliseconds, not calls.
        attract_dur = self._batched(self.attract_dur)
        attract_candidate = torch.where(spike_rate > 0.5,
                                        attract_dur + dt,
                                        torch.zeros_like(attract_dur)).clamp_max(1e6)
        if not bool(torch.isfinite(attract_candidate).all()):
            raise FloatingPointError("attractor duration update would produce non-finite values")
        eject = (attract_candidate > 200.0).to(ecb_candidate.dtype) * ecb_candidate
        eject_candidate = eject.clamp(0.0, 1.0)
        if not bool(torch.isfinite(eject_candidate).all()):
            raise FloatingPointError("ejection field update would produce non-finite values")
        attract_candidate = torch.where(eject_candidate > 0.0,
                                        torch.zeros_like(attract_candidate),
                                        attract_candidate)
        self.no = no_candidate
        self.h2s = h2s_candidate
        self.ecb_field = ecb_candidate
        self.attract_dur = attract_candidate
        self.last_eject = eject_candidate
        if ca.shape[0] == 1:
            self.no = self.no[0]
            self.h2s = self.h2s[0]
            self.ecb_field = self.ecb_field[0]
            self.attract_dur = self.attract_dur[0]
            self.last_eject = self.last_eject[0]
        return self.no

    def ltp_field(self) -> torch.Tensor:
        """Поле гетеросинаптической LTP: G-нормированное NO."""
        if self.no.ndim == 1:
            return (self.no / self.no.max().clamp(min=1e-6)).clamp(0.0, 1.0)
        maxima = self.no.amax(dim=-1, keepdim=True).clamp_min(1e-6)
        return (self.no / maxima).clamp(0.0, 1.0)

    def zone_fields(self, offset: int, length: int) -> dict[str, torch.Tensor]:
        """Возвращает срезы полей NO, 2-AG, H2S и выталкивания аттрактора для зоны."""
        if (not isinstance(offset, int) or isinstance(offset, bool)
                or not isinstance(length, int) or isinstance(length, bool)
                or offset < 0 or length < 0 or offset + length > self.n):
            raise ValueError("zone offset/length must select a range inside the field")
        sl = slice(offset, min(self.n, offset + length))
        no_norm = self.ltp_field()[..., sl]
        ecb = self.ecb_field[..., sl]
        h2s = self.h2s[..., sl]
        last_eject = getattr(self, "last_eject", None)
        if last_eject is None:
            last_eject = torch.zeros(self.n)
        ej = last_eject[..., sl]
        return {
            "no_ltp": no_norm,
            "ecb": ecb,
            "h2s": h2s,
            "eject": ej,
        }

