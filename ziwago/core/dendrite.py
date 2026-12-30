r"""Дендритные ветви Poirazi (Neuron 2003) + Beniaguev-inspired ветвевой каскад
+ BAC-плато (Larkum 1999) + Active Dendritic Context Gating (ADCG, Ziwago-Prime v10.0).

Задача 1 `upgrade11.txt` (Dendritic Scaling — ветвевой каскад, K=7 по умолчанию):
  1. Колонка вычисляет `K` нелинейных веточных каналов на общем базальном шаблоне
     весов; каждый из `N` нейронов получает их со своими соматическими коэффициентами
     (`alpha`) и апикальными гейтами. При `K >= 5` к ветвям применяется одна
     нижнетреугольная матрица каскадного смешивания. Это не семь последовательных
     нелинейных слоёв и не утверждение об эквивалентности полной модели Beniaguev.
  2. На каждой из K ветвей вычисляется локальная нелинейная интеграция с ионным гейтом
     Яра–Стивенса Mg²⁺ и локальным Ca²⁺/NMDA-спайком (плато 50–100 мс при превышении θ_Ca).
  3. Инновация v10.0 — **Active Dendritic Context Gating (ADCG)**:
     Апикальный дендрит (`apical_context`) и обратный соматический спайк (`bAP`) не просто
     суммируются сомой, а селективно модулируют пороги $\theta_{\text{Ca}, k}$ отдельных ветвей,
     позволяя одному и тому же нейрону выполнять разные логические операции (`XOR / AND / OR`)
     в зависимости от контекста без изменения весов!
  4. Двухуровневое локальное обучение FEP + 3-Factor STDP:
     Ошибка предсказания считается одновременно на уровне сомы ($e_{\text{soma}} = S_i - \phi(V^*_{D,i})$)
     и апикального дендрита ($e_{\text{apical}}$), обучая как веточные веса $W_{\text{syn}}$, так и
     дендро-соматические коэффициенты передачи $\alpha_{i,k}$ без `loss.backward()`.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import math
from typing import Optional

import torch

from .dendritic_binding import current_binding
from .spatiotemporal_credit import current_credit


@dataclass
class BranchTree:
    """Схема базального дерева: общий набор K ветвей и N соматических readout-ов."""
    weights: torch.Tensor    # [N,K] веса ветвей α_i
    branch_v: torch.Tensor   # [B,N,K] потенциал ветви
    plateau: torch.Tensor    # [B,N,K] оставшиеся мс плато
    bap_time: torch.Tensor   # [B,N] мс с последнего сома-спайка


class DendriticTree:
    """K-канальная дендритная модель (по умолчанию K=7) с общим базальным шаблоном весов.

    Ветвевые входы и каскад общие для колонки; `alpha[N,K]` и
    `w_apical_gate[N,K]` задают отдельные соматические ответы нейронов.
    Включает локальные Ca²⁺/NMDA-плато, нелинейную агрегацию и FEP/STDP-пластичность.
    """

    def __init__(self, n_neurons: int, n_in: int, n_branch: int = 7,
                 theta_ca: float = -25.0, plateau_ms: float = 60.0,
                 bac_window: float = 5.0, theta_drop: float = 10.0,
                 enable_deep_7level: bool = True,
                 seed: int = 0):
        self.n = int(n_neurons)
        self.k = int(n_branch)
        self.d = int(n_in)
        self.enable_deep_7level = bool(enable_deep_7level)
        g = torch.Generator().manual_seed(seed)

        # mask[D]: привязка входных афферентов к 7 дендритным ветвям
        self.mask = torch.randint(0, self.k, (self.d,), generator=g)
        self.w_syn = torch.randn(self.k, self.d, generator=g) * (1.2 / max(1.0, (self.d / self.k) ** 0.5))
        self.w_syn *= (
            torch.arange(self.k).unsqueeze(1) == self.mask.unsqueeze(0)
        ).float()
        # Индивидуальная модуляция подпространств ветвей для каждого нейрона [N, K]
        self.alpha = torch.rand(self.n, self.k, generator=g) + 0.5
        # Каскадные межветочные связи (проксимальная интеграция 7 уровней ветвления к соме, Beniaguev 2021)
        self.w_branch_cascade = torch.eye(self.k) + 0.18 * torch.tril(
            torch.randn(self.k, self.k, generator=g), diagonal=-1
        )
        # ADCG: проекция апикального контекста на пороги 7 ветвей
        self.w_apical_gate = torch.randn(self.n, self.k, generator=g) * 0.25

        self.theta_ca_base = float(theta_ca)
        self.theta_ca = self.theta_ca_base
        self.plateau_ms = float(plateau_ms)
        self.bac_window = float(bac_window)
        self.theta_drop = float(theta_drop)

        self._ca_fraction_last = None
        self._branch_mask_cache = None
        self._branch_mask_key = None
        self.last_ca_spike_fraction: float = 0.0
        self.last_somatic_fep_error_available: bool = False
        self.last_apical_fep_error: float = 0.0
        self.last_apical_fep_error_available: bool = False
        self.reset_state(1)

    @property
    def last_ca_spike_fraction(self) -> float:
        """Доля активных Ca²⁺-плато, читаемая лениво.

        `step()` больше не вызывает `.item()` на каждом такте: значение
        копится как 0-мерный тензор и переводится в float только когда
        телеметрия действительно запрашивается (MoE собирает её пачкой).
        """
        value = getattr(self, "_ca_fraction_last", None)
        if value is None:
            return 0.0
        return float(value)

    @last_ca_spike_fraction.setter
    def last_ca_spike_fraction(self, value) -> None:
        self._ca_fraction_last = torch.as_tensor(
            float(value) if isinstance(value, (int, float)) else value,
            dtype=torch.float32)

    def ca_spike_fraction_tensor(self) -> torch.Tensor:
        """0-мерный тензор доли плато без синхронизации с хостом."""
        value = getattr(self, "_ca_fraction_last", None)
        if value is None:
            return torch.zeros(())
        return value

    def _branch_affinity(self, device, dtype) -> torch.Tensor:
        """Привязка афферентов к ветвям [K, D] с кэшем по устройству и типу.

        Раньше маска пересобиралась на каждом такте через `arange`+`==` и
        `.to()` — это две аллокации [K, D] и копирование на каждом шаге.
        """
        # Inference tensors do not expose a version counter. Do not cache
        # those masks: they could have changed since the preceding call.
        if self.mask.is_inference():
            return (torch.arange(self.k, device=device).unsqueeze(1)
                    == self.mask.to(device).unsqueeze(0)).to(dtype)
        key = (torch.device(device), dtype, id(self.mask), self.mask._version)
        cached = getattr(self, "_branch_mask_cache", None)
        if cached is not None and getattr(self, "_branch_mask_key", None) == key:
            return cached
        mask = (torch.arange(self.k, device=device).unsqueeze(1)
                == self.mask.to(device).unsqueeze(0)).to(dtype)
        self._branch_mask_cache, self._branch_mask_key = mask, key
        return mask

    def reset_state(self, batch: int, device=None, dtype=torch.float32) -> None:
        if not hasattr(self, "theta_ca_base"):
            self.theta_ca_base = float(self.theta_ca)
        self.theta_ca = self.theta_ca_base
        z = lambda *s: torch.zeros(batch, *s, device=device, dtype=dtype)
        self.branch_v = z(self.n, self.k).fill_(-70.0)
        # Physical durations must retain the finite no-spike sentinel and
        # sub-millisecond decrements even for reduced-precision observations.
        clock_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        self.plateau = torch.zeros(batch, self.n, self.k, device=device, dtype=clock_dtype)
        self.bap_time = torch.full((batch, self.n), 1e9, device=device, dtype=clock_dtype)
        self.bursts = z(self.n)
        self._last_branch_act = z(self.n, self.k)
        self._last_on = z(self.n, self.k)
        self._last_somatic_pred = z(self.n)
        self._last_somatic_target = None
        self.last_somatic_fep_error = 0.0
        self.last_somatic_fep_error_available = False
        self.last_apical_fep_error = 0.0
        self.last_apical_fep_error_available = False

    def _strict_event_guard(self) -> bool:
        """Opt-in forensic admission; absence preserves existing checkpoints."""
        value = getattr(self, "strict_event_integrity", False)
        if not isinstance(value, bool):
            raise TypeError("strict_event_integrity must be bool")
        return value

    @torch.no_grad()
    def advance_idle(self, dt_ms: float) -> None:
        """Relax dendritic state across an analytically skipped interval."""
        dt = float(dt_ms)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("idle dt_ms must be finite and nonnegative")
        if dt == 0.0:
            return
        # A legacy snapshot may own half clocks. Widen local candidates only;
        # commit remains after the existing finite-state admission check.
        prior_plateau = self._physical_clock(self.plateau)
        prior_bap = self._physical_clock(self.bap_time)
        if dt > torch.finfo(prior_bap.dtype).max:
            raise ValueError("idle dt_ms exceeds physical dendritic clock range")
        next_v = -70.0 + (self.branch_v + 70.0) * math.exp(-dt / 10.0)
        next_plateau = (prior_plateau - dt).clamp_min(0.0)
        next_bap = prior_bap + dt
        # A representable increment is not necessarily a representable sum.
        # Exceptional increments have no ordinary hot-path scan. Full
        # finite-state checks are a forensic opt-in pending GPU cost evidence.
        guard = self._strict_event_guard() or dt > torch.finfo(prior_bap.dtype).max * 0.5
        if guard and not bool(torch.stack([torch.isfinite(value).all() for value in
                                            (next_v, next_plateau, next_bap)]).all()):
            raise ValueError("nonfinite dendritic idle state candidate")
        self.branch_v, self.plateau, self.bap_time = next_v, next_plateau, next_bap
        self.bursts = torch.zeros_like(self.bursts)
        self._last_branch_act = torch.zeros_like(self._last_branch_act)
        self._last_on = torch.zeros_like(self._last_on)
        self._last_somatic_pred = torch.zeros_like(self._last_somatic_pred)
        self._last_somatic_target = None
        self.last_ca_spike_fraction = 0.0
        self.last_somatic_fep_error = 0.0
        self.last_somatic_fep_error_available = False
        self.last_apical_fep_error = 0.0
        self.last_apical_fep_error_available = False
        # Межтактовая пауза снимает астроцитарный сдвиг порога: иначе после
        # пробуждения дерево сохраняло θ_Ca прошлого цикла, хотя все прочие
        # состояния уже релаксированы.
        self.theta_ca = self.theta_ca_base

    @staticmethod
    def _physical_clock(value):
        return value.float() if value.dtype in (torch.float16, torch.bfloat16) else value

    def _master_input(self, value):
        """Widen reduced-precision events entering the FP32 physical owner."""
        return (value.float() if self.w_syn.dtype == torch.float32
                and isinstance(value, torch.Tensor)
                and value.dtype in (torch.float16, torch.bfloat16) else value)

    def _learning_rate(self, eta, f_mod):
        eta = float(eta)
        if not math.isfinite(eta) or eta < 0.0:
            raise ValueError("eta must be finite and nonnegative")
        lr = eta * max(0.1, min(2.5, f_mod))
        if not math.isfinite(lr * 1.6) or lr * 1.6 > torch.finfo(self.w_syn.dtype).max:
            raise ValueError("eta exceeds physical dendritic update range")
        return lr

    def step(self, x_in: torch.Tensor, soma_spikes: torch.Tensor,
             apical_potential: Optional[torch.Tensor] = None,
             dt: float = 1.0, *,
             plateau_receipt: Optional[list[torch.Tensor]] = None) -> torch.Tensor:
        """Прямой проход через 7 нелинейных дендритных ветвей с локальными Ca²⁺/NMDA-спайками
        и нелинейной соматической интеграцией:
          `x_in` `[B, D]` → проводимость к соме `[B, N]` + берсты."""
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dendritic dt must be finite and positive")
        strict = self._strict_event_guard()
        if plateau_receipt is not None and not isinstance(plateau_receipt, list):
            raise TypeError("plateau_receipt must be a list")
        events = (("x_in", x_in), ("soma_spikes", soma_spikes),
                  ("apical_potential", apical_potential))
        for name, value in events:
            if value is None and name == "apical_potential":
                continue
            if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                    or value.is_complex()):
                raise ValueError(f"{name} must be a dense real tensor")
        x_in = self._master_input(x_in)
        soma_spikes = self._master_input(soma_spikes)
        apical_potential = self._master_input(apical_potential)
        if not x_in.is_floating_point():
            raise ValueError("x_in must be floating point")
        if soma_spikes.device != x_in.device:
            raise ValueError("dendritic event devices must match")
        if apical_potential is not None and apical_potential.device != x_in.device:
            raise ValueError("apical_potential device must match dendritic input")
        if x_in.dim() == 1:
            x_in = x_in.unsqueeze(0)
        if x_in.ndim != 2 or x_in.shape[0] == 0 or x_in.shape[1] != self.d:
            raise ValueError(f"x_in must have shape [B, {self.d}] with B > 0.")
        B = x_in.shape[0]
        if soma_spikes.dim() == 1:
            soma_spikes = soma_spikes.unsqueeze(0)
        if tuple(soma_spikes.shape) != (B, self.n):
            raise ValueError(f"soma_spikes must have shape [{B}, {self.n}].")
        if apical_potential is not None:
            if apical_potential.ndim == 1:
                apical_potential = apical_potential.unsqueeze(0)
            if (apical_potential.ndim != 2 or apical_potential.shape[1] != self.n
                    or apical_potential.shape[0] not in (1, B)):
                raise ValueError(f"apical_potential must have shape [N] or [B, {self.n}].")
        resize = self.branch_v.shape[0] != B
        working_dtype = x_in.dtype if resize else self.branch_v.dtype
        # A successful batch resize resets the chemistry-shifted threshold to
        # its base; validate and use that actual candidate before reset.
        theta_ca = getattr(self, "theta_ca_base", self.theta_ca) if resize else self.theta_ca
        limit = torch.finfo(working_dtype).max
        if dt > limit:
            raise ValueError("dendritic dt exceeds physical clock range")
        for name, value in (("theta_ca", self.theta_ca), ("theta_drop", self.theta_drop),
                            ("plateau_ms", self.plateau_ms), ("bac_window", self.bac_window),
                            ("shifted_theta_ca", self.theta_ca - self.theta_drop),
                            ("resize theta_ca", theta_ca),
                            ("resize shifted_theta_ca", theta_ca - self.theta_drop)):
            if not math.isfinite(float(value)) or abs(float(value)) > limit:
                raise ValueError(f"{name} must be finite in physical dendritic range")
        if self.plateau_ms < 0.0 or self.bac_window < 0.0:
            raise ValueError("dendritic plateau and BAC intervals must be nonnegative")
        if not resize and self.branch_v.device != x_in.device:
            raise ValueError("dendritic state device must match input; reset_state on input device")
        if resize:
            # Prepare the same three prior images as reset_state, without
            # discarding the current batch or its unfinished credit on failure.
            z = lambda *shape: torch.zeros(B, *shape, device=x_in.device, dtype=x_in.dtype)
            prior_v = z(self.n, self.k).fill_(-70.0)
            clock_dtype = torch.float32 if x_in.dtype in (torch.float16, torch.bfloat16) else x_in.dtype
            prior_plateau = torch.zeros(B, self.n, self.k, device=x_in.device, dtype=clock_dtype)
            prior_bap = torch.full((B, self.n), 1e9, device=x_in.device, dtype=clock_dtype)
        else:
            prior_v = self.branch_v
            prior_plateau = self._physical_clock(self.plateau)
            prior_bap = self._physical_clock(self.bap_time)

        # 1. Вход на каждую из K=7 ветвей + 7-уровневый каскад Beniaguev et al. (2021)
        branch_mask = self._branch_affinity(x_in.device, x_in.dtype)
        # A FP32 owner has already widened reduced-precision events. Ambient
        # AMP would otherwise narrow both matrix products again and may flip
        # physical threshold decisions. Retain the raw projection for the
        # existing strict transactional finite-state guard.
        device_type = x_in.device.type
        isolate_amp = (self.w_syn.dtype == x_in.dtype == torch.float32
                       and device_type in ("cpu", "cuda")
                       and torch.is_autocast_enabled(device_type))
        with torch.autocast(device_type, enabled=False) if isolate_amp else nullcontext():
            raw_branch_in = x_in @ (self.w_syn.to(x_in.device) * branch_mask).t()  # [B, K]
            n_branch_in = raw_branch_in
            if self.enable_deep_7level and self.k >= 5:
                # Нелинейное иерархическое взаимодействие дистальных ветвей с проксимальными
                n_branch_in = torch.tanh(n_branch_in) @ self.w_branch_cascade.to(x_in.device).t()

        v = n_branch_in.unsqueeze(1).expand(-1, self.n, -1)  # [B, N, K]

        # 2. Экспоненциальный Эйлер мембранного потенциала каждой ветви к -70 мВ.
        # Целевой потенциал считается на [B, K] и разворачивается по нейронам
        # уже внутри in-place обновления: раньше на каждом такте создавались
        # два временных тензора [B, N, K] (v*60 и вся разность).
        tau = 10.0
        lam = 1.0 - math.exp(-float(dt) / tau)
        branch_target = n_branch_in * 60.0 - 70.0                 # [B, K]
        # Replace rather than mutate: light runtime snapshots may alias this
        # tensor until the next tick.
        next_v = torch.add(prior_v * (1.0 - lam),
                           branch_target.unsqueeze(1), alpha=lam)

        # 3. BAC-firing + Active Dendritic Context Gating (ADCG):
        # soma_spikes is the previous neural tick's already available event.
        # Advance its age before thresholding, so this event can affect this
        # dendritic tick without introducing a same-tick soma↔dendrite loop.
        bap_age = torch.where(
            soma_spikes > 0,
            torch.full_like(prior_bap, max(0.0, float(dt))),
            prior_bap + float(dt),
        )
        # Недавний соматический спайк (bAP) и деполяризация апикального дендрита снижают порог θ_Ca
        th = torch.where(
            bap_age.unsqueeze(-1) < self.bac_window,
            theta_ca - self.theta_drop,
            torch.full_like(next_v, theta_ca),
        )
        if apical_potential is not None:
            ap_norm = ((apical_potential - (-70.0)) / 30.0).clamp(-1.0, 1.5)
            if ap_norm.dim() == 1:
                ap_norm = ap_norm.unsqueeze(0)
            ap_shift = ap_norm.unsqueeze(-1) * self.w_apical_gate.to(x_in.device).unsqueeze(0) * 6.0
            th = th - ap_shift
        # Explicit HMCE2 experiment only: evidence-bound local branch threshold
        # modulation before real Ca/NMDA ignition. No context => exact stock.
        binding = current_binding(self)
        binding_shift = binding.shift(self, raw_branch_in) if binding is not None else None
        if binding_shift is not None:
            th = th - binding_shift.unsqueeze(1)

        if binding is not None and hasattr(binding, "threshold"):
            th = binding.threshold(self, raw_branch_in, th)

        # 4. Локальные Ca²⁺/NMDA-спайки на ветвях: ветвь > θ_Ca зажигает плато длиной plateau_ms
        # Нелинейный NMDA Mg²⁺-блок Яра–Стивенса на уровне каждой дендритной ветви:
        mg_branch_gate = 1.0 / (1.0 + (1.0 / 3.57) * torch.exp(-0.062 * next_v))
        ignite = next_v > th
        if binding is not None and hasattr(binding, "ignition"):
            binding.ignition(self, next_v, th, ignite)
        next_plateau = torch.where(
            ignite,
            torch.full_like(prior_plateau, self.plateau_ms),
            (prior_plateau - dt).clamp(min=0.0),
        )
        on_mask = next_plateau > 0
        on = on_mask.float()

        # 5. Нелинейный отклик каждой из 7 ветвей s_k(V_k) с локальным NMDA/Ca²⁺ усилением
        branch_nonlin = torch.sigmoid(v - th / 50.0) * (1.0 + 1.5 * mg_branch_gate + 2.0 * on)  # [B, N, K]
        # I-06 opt-in: remove the instantaneous zero-drive tonic component
        # before the saturating sum. Preserve the plateau term and Mg gate.
        if binding is not None and hasattr(binding, "contrast"):
            tonic = torch.sigmoid(-th / 50.0) * (1.0 + 1.5 * mg_branch_gate)
            branch_drive = binding.contrast(self, branch_nonlin, tonic, raw_branch_in)
        elif bool(getattr(self, "center_basal_drive", False)):
            tonic = torch.sigmoid(-th / 50.0) * (1.0 + 1.5 * mg_branch_gate)
            branch_drive = (branch_nonlin - tonic).clamp_min(0.0)
        else:
            branch_drive = branch_nonlin
        weighted_branches = self.alpha.to(x_in.device).unsqueeze(0) * branch_drive  # [B, N, K]

        # 6. Нелинейная интеграция ветвей на уровне сомы (Poirazi et al., 2003):
        # Сома интегрирует сумму 7 нелинейных ветвей через двухфазную сигмоидально-степенную функцию
        linear_sum = weighted_branches.sum(dim=-1)  # [B, N]
        if self.enable_deep_7level:
            somatic_integrated = 8.0 * torch.tanh(0.18 * linear_sum + 0.025 * (linear_sum ** 2))
        else:
            somatic_integrated = linear_sum.clamp(0.0, 8.0)

        if binding is not None and hasattr(binding, "somatic"):
            somatic_integrated = binding.somatic(self, linear_sum, somatic_integrated)

        target = soma_spikes.detach().to(device=x_in.device, dtype=x_in.dtype, copy=True)
        # Clamps, tanh and event predicates can hide invalid input/overflows.
        # Check both incoming payload and materialized owner candidates; use
        # a single grouped host read on CUDA and commit no physical state on
        # failure (the derived branch-affinity cache is process-local).
        if strict or dt > limit * 0.5:
            checked = [("x_in", x_in), ("soma_spikes", soma_spikes),
                       ("raw branch projection", raw_branch_in),
                       ("branch target", branch_target), ("branch voltage", next_v),
                       ("BAC age", bap_age), ("BAC threshold", th),
                       ("plateau", next_plateau), ("branch drive", branch_drive),
                       ("linear somatic drive", linear_sum),
                       ("somatic drive", somatic_integrated), ("teaching target", target)]
            if apical_potential is not None:
                checked.append(("apical_potential", apical_potential))
            flags = torch.stack([torch.isfinite(value).all() for _, value in checked]).cpu().tolist()
            for (name, _), finite in zip(checked, flags):
                if not finite:
                    raise ValueError(f"nonfinite dendritic {name}")
        if resize:
            self.reset_state(B, device=x_in.device, dtype=x_in.dtype)
        self.branch_v, self.plateau, self.bap_time = next_v, next_plateau, bap_age
        self._ca_fraction_last = on.mean()
        self.bursts = on.any(-1).float()
        # Local alpha credit must use the same drive that reaches the soma.
        # In centered mode the tonic baseline is removed (and clamped) above;
        # crediting raw branch_nonlin would teach alpha from a signal the soma
        # never received.
        self._last_branch_act = branch_drive
        self._last_on = on
        self._last_somatic_pred = torch.sigmoid((somatic_integrated - 2.0) * 0.8)
        self._last_somatic_target = target
        if plateau_receipt is not None:
            # The predicate is a fresh allocation, not an alias of plateau or
            # the floating physical cache. Ownership transfers to the caller's
            # bounded historical receipt without recomputation or clone.
            plateau_receipt.append(on_mask.detach())
        if binding is not None:
            binding.observe(self, raw_branch_in, binding_shift, next_v, on, branch_drive, somatic_integrated)
        return somatic_integrated.clamp(0.0, 8.0)

    def somatic_prediction(self) -> torch.Tensor:
        """Последнее предсказание спайка сомы φ(V*_D,i), форма [B, N]."""
        if self._last_somatic_pred is None or self._last_somatic_target is None:
            raise RuntimeError("somatic_prediction() requires a preceding step().")
        return self._last_somatic_pred

    def somatic_error(self) -> torch.Tensor:
        """Соматическая ошибка e_soma = S_i − φ(V*_D,i), форма [B, N]."""
        if self._last_somatic_target is None or self._last_somatic_pred is None:
            raise RuntimeError("somatic_error() requires a preceding step().")
        return self._last_somatic_target - self._last_somatic_pred

    def apply_theta_ca_shift(self, shift: float) -> float:
        """Set the current Ca²⁺ threshold relative to its unmodulated baseline."""
        if not math.isfinite(shift):
            raise ValueError("theta_ca shift must be finite.")
        base = float(getattr(self, "theta_ca_base", self.theta_ca))
        candidate = base + float(shift)
        if not math.isfinite(candidate) or abs(candidate) > torch.finfo(self.branch_v.dtype).max:
            raise ValueError("theta_ca shift exceeds physical dendritic range")
        if not hasattr(self, "theta_ca_base"):
            self.theta_ca_base = base
        self.theta_ca = candidate
        return self.theta_ca

    def _validate_branch_credit(self, value: torch.Tensor, reference: torch.Tensor,
                                name: str) -> None:
        if (not isinstance(value, torch.Tensor)
                or value.shape != (reference.shape[0], self.n, self.k)
                or value.device != reference.device
                or not value.is_floating_point()
                or not bool(torch.isfinite(value).all())):
            raise ValueError(f"Invalid delayed dendritic {name} evidence")

    def learn(self, error: Optional[torch.Tensor] = None, x_in: Optional[torch.Tensor] = None,
              apical_error: Optional[torch.Tensor] = None,
              f_mod: float = 1.0, eta: float = 1.5e-3,
              *, branch_evidence: Optional[tuple[torch.Tensor, torch.Tensor]] = None) -> float:
        r"""Локальная трёхфакторная пластичность 7-уровневого дендритного дерева (Poirazi 2003; Beniaguev 2021):
        Объединяет соматический teaching-сигнал и ошибку на уровне апикального
        дендрита (`apical_error`), обновляя:
          1) веточно-соматические веса $\alpha_{i,k}$ `[N, K]`;
          2) синаптические веса 7 дендритных ветвей $W_{\text{syn}}$ `[K, D]`;
          3) апикально-дендритные гейты контекста $W_{\text{apical\_gate}}$ `[N, K]`.

        `error` may be a same-tick teaching signal from the owning column. Pass
        `None` to use the tree's last-step somatic prediction error. `x_in` is
        always required and accepts `[D]` or `[B,D]`. A delayed owner may
        provide the exact exposure-time (branch drive, plateau mask) receipt.
        It must supply an explicit error; the current cache is not substituted.
        """
        # Значения прошлого такта НЕ обнуляются заранее: закрытый
        # пластический гейт — это отсутствие обучения, а не отсутствие
        # измерения. Раньше `learn()` с f_mod=0 стирал соматическую и
        # апикальную ошибку, и потребитель (MoE) всегда видел 0.
        device_type = self.w_syn.device.type
        if (self.w_syn.dtype == torch.float32 and device_type in ("cpu", "cuda")
                and torch.is_autocast_enabled(device_type)):
            with torch.autocast(device_type=device_type, enabled=False):
                return DendriticTree.learn(
                    self, error, x_in, apical_error, f_mod, eta,
                    branch_evidence=branch_evidence)
        f_mod = float(f_mod)
        if not math.isfinite(f_mod):
            raise ValueError("f_mod must be finite")
        x_in, error, apical_error = map(self._master_input, (x_in, error, apical_error))
        if x_in is None:
            raise ValueError("x_in is required and must have shape [D] or [B,D].")
        if x_in.dim() == 1:
            if x_in.shape[0] != self.d:
                raise ValueError(f"x_in must have last dimension {self.d}.")
            x = x_in.unsqueeze(0)
        elif x_in.dim() == 2:
            if x_in.shape[1] != self.d or x_in.shape[0] == 0:
                raise ValueError(f"x_in must have shape [B,{self.d}] with B > 0.")
            x = x_in
        else:
            raise ValueError("x_in must have shape [D] or [B,D].")
        # f_mod=0 and calls before a successful step are valid no-op paths.
        if f_mod <= 0.0:
            return 0.0
        lr = self._learning_rate(eta, f_mod)
        if x.device != self.w_syn.device or x.dtype != self.w_syn.dtype:
            raise ValueError("dendritic teaching input must match physical owner dtype/device")
        if branch_evidence is None:
            if (not hasattr(self, "_last_branch_act")
                    or getattr(self, "_last_somatic_target", None) is None):
                return 0.0
            b_act, branch_on = self._last_branch_act, self._last_on
        else:
            if error is None:
                raise ValueError("Delayed branch evidence requires explicit teaching error")
            if not isinstance(branch_evidence, tuple) or len(branch_evidence) != 2:
                raise ValueError("Invalid delayed branch evidence")
            b_act, branch_on = map(self._master_input, branch_evidence)
            self._validate_branch_credit(b_act, x, "branch activity")
            self._validate_branch_credit(branch_on, x, "plateau activity")
        b_act, branch_on = map(self._master_input, (b_act, branch_on))
        if self.w_syn.dtype == torch.float32 and (
                b_act.dtype != torch.float32 or branch_on.dtype != torch.float32):
            raise ValueError("branch evidence must match FP32 physical owner dtype")
        batch_size = int(b_act.shape[0])
        if x.shape[0] != batch_size:
            raise ValueError(
                f"x_in batch {x.shape[0]} must match the preceding dendrite step batch {batch_size}."
            )
        if error is None:
            error = self.somatic_error()
        if error.dim() == 1:
            if error.shape[0] != self.n:
                raise ValueError(f"error must have last dimension {self.n}.")
            err_soma = error.unsqueeze(0)
        elif error.dim() == 2:
            if error.shape[1] != self.n or error.shape[0] == 0:
                raise ValueError(f"error must have shape [B,{self.n}] with B > 0.")
            err_soma = error
        else:
            raise ValueError("error must have shape [N] or [B,N].")
        if err_soma.shape[0] != batch_size:
            raise ValueError(
                f"error batch {err_soma.shape[0]} must match the preceding dendrite step batch {batch_size}."
            )
        if err_soma.device != x.device or err_soma.dtype != self.w_syn.dtype:
            raise ValueError("somatic error must match physical owner dtype/device")
        if apical_error is not None:
            if apical_error.dim() == 1:
                if apical_error.shape[0] != self.n:
                    raise ValueError(f"apical_error must have last dimension {self.n}.")
                err_ap = apical_error.unsqueeze(0)
            elif apical_error.dim() == 2:
                if apical_error.shape[1] != self.n or apical_error.shape[0] == 0:
                    raise ValueError(f"apical_error must have shape [B,{self.n}] with B > 0.")
                err_ap = apical_error
            else:
                raise ValueError("apical_error must have shape [N] or [B,N].")
            if err_ap.shape[0] != batch_size:
                raise ValueError(
                    f"apical_error batch {err_ap.shape[0]} must match the preceding dendrite step batch {batch_size}."
                )
            if err_ap.device != x.device or err_ap.dtype != self.w_syn.dtype:
                raise ValueError("apical error must match physical owner dtype/device")
            combined_err = 0.65 * err_soma + 0.35 * err_ap
        else:
            combined_err = err_soma


        # 1. Обновление α_{i,k} [N, K] по совместной сомато-апикальной ошибке FEP.
        # Молчащая ветвь (нет ни драйва, ни Ca²⁺-плато) не должна
        # «учиться» на чужой ошибке: коэффициент передачи такой ветви
        # сдвигался в сторону шума. Кредит ограничен ветвями с реальным
        # участием, поэтому K=7 ветвей сохраняют раздельные роли.
        branch_participation = ((b_act > 0.0) | (branch_on > 0.0)).to(b_act.dtype)
        branch_participation = branch_participation.amax(dim=0)          # [N, K]
        d_alpha = lr * (combined_err.unsqueeze(-1) * b_act).mean(0) * branch_participation
        next_alpha = (self.alpha + d_alpha).clamp(0.1, 2.5)

        # 2. Внутриветочная кластеризация w_syn [K, D] с модуляцией от локальных Ca²⁺/NMDA-плато
        branch_err = (
            combined_err.unsqueeze(-1) * (0.45 + 0.55 * branch_on)
        ).mean(dim=1)  # [B, K], retain within-example error/activity pairing
        branch_mask = (
            torch.arange(self.k, device=x.device).unsqueeze(1)
            == self.mask.to(x.device).unsqueeze(0)
        ).float()  # [K, D]
        dw_syn = lr * 1.6 * torch.einsum("bk,bd->kd", branch_err, x) / batch_size * branch_mask
        causal_credit = current_credit(self)
        if causal_credit is not None:
            dw_syn = causal_credit.basal(self, dw_syn, x, branch_mask, branch_evidence)
        next_syn = (self.w_syn + dw_syn).clamp(-3.0, 3.0)

        # 3. Адаптация ADCG апикального гейта ветвей
        next_gate = None
        if apical_error is not None:
            dw_ap = lr * 0.5 * (err_ap.unsqueeze(-1) * branch_on).mean(0)
            next_gate = (self.w_apical_gate + dw_ap).clamp(-1.5, 1.5)

        # Stage all weight and telemetry changes until the three updates are
        # materialized. Keep the existing reduction arithmetic; stack
        # scalar telemetry and validity bits for one host read (important on GPU).
        scalars = [err_soma.abs().mean(), d_alpha.abs().mean(), dw_syn.abs().mean(),
                   torch.isfinite(next_alpha).all(), torch.isfinite(next_syn).all()]
        if next_gate is not None:
            scalars += [err_ap.abs().mean(), torch.isfinite(next_gate).all()]
        soma_mean, alpha_mean, syn_mean, alpha_ok, syn_ok, *apical = torch.stack(
            [value.detach() for value in scalars]).cpu().tolist()
        if (not all(math.isfinite(v) for v in (soma_mean, alpha_mean, syn_mean))
                or not alpha_ok or not syn_ok
                or (apical and (not math.isfinite(apical[0]) or not apical[1]))):
            raise ValueError("nonfinite dendritic teaching update")
        self.alpha = next_alpha
        self.w_syn = next_syn
        self.last_somatic_fep_error = soma_mean
        self.last_somatic_fep_error_available = True
        if next_gate is not None:
            self.w_apical_gate = next_gate
            self.last_apical_fep_error = apical[0]
            self.last_apical_fep_error_available = True
        return float(alpha_mean + syn_mean)

    @torch.no_grad()
    def learn_apical_gate(self, apical_error: torch.Tensor,
                          f_mod: float = 1.0, eta: float = 1.5e-3,
                          *, on_evidence: Optional[torch.Tensor] = None) -> float:
        """Update only the branch apical gate; use explicit past plateaus when supplied."""
        if on_evidence is None and not hasattr(self, "_last_on"):
            return 0.0
        f_mod = float(f_mod)
        if not math.isfinite(f_mod) or f_mod < 0.0:
            raise ValueError("f_mod must be finite and nonnegative")
        if f_mod == 0.0:
            return 0.0
        lr = self._learning_rate(eta, f_mod)
        apical_error = self._master_input(apical_error)
        on_evidence = self._master_input(on_evidence)
        if apical_error.dim() == 1:
            if apical_error.shape[0] != self.n:
                raise ValueError(f"apical_error must have last dimension {self.n}.")
            err_ap = apical_error.unsqueeze(0)
        elif apical_error.dim() == 2:
            if apical_error.shape[1] != self.n or apical_error.shape[0] == 0:
                raise ValueError(f"apical_error must have shape [B,{self.n}] with B > 0.")
            err_ap = apical_error
        else:
            raise ValueError("apical_error must have shape [N] or [B,N].")
        branch_on = self._master_input(self._last_on if on_evidence is None else on_evidence)
        if on_evidence is not None:
            self._validate_branch_credit(branch_on, err_ap, "plateau activity")
        if err_ap.shape[0] != branch_on.shape[0]:
            raise ValueError("apical_error batch must match the preceding dendrite step batch.")
        if err_ap.device != self.w_apical_gate.device or err_ap.dtype != self.w_apical_gate.dtype:
            raise ValueError("apical error must match physical owner dtype/device")
        dw_ap = lr * 0.5 * (err_ap.unsqueeze(-1) * branch_on).mean(0)
        causal_credit = current_credit(self)
        if causal_credit is not None:
            dw_ap = causal_credit.apical(self, dw_ap, on_evidence)
        next_gate = (self.w_apical_gate + dw_ap).clamp(-1.5, 1.5)
        mean, gate_ok = torch.stack((dw_ap.abs().mean(),
                                    torch.isfinite(next_gate).all())).cpu().tolist()
        if not math.isfinite(mean) or not gate_ok:
            raise ValueError("nonfinite apical gate update")
        self.w_apical_gate = next_gate
        return float(mean)
