"""Мультикомпартментный спайковый пул (PYR + PV + SST + ALIF + ATP/Ado).

Один и тот же модуль и одни и те же уравнения работают в:
  - Mode A (`forward_sequence`, [B, T, D]): параллельная фильтрация + суррогатный градиент;
  - Mode B (`step_live`, [B, D]): потоковый шаг с явным состоянием и настоящей ступенькой.

Все межзонные сигналы проходят ИСКЛЮЧИТЕЛЬНО через дискретные спайки `s ∈ {-L..+L}`
и порождённый ими постсинаптический ток (PSP) — без обходного непрерывного канала.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ziwago.core.neuron import mg_block
from ziwago.learning.surrogate import spike_fn


def _causal_exp_kernel(length: int, alpha: float, gain: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Матрица причинного экспоненциального фильтра K[t, s] = gain * alpha^(t-s), s <= t."""
    idx = torch.arange(length, device=device)
    diff = idx[:, None] - idx[None, :]
    valid = diff >= 0
    safe_diff = diff.clamp(min=0).to(torch.float32)
    kernel = torch.where(valid, gain * (alpha ** safe_diff), torch.zeros_like(safe_diff))
    return kernel.to(dtype)


class MultiCompartmentSpikingPool(nn.Module):
    """Популяция 3-компартментных спайковых нейронов (Urbanczik–Senn / ALIF).

    Компартменты:
      - `v_d`: базальный дендрит (AMPA, feedforward)
      - `v_a`: апикальный дендрит (NMDA, feedback / CA3 / роль) с Mg²⁺-блоком
      - `v_s`: сома с адаптивным порогом `theta_eff` (M-current/ALIF + ATP/Ado)

    Торможение:
      - `PV`: дивизивная перисоматическая нормализация (контраст модулируется `NE`)
      - `SST`: дендритное гейтирование апикального входа (модулируется `ACh`)
    """

    def __init__(
        self,
        d_model: int,
        tau_m_ms: float = 20.0,
        tau_a_ms: float = 80.0,
        tau_syn_ms: float = 12.0,
        dt_ms: float = 10.0,
        burst_levels: int = 3,
        use_ternary_spikes: bool = True,
        has_role_binding: bool = False,
        surrogate_mode: str = "fast_sigmoid",
        surrogate_k: float = 4.0,
        mg_conc: float = 1.0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.tau_m_ms = float(tau_m_ms)
        self.tau_a_ms = float(tau_a_ms)
        self.tau_syn_ms = float(tau_syn_ms)
        self.dt_ms = float(dt_ms)
        self.burst_levels = int(burst_levels)
        self.use_ternary_spikes = bool(use_ternary_spikes)
        self.has_role_binding = bool(has_role_binding)
        self.surrogate_mode = surrogate_mode
        self.surrogate_k = float(surrogate_k)
        self.mg_conc = float(mg_conc)

        # Коэффициенты утечки (единые для Mode A и Mode B).
        # Для быстрых зон `alpha_m` остаётся малым (свежая реакция),
        # для медленных — близок к 1 (удержание контекста).
        self.alpha_m = math.exp(-self.dt_ms / max(self.dt_ms * 0.25, self.tau_m_ms))
        self.alpha_a = math.exp(-self.dt_ms / max(self.dt_ms, self.tau_a_ms))
        self.alpha_syn = math.exp(-self.dt_ms / max(self.dt_ms * 0.25, self.tau_syn_ms))
        # Медленная субпороговая адаптация M-тока
        self.adapt_beta_logit = nn.Parameter(torch.tensor(-2.2))  # sigmoid ~ 0.10

        # Базовые проводимости базального/апикального входов и пороги
        self.g_d_logit = nn.Parameter(torch.tensor(0.55))   # softplus ~ 1.0
        self.g_a_logit = nn.Parameter(torch.tensor(0.20))   # softplus ~ 0.8
        self.sst_bias = nn.Parameter(torch.tensor(0.0))
        self.role_gain = nn.Parameter(torch.tensor(0.5 if has_role_binding else 0.0))

        # Порог первого спайка (меньше 1 -> активная и информативная разреженность)
        # и межспайковый шаг для всплеска из L спайков в одном гамма-окне.
        self.theta_base = nn.Parameter(torch.full((d_model,), 0.42))
        self.theta_step = nn.Parameter(torch.full((d_model,), 0.55))

        # Масштаб постсинаптического отклика (выход исключительно от дискретных спайков!)
        self.psp_scale = nn.Parameter(torch.full((d_model,), 0.65))
        self.psp_mix = nn.Parameter(torch.tensor(0.35))  # доля интегрированного PSP vs свежий спайк

        # Метаболический вклад ATP/Ado (регистрируется как буфер/параметр без искажения базовой точки)
        self.met_atp_gain = 1.6
        self.met_ado_gain = 1.2

        # Поведенческие гейты по умолчанию (можно временно менять в абляциях)
        self.silence_spikes = False
        self._kernel_cache: dict[tuple[int, str, torch.dtype, float], torch.Tensor] = {}

    def _get_kernel(self, length: int, alpha: float, gain: float,
                    device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (length, str(device), dtype, round(alpha, 8))
        k = self._kernel_cache.get(key)
        if k is None:
            k = _causal_exp_kernel(length, alpha, gain, device, dtype)
            if len(self._kernel_cache) < 32:
                self._kernel_cache[key] = k
        return k

    def _mod_gains(self, ach: float, ne: float, atp: float, ado: float) -> Tuple[float, float, float, float]:
        """Преобразование химии состояния в физические проводимости и контраст."""
        ach_c = max(0.0, min(2.0, float(ach)))
        ne_c = max(0.0, min(2.0, float(ne)))
        atp_c = max(0.0, min(1.0, float(atp)))
        ado_c = max(0.0, min(1.0, float(ado)))
        # При нейтральных ach=0.7, ne=0.3, atp=1.0, ado=0.0 все базовые факторы равны 1.0 (penalty=0.0).
        ach_basal_scale = 0.65 + 0.50 * ach_c
        ach_apical_scale = max(0.25, 1.35 - 0.50 * ach_c)
        # Биофизический NE (locus coeruleus, Servan-Schreiber et al. 1990):
        # меняет показатель конкурентного обострения SNR (сильные каналы растут,
        # шум подавляется) при мягком сдвиге порога, чтобы не обеднять кору.
        ne_pv_sharpness = max(0.80, 1.0 + 0.25 * (ne_c - 0.3))
        ne_thr_shift = 0.04 * (ne_c - 0.3)
        met_penalty = self.met_atp_gain * (1.0 - atp_c) + self.met_ado_gain * ado_c + ne_thr_shift
        return ach_basal_scale, ach_apical_scale, ne_pv_sharpness, met_penalty

    def _dendritic_integrate_drive(
        self,
        v_d: torch.Tensor,
        v_a: torch.Tensor,
        ach_basal_scale: float,
        ach_apical_scale: float,
        ne_pv_sharpness: float,
    ) -> torch.Tensor:
        """Единый баланс базальный/апикальный + NMDA Mg²⁺-блок + PV-конкуренция."""
        g_d = F.softplus(self.g_d_logit) * ach_basal_scale
        # SST-торможение апикального входа: открывается при низком ACh и зависит от обучения
        sst_open = torch.sigmoid(self.sst_bias + 0.8 * (ach_apical_scale - 1.0))
        g_a = F.softplus(self.g_a_logit) * ach_apical_scale * sst_open

        # Jahr-Stevens NMDA Mg²⁺ блок (v_a отображается в физиологические мВ)
        v_a_mv = -40.0 + 50.0 * torch.tanh(v_a)
        b_nmda = mg_block(v_a_mv, mg=self.mg_conc)

        if self.has_role_binding:
            # Мультипликативное связывание: содержание (v_d) × контекст/роль (b_nmda * tanh(v_a))
            role_mod = 1.0 + torch.tanh(self.role_gain) * b_nmda * torch.tanh(v_a)
            u_raw = g_d * (v_d * role_mod) + g_a * (b_nmda * v_a)
        else:
            u_raw = g_d * v_d + g_a * (b_nmda * v_a)

        # PV перисоматическое дивизивное торможение (Carandini–Heeger) в float32
        # (исключает всплески grad_norm в BF16) + NE-контрастное SNR-обострение:
        # гладкая функция z * (z^2 + 0.05)^((alpha-1)/2) усиливает пики (|z|>1),
        # подавляет подпороговый шум (|z|<1) и тождественна z при нейтральном NE=0.3.
        uf = u_raw.float()
        rms = torch.sqrt(uf.pow(2).mean(dim=-1, keepdim=True) + 1e-4)
        z = uf / rms
        if abs(ne_pv_sharpness - 1.0) > 1e-6:
            z_sharp = z * (z.pow(2) + 0.05).pow(0.5 * (ne_pv_sharpness - 1.0))
            rms_s = torch.sqrt(z_sharp.pow(2).mean(dim=-1, keepdim=True) + 1e-4)
            u_pv = (z_sharp / rms_s).to(u_raw.dtype)
        else:
            u_pv = z.to(u_raw.dtype)
        return u_pv

    def _quantize_spikes(self, v_s: torch.Tensor, theta_eff: torch.Tensor,
                         *, use_surrogate: bool) -> torch.Tensor:
        """Дискретные спайки ON/OFF всплеска `s ∈ {-L..+L}` (или `{0..L}` при binary)."""
        if self.silence_spikes:
            return torch.zeros_like(v_s)
        step = F.softplus(self.theta_step).clamp(min=0.15)
        total = torch.zeros_like(v_s)
        for level in range(self.burst_levels):
            thr = theta_eff + level * step
            if use_surrogate and self.training:
                on = spike_fn(
                    v_s - thr, mode=self.surrogate_mode, k=self.surrogate_k,
                    allow_experimental=True,
                )
                if self.use_ternary_spikes:
                    off = spike_fn(
                        -v_s - thr, mode=self.surrogate_mode, k=self.surrogate_k,
                        allow_experimental=True,
                    )
                    total = total + (on - off)
                else:
                    total = total + on
            else:
                on = (v_s >= thr).to(v_s.dtype)
                if self.use_ternary_spikes:
                    off = (-v_s >= thr).to(v_s.dtype)
                    total = total + (on - off)
                else:
                    total = total + on
        return total

    def forward_sequence(
        self,
        i_d: torch.Tensor,
        i_a: torch.Tensor,
        *,
        ach: float = 0.7,
        ne: float = 0.3,
        atp: float = 1.0,
        ado: float = 0.0,
        collect_stats: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Mode A: параллельное вычисление по `[B, T, D]` с суррогатными градиентами.

        Возвращает `(psp_out, spikes, telemetry)`.
        Между зонами передаётся ТОЛЬКО `psp_out`, строго построенный из дискретных спайков.
        """
        B, T, D = i_d.shape
        device, dtype = i_d.device, i_d.dtype
        g_bs, g_ap, ne_pv, met_pen = self._mod_gains(ach, ne, atp, ado)

        # 1. Пассивные базальный и апикальный дендриты (точные причинные экспоненциальные фильтры)
        k_m = self._get_kernel(T, self.alpha_m, 1.0 - self.alpha_m, device, dtype)
        k_a_adapt = self._get_kernel(T, self.alpha_a, 1.0 - self.alpha_a, device, dtype)
        k_syn = self._get_kernel(T, self.alpha_syn, 1.0 - self.alpha_syn, device, dtype)

        v_d = torch.matmul(k_m, i_d)
        v_a = torch.matmul(k_m, i_a)

        # 2. Баланс дендритов + NMDA Mg²⁺ + PV конкуренция
        u = self._dendritic_integrate_drive(v_d, v_a, g_bs, g_ap, ne_pv)

        # 3. Утечка сомы и субпороговая M-адаптация порога ALIF
        v_s = torch.matmul(k_m, u)
        adapt = torch.matmul(k_a_adapt, u.abs())
        adapt_gain = torch.sigmoid(self.adapt_beta_logit)
        theta_eff = (F.softplus(self.theta_base) + adapt_gain * adapt + met_pen).clamp(min=0.05)

        # 4. Дискретные спайки ON/OFF (суррогатный градиент в train, ступенька в eval)
        spikes = self._quantize_spikes(v_s, theta_eff, use_surrogate=self.training)

        # 5. Постсинаптический ток (AMPA/NMDA), порождённый СТРОГО дискретными спайками
        psp_int = torch.matmul(k_syn, spikes)
        mix = torch.sigmoid(self.psp_mix)
        psp_out = ((1.0 - mix) * spikes + mix * psp_int) * self.psp_scale

        # Диагностические скаляры (без графа автограда и без лишних sync при collect_stats=False)
        stats: Dict[str, torch.Tensor] = {}
        if collect_stats:
            with torch.no_grad():
                active_frac = (spikes != 0).float().mean()
                mean_abs = spikes.abs().float().mean()
                stats = {
                    "spike_active_frac": active_frac,
                    "spike_mean_abs": mean_abs,
                    "v_s_rms": v_s.float().pow(2).mean().sqrt(),
                    "theta_mean": theta_eff.float().mean(),
                }
        return psp_out, spikes, stats

    def step_live(
        self,
        i_d: torch.Tensor,
        i_a: torch.Tensor,
        v_d_prev: torch.Tensor,
        v_a_prev: torch.Tensor,
        v_s_prev: torch.Tensor,
        adapt_prev: torch.Tensor,
        psp_prev: torch.Tensor,
        *,
        ach: float = 0.7,
        ne: float = 0.3,
        atp: float = 1.0,
        ado: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, ...]]:
        """Mode B: потоковый шаг `[B, D]`. Математически эквивалентен `forward_sequence`."""
        g_bs, g_ap, ne_pv, met_pen = self._mod_gains(ach, ne, atp, ado)
        am = self.alpha_m
        aa = self.alpha_a
        asyn = self.alpha_syn

        v_d = am * v_d_prev + (1.0 - am) * i_d
        v_a = am * v_a_prev + (1.0 - am) * i_a
        u = self._dendritic_integrate_drive(v_d, v_a, g_bs, g_ap, ne_pv)

        v_s = am * v_s_prev + (1.0 - am) * u
        adapt = aa * adapt_prev + (1.0 - aa) * u.abs()
        adapt_gain = torch.sigmoid(self.adapt_beta_logit)
        theta_eff = (F.softplus(self.theta_base) + adapt_gain * adapt + met_pen).clamp(min=0.05)

        spikes = self._quantize_spikes(v_s, theta_eff, use_surrogate=False)
        psp_int = asyn * psp_prev + (1.0 - asyn) * spikes
        mix = torch.sigmoid(self.psp_mix)
        psp_out = ((1.0 - mix) * spikes + mix * psp_int) * self.psp_scale

        return psp_out, spikes, (v_d, v_a, v_s, adapt, psp_int)
