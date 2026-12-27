"""Мультикомпартментный пирамидальный нейрон Urbanczik-Senn (§1.2).

Биологическое ядро V10: сома + базальный дендрит (AMPA, feedforward)
+ апикальный дендрит (NMDA, feedback) — три связанных компартмента:

  C_m dV_S/dt  = -g_L(V_S-E_L) + g_D(V_D-V_S) + g_A(V_A-V_S)
                 - I_fast - I_metabolic
  C_m dV_D/dt  = -g_L(V_D-E_L) + g_D(V_S-V_D) + g_D AMPA(E_exc-V_D)
  C_m dV_A/dt  = -g_L(V_A-E_L) + g_A(V_S-V_A) + g_A NMDA·B(V_A)·(E_exc-V_A)

  I_fast       = g_GABA·(1+η_ALLO[ALLO])·(V_S-E_Cl)   — быстрое торможение
  I_metabolic  = k_ATP·(1-E_i)·(V_S-E_K) + k_GIRK·[Ado]_i·(V_S-E_K)
  B(V)         = 1/(1 + [Mg2+]/3.57·exp(-0.062·V))    — Jahr-Stevens 1990
  s_i(t)       = H(V_S - Θ);  Θ адаптируется как ALIF (Bellec 2018)
  φ(V)         = φ_max/(1+exp(-β(V-Θ)))               — S-функция частоты
  Ca2+         = экспоненциальный след спайков → 2-AG, NO, BDNF-пути

Два сигнала на нейрон: «обещание» дендрита φ(V*_D) для обучения и
истинный спайк S_i. Ошибка S_i-φ(V*_D,i) — внутренняя метрика зоны
(§1.3: обучение без обратного распространения).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Optional

import torch

from ..config import DEFAULT_TARGET_SPIKE_RATE, USNeuronCfg
from .local_rng import randn_like


def mg_block(v: torch.Tensor, mg: float = 1.0) -> torch.Tensor:
    """Jahr-Stevens: B(V) = 1/(1 + [Mg2+]/3.57·exp(-0.062V))."""
    if not math.isfinite(float(mg)) or float(mg) < 0.0:
        raise ValueError("mg must be finite and nonnegative")
    if float(mg) == 0.0:
        # In a magnesium-free compartment B(V)=1. Avoid 0*inf at
        # extreme hyperpolarization, including restored diagnostic states.
        return torch.ones_like(v)
    # Half exponentiation can overflow before multiplication by a small
    # Mg coefficient, even though the final block is representable. Work
    # in log-odds for reduced precision or an exceptional coefficient;
    # preserve the ordinary FP32 expression bit-for-bit.
    coefficient = float(mg) / 3.57
    if v.is_floating_point():
        info = torch.finfo(v.dtype)
        if v.dtype in (torch.float16, torch.bfloat16) or not info.tiny <= coefficient <= info.max:
            work = v.float() if v.dtype in (torch.float16, torch.bfloat16) else v
            log_coefficient = math.log(float(mg)) - math.log(3.57)
            return torch.sigmoid(0.062 * work - log_coefficient).to(v.dtype)
    return 1.0 / (1.0 + (mg / 3.57) * torch.exp(-0.062 * v))


def _scaled_decay_ratio(dt: float, scale: float, tau: float) -> float:
    """Preserve usual elapsed-time rounding without an intermediate overflow.

    Callers admit finite dt/scale and strictly positive tau. If the product
    overflows although dt/tau is moderate, divide first on that rare path.
    """
    product = dt * scale
    return product / tau if math.isfinite(product) else (dt / tau) * scale


@dataclass
class NeuronOut:
    s: torch.Tensor          # [B,N] спайки {0,1}
    v_s: torch.Tensor
    v_s_pre_reset: torch.Tensor
    v_d: torch.Tensor        # базальный дендрит
    v_a: torch.Tensor        # апикальный дендрит
    rate_d: torch.Tensor     # φ(V*_D) — предсказание дендрита
    error: torch.Tensor      # S_i - φ(V*_D) — сигнал внутренней ошибки
    energy: torch.Tensor     # [B,N] ATP
    ca: torch.Tensor         # [B,N] постсинаптический Ca2+
    theta_eff: torch.Tensor  # фактический химически/адаптивно модулированный порог
    # Opt-in, per-step summary for the bounded Adaptive Dwell experiment.
    # Returned with this transient output; it is never neuron state.
    refractory_dwell_summary: Optional[dict] = None


class USNeuronPool:
    """Пул мультикомпартментных нейронов. Состояние — плоские тензоры."""

    def __init__(self, n: int, cfg: USNeuronCfg, name: str = "pyr"):
        self.n, self.cfg, self.name = n, cfg, name
        self._noise_seed = None
        self._noise_streams = {}
        self.register_buffer = None  # не nn.Module — лёгкие пулы
        self.external_energy: bool = False  # v20: ATP/Ado are owned by the organism clock
        # Stable mechanism configuration. reset_state() resets physiology, not
        # whether this pool participates in the metabolic down-phase circuit.
        self.enable_elif_metabolic_gate: bool = False
        self.theta_down_atp: float = 0.58
        self.theta_up_atp: float = 0.72
        self.wake_cue_threshold: float = 0.25

    def reset_state(self, batch: int, device=None, dtype=torch.float32) -> None:
        c = self.cfg
        f = lambda *s: torch.zeros(batch, *s, device=device, dtype=dtype)
        self.v_s = f(self.n).fill_(c.e_l)
        self.v_d = f(self.n).fill_(c.e_l)
        self.v_a = f(self.n).fill_(c.e_l)
        self.theta = f(self.n).fill_(c.theta)   # адаптивный порог Θ_i
        self.refr = f(self.n)                   # такты рефрактерности
        self.ca = f(self.n)                     # Ca2+-след
        if hasattr(self, "last_scco_ca_removed"):
            self.last_scco_ca_removed = 0.0
        self.energy = f(self.n).fill_(1.0)      # ATP E_i ∈ [0,1]
        self.ado_i = f(self.n)                  # локальный аденозин A1
        self.allo = f(self.n)                   # нейростероид ALLO
        self.noise = f(self.n)
        # Мускариновый M-ток (Genesis level2/neuron.py §2.30):
        # активация m_gate сравнивается с медленной базовой линией m_baseline
        self.m_gate = f(self.n).fill_(1.0)
        self.m_baseline = f(self.n).fill_(1.0)
        # Интринсик-пластичность Триша (Triesch 2005, Уровень 5):
        # индивидуальная медленная частота r_ip, собственный гейн ip_gain и базовый порог theta_base
        self.r_ip = f(self.n).fill_(0.05)
        self.ip_gain = f(self.n).fill_(1.0)
        self.theta_base = f(self.n).fill_(c.theta)
        self.met_gain = 1.0     # гомеостаз критичности → метаболический тормоз
        # Последние синаптические токи (для расчёта ламинарного LFP и эфаптики, Уровень 6)
        self.last_i_ff = f(self.n)
        self.last_i_fb = f(self.n)
        self.last_i_inh = f(self.n)
        self.last_i_inh_soma = f(self.n)
        self.last_i_inh_apical = f(self.n)
        self._spikes_hist: list = []

        # --- eLIF/mAdExp metabolic down-phase output latch ---
        # The mechanism configuration above survives reset; this mask is
        # physiological runtime state and is rebuilt for the requested batch.
        if not hasattr(self, "enable_elif_metabolic_gate"):
            # Migration for pools materialized from older runtime snapshots.
            self.enable_elif_metabolic_gate = False
        if not hasattr(self, "theta_down_atp"):
            self.theta_down_atp = 0.58
        if not hasattr(self, "theta_up_atp"):
            self.theta_up_atp = 0.72
        if not hasattr(self, "wake_cue_threshold"):
            self.wake_cue_threshold = 0.25
        self.down_phase_mask = torch.zeros(batch, self.n, device=device, dtype=torch.bool)
        self.last_down_phase_fraction: float = 0.0
        # Legacy field name retained for checkpoint compatibility. It counts
        # gated neuron fractions; it is not a measurement of energy/FLOPs saved.
        self.cum_gated_energy_saved: float = 0.0
        self.cum_total_ticks: int = 0

    # ------------------------------------------------------------------
    def phi(self, v: torch.Tensor, theta: Optional[torch.Tensor] = None,
            ne: float = 0.0,
            ip_gain: Optional[torch.Tensor] = None) -> torch.Tensor:
        """φ(V) = φ_max·σ(β_eff·a_i·(V-Θ)) — частота, Гц.
        Норадреналин (NE) повышает крутизну передаточной функции (Уровень 2)."""
        th = self.theta if theta is None else theta
        gain_i = getattr(self, "ip_gain", 1.0) if ip_gain is None else ip_gain
        beta_eff = self.cfg.beta * (1.0 + 0.6 * max(0.0, float(ne))) * gain_i
        return self.cfg.phi_max * torch.sigmoid(beta_eff * (v - th))

    def v_star_d(self) -> torch.Tensor:
        """V*_D = (g_L·E_L + g_D·V_D)/(g_L+g_D) — потенциал дендрита без спайка.

        Это «обещание» базального дендрита; используется трёхфакторным
        правилом как предсказание сомы (Urbanczik & Senn 2014)."""
        c = self.cfg
        return (c.g_l * c.e_l + c.g_d * self.v_d) / (c.g_l + c.g_d)

    def v_star_da(self) -> torch.Tensor:
        """V*_DA = V*_D + γ_A·(V_A - E_L) — интегрированный сомато-дендритный
        потенциал с учётом апикального учителя (Sacramento et al. 2018; Mikulasch et al. 2023).
        В отсутствие апикального входа (V_A = E_L) строго равен V*_D."""
        c = self.cfg
        return self.v_star_d() + 0.25 * (self.v_a - c.e_l)

    @torch.no_grad()
    def project_idle_state(self, dt_ms: float, *,
                           calcium_clearance_scale: float = 1.0) -> dict:
        """Project soma voltage and calcium over silence without mutation."""
        dt = float(dt_ms)
        scale = float(calcium_clearance_scale)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("idle dt_ms must be finite and nonnegative")
        if not math.isfinite(scale) or not 1.0 <= scale <= 8.0:
            raise ValueError("invalid calcium clearance scale")
        if not isinstance(getattr(self, "v_s", None), torch.Tensor):
            return {"v_s": self.v_s, "ca": self.ca}
        c = self.cfg
        tau_m = float(c.c_m) / max(float(c.g_l), 1e-8)
        tau_ca = float(c.tau_ca)
        if not math.isfinite(tau_m) or tau_m <= 0.0:
            raise ValueError("somatic membrane time constant must be finite and positive")
        if not math.isfinite(tau_ca) or tau_ca <= 0.0:
            raise ValueError("tau_ca must be finite and positive")
        return {
            "v_s": float(c.e_l) + (self.v_s - float(c.e_l)) * math.exp(-dt / tau_m),
            # Active decay plus extra clearance is equivalent to this constant-scale decay.
            "ca": (self.ca * math.exp(-_scaled_decay_ratio(dt, scale, tau_ca))).clamp_min(0.0),
        }

    @torch.no_grad()
    def advance_idle(self, dt_ms: float, *,
                     calcium_clearance_scale: float = 1.0) -> None:
        """Advance analytically skipped neural state without inventing spikes.

        This is the cold-column counterpart of :meth:`step`. It advances
        passive membrane and eligibility-like physiological traces over the
        elapsed biological time. ATP and local adenosine are externally owned
        in v20 and are therefore not advanced here. OU noise follows its
        conditional mean during the skipped interval; the next active step
        resumes stochastic innovations from the organism RNG.
        """
        dt = float(dt_ms)
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("idle dt_ms must be finite and nonnegative")
        clearance_scale = float(calcium_clearance_scale)
        if not math.isfinite(clearance_scale) or not 1.0 <= clearance_scale <= 8.0:
            raise ValueError("invalid calcium clearance scale")
        if dt == 0.0 or not isinstance(getattr(self, "v_s", None), torch.Tensor):
            return
        c = self.cfg
        tau_m = float(c.c_m) / max(float(c.g_l), 1e-8)
        tick_ms = float(getattr(c, "dt", 1.0))
        tau_ca, tau_adapt = float(c.tau_ca), float(c.tau_adapt)
        for name, value in (("somatic membrane time constant", tau_m), ("neuron dt", tick_ms),
                            ("tau_ca", tau_ca), ("tau_adapt", tau_adapt),
                            ("tau_d", float(c.tau_d)), ("tau_d_apical", float(c.tau_d_apical))):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        elapsed_ticks = dt / tick_ms
        if not math.isfinite(elapsed_ticks):
            raise ValueError("idle elapsed tick count must be finite")
        tau_ou = float(c.tau_ou)
        if bool(getattr(c, "stochastic", False)) and (not math.isfinite(tau_ou) or tau_ou <= 0.0):
            raise ValueError("tau_ou must be finite and positive")
        self.v_s = float(c.e_l) + (self.v_s - float(c.e_l)) * math.exp(-dt / tau_m)
        self.v_d = float(c.e_l) + (self.v_d - float(c.e_l)) * math.exp(
            -dt / max(float(c.tau_d), 1e-8))
        self.v_a = float(c.e_l) + (self.v_a - float(c.e_l)) * math.exp(
            -dt / max(float(c.tau_d_apical), 1e-8))

        self.refr = (self.refr - elapsed_ticks).clamp_min(0.0)
        self.ca = (self.ca * math.exp(-_scaled_decay_ratio(dt, clearance_scale, tau_ca))).clamp_min(0.0)

        self.theta = self.theta_base + (self.theta - self.theta_base) * math.exp(
            -dt / tau_adapt)
        if isinstance(getattr(self, "r_ip", None), torch.Tensor):
            self.r_ip = self.r_ip * math.exp(-dt / 400.0)

        # M-current gates relax through their own fast and slow time scales.
        m_inf = torch.sigmoid((self.v_s - (-45.0)) / 8.0)
        tau_gate, tau_baseline = 80.0, 400.0
        gate_ret = math.exp(-dt / tau_gate)
        baseline_ret = math.exp(-dt / tau_baseline)
        old_gate = self.m_gate
        self.m_gate = m_inf + (old_gate - m_inf) * gate_ret
        self.m_baseline = (
            m_inf + (self.m_baseline - m_inf) * baseline_ret
            + (old_gate - m_inf) * (tau_gate / (tau_gate - tau_baseline))
            * (gate_ret - baseline_ret)
        )

        if bool(getattr(c, "stochastic", False)):
            self.noise = self.noise * math.exp(-dt / tau_ou)
        else:
            self.noise = torch.zeros_like(self.noise)

        if not bool(getattr(self, "external_energy", False)):
            self.energy = 1.0 - (1.0 - self.energy) * math.exp(-0.0004 * dt)
            self.energy = self.energy.clamp(0.0, 1.0)
        for name in ("last_i_ff", "last_i_fb", "last_i_inh",
                     "last_i_inh_soma", "last_i_inh_apical", "apical_error"):
            value = getattr(self, name, None)
            if isinstance(value, torch.Tensor):
                setattr(self, name, torch.zeros_like(value))
        self.last_scco_ca_removed = 0.0
        self.cum_total_ticks = int(getattr(self, "cum_total_ticks", 0)) + int(
            round(elapsed_ticks))

    def step(self,
             g_ampa: torch.Tensor,      # [B,N] открытая проводимость AMPA
             g_nmda: torch.Tensor,      # [B,N] проводимость NMDA (апикал)
             g_gaba: torch.Tensor,      # [B,N] проводимость GABA
             i_ext: Optional[torch.Tensor] = None,
             ach: float = 0.0,          # ACh: M-ток K_v7↓ → Θ↓ (encode-режим)
             ne: float = 0.0,           # NE: α2-AR подавление шума + ↑гейн (SNR)
             histamine: float = 0.0,    # H1: sAHP-блок → берстовая активность
             nmda_gain: float = 1.0,    # Φ_DSer·Ψ_Zn·DHEA ко-агонистный гейт
             p_rel: float = 1.0,        # P_release-масштаб (NPY/Dyn/AEA/Gal)
             vth_shift: float = 0.0,    # E2-мембранный сдвиг Θ (мВ)
             gaba_tonic: float = 1.0,   # ALLO: GABA_A PAM
             g_gaba_d: Optional[torch.Tensor] = None,  # SST→апикал шунт
             ephaptic_mv: Optional[torch.Tensor] = None,  # LFP эфаптический сдвиг (мВ)
             rate_ceiling: float = 1.0, # CO→BK_Ca: калиевый тормоз частоты
             ahp_block: Optional[float] = None,  # H1-гистамин блок sAHP
             target_rate_scale: float = 1.0,
             calcium_clearance_scale: float = 1.0,
             capture_refractory_dwell: bool = False,
             integration_factors: Optional[dict] = None,
             ) -> NeuronOut:
        """Один шаг интеграции (dt=1 мс), все три компартмента через exact-step."""
        c = self.cfg
        dt = float(c.dt)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"neuron dt must be finite and positive, got {dt!r}")
        if not math.isfinite(target_rate_scale) or not 0 < target_rate_scale <= 1:
            raise ValueError("invalid target rate scale")
        if not math.isfinite(calcium_clearance_scale) or not 1 <= calcium_clearance_scale <= 8:
            raise ValueError("invalid calcium clearance scale")
        if not math.isfinite(c.tau_ca) or c.tau_ca <= 0:
            raise ValueError("tau_ca must be finite and positive")
        if c.stochastic and (not math.isfinite(c.tau_ou) or c.tau_ou <= 0):
            raise ValueError("tau_ou must be finite and positive when stochastic noise is enabled")
        for name in ("c_m", "tau_d", "tau_d_apical", "phi_max", "tau_adapt"):
            value = float(getattr(c, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
        for name in ("g_l", "g_d", "g_a", "mg"):
            value = float(getattr(c, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        # v_star_d is the teacher's prediction, and its denominator is not
        # clamped. A disconnected basal compartment has no defined prediction.
        if c.g_l + c.g_d <= 0.0:
            raise ValueError("g_l + g_d must be positive for basal prediction")
        tau_adapt = float(c.tau_adapt)
        rho_tgt = float(getattr(c, "target_spike_rate", DEFAULT_TARGET_SPIKE_RATE))
        if not math.isfinite(rho_tgt) or not 0.0 < rho_tgt <= 1.0:
            raise ValueError("target_spike_rate must be a finite fraction in (0, 1], "
                             f"got {rho_tgt!r}")
        rho_tgt *= target_rate_scale
        if rho_tgt <= 0.0:
            raise ValueError("effective target_spike_rate underflowed to zero")
        theta_limit = float(getattr(c, "theta_homeostasis_limit", 32.0))
        theta_gain = float(getattr(c, "theta_homeostasis_gain", 0.15))
        homeostasis_tau_cfg = float(getattr(c, "theta_homeostasis_tau_ms", 1.0))
        if not math.isfinite(homeostasis_tau_cfg) or homeostasis_tau_cfg <= 0.0:
            raise ValueError("theta_homeostasis_tau_ms must be finite and positive, "
                             f"got {homeostasis_tau_cfg!r}")
        if not math.isfinite(theta_limit) or theta_limit < 0.0 or not math.isfinite(theta_gain):
            raise ValueError("theta homeostasis limit/gain must be finite and limit nonnegative")
        # Conductance tensors can be produced by direct external callers, not
        # only validated synaptic drives. Reject an invalid payload before a
        # compartment, its noise stream, or any homeostatic trace is advanced.
        if not isinstance(g_ampa, torch.Tensor):
            raise TypeError("g_ampa must be a tensor")
        if g_ampa.ndim != 2 or g_ampa.shape[0] == 0 or g_ampa.shape[1] != self.n:
            raise ValueError(f"g_ampa must have shape [batch, {self.n}], got {tuple(g_ampa.shape)}")
        if not isinstance(getattr(self, "v_s", None), torch.Tensor):
            raise RuntimeError(f"{self.name} has no dynamic state; call reset_state(batch) before step")
        # phi_max is used both to materialize rates and as their divisor.
        # A finite Python scalar below the tensor's positive range or above
        # its maximum otherwise creates zero/zero or inf/inf teaching errors
        # after all physical state has already advanced.
        if self.v_s.is_floating_point():
            rate_dtype = torch.promote_types(self.v_s.dtype, g_ampa.dtype)
            if rate_dtype.is_floating_point:
                info = torch.finfo(rate_dtype)
                if not info.tiny * info.eps <= float(c.phi_max) <= info.max:
                    raise ValueError("phi_max must be representable in physical rate dtype")
        if not math.isfinite(float(c.beta)) or float(c.beta) < 0.0:
            raise ValueError("phi beta must be finite and nonnegative")
        if not math.isfinite(float(c.refractory)) or float(c.refractory) < 0.0:
            raise ValueError("refractory interval must be finite and nonnegative")
        expected_state_shape = tuple(g_ampa.shape)
        # Reject malformed inputs before the first dendritic write. Some
        # callers use broadcast currents, but broadcasting must not introduce
        # a new neuron or batch axis into the physical state.
        event_tensors = [("g_ampa", g_ampa)]
        for name, value in (("g_nmda", g_nmda), ("g_gaba", g_gaba),
                            ("g_gaba_d", g_gaba_d), ("i_ext", i_ext),
                            ("ephaptic_mv", ephaptic_mv)):
            if value is None:
                if name in ("g_nmda", "g_gaba"):
                    raise ValueError(f"{name} must be a tensor")
                continue
            if not isinstance(value, torch.Tensor):
                if (name in ("i_ext", "ephaptic_mv") and isinstance(value, Real)
                        and math.isfinite(float(value))):
                    continue
                raise ValueError(f"{name} must be a tensor or valid scalar current")
            if value.device != g_ampa.device:
                raise ValueError(f"{name} device must match g_ampa")
            event_tensors.append((name, value))
            if tuple(value.shape) == expected_state_shape:
                continue
            try:
                shape = torch.broadcast_shapes(expected_state_shape, value.shape)
            except RuntimeError as exc:
                raise ValueError(f"{name} shape cannot broadcast to {expected_state_shape}") from exc
            if tuple(shape) != expected_state_shape:
                raise ValueError(f"{name} shape would change physical state shape")
        for name, value in event_tensors:
            if value.layout != torch.strided or value.is_complex():
                raise ValueError(f"{name} must be a dense real tensor")
        # One grouped host read on CUDA; do not synchronize once per input.
        finite_flags = torch.stack([torch.isfinite(value).all()
                                    for _, value in event_tensors]).cpu().tolist()
        for (name, _), finite in zip(event_tensors, finite_flags):
            if not finite:
                raise ValueError(f"{name} must contain only finite values")
        # These scalars appear in denominators, conductance multipliers and
        # threshold shifts. Reject singular or nonfinite parameters rather
        # than allowing a failed step to leave partially advanced voltage.
        for name, value in (("ach", ach), ("ne", ne), ("histamine", histamine),
                            ("nmda_gain", nmda_gain), ("p_rel", p_rel),
                            ("gaba_tonic", gaba_tonic), ("vth_shift", vth_shift),
                            ("rate_ceiling", rate_ceiling), ("ahp_block", ahp_block)):
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        for name in ("e_l", "e_cl", "e_k", "e_exc", "theta", "beta_adapt",
                     "k_atp", "k_girk", "allo_gain", "hist_theta_gain", "ado_theta_gain"):
            if not math.isfinite(float(getattr(c, name))):
                raise ValueError(f"{name} must be finite")
        if c.stochastic and (not math.isfinite(float(c.sigma)) or float(c.sigma) < 0.0):
            raise ValueError("sigma must be finite and nonnegative")
        if not math.isfinite(float(self.met_gain)):
            raise ValueError("met_gain must be finite")
        if integration_factors is not None and not isinstance(integration_factors, dict):
            raise TypeError("integration_factors must be a dictionary")
        if float(ach) == -0.5:
            raise ValueError("ach gives a singular M-current gain")
        if ahp_block is None and float(histamine) == -0.4:
            raise ValueError("histamine gives a singular AHP block")
        for state_name in ("v_s", "v_d", "v_a", "theta", "refr", "r_ip", "ip_gain", "theta_base"):
            state = getattr(self, state_name, None)
            if isinstance(state, torch.Tensor) and tuple(state.shape) != expected_state_shape:
                raise RuntimeError(
                    f"{self.name}.{state_name} has shape {tuple(state.shape)}, expected "
                    f"{expected_state_shape}; call reset_state(batch={g_ampa.shape[0]}) "
                    "when changing the pool batch size"
                )
            if isinstance(state, torch.Tensor) and state.device != g_ampa.device:
                raise RuntimeError(
                    f"{self.name}.{state_name} is on {state.device}, but input is on "
                    f"{g_ampa.device}; reset_state on the input device"
                )
        B = self.v_s
        dwell_ca_before = self.ca if capture_refractory_dwell else None
        dwell_energy_before = self.energy if capture_refractory_dwell else None

        # --- 1. Базальный дендрит: EXACT-STEP с разделением быстрой AMPA-атаки и медленного распада Murray/Hasson (P3) ---
        g_ff_eff = g_ampa.clamp(min=0.0) * p_rel
        g_d_tot = c.g_l + c.g_d + g_ff_eff
        v_d_inf = (c.g_l * c.e_l + c.g_d * B + g_ff_eff * c.e_exc) / g_d_tot.clamp(min=1e-6)
        # P3 (Murray et al. 2014; Hasson et al. 2015): захват входного спайка (v_d_inf > v_d)
        # идёт со скоростью открытия AMPA-каналов τ_rise = min(20 мс, τ_d), а удержание
        # контекста (v_d_inf <= v_d) затухает с собственной константой зоны τ_m(g) (до 680+ мс в PFC)!
        # I-06 opt-in basal attack constant; leave the legacy fall time intact.
        rise_cap = float(getattr(self, "basal_rise_cap_ms", 20.0))
        if not math.isfinite(rise_cap) or not 1.0 <= rise_cap <= 20.0:
            raise ValueError("basal_rise_cap_ms must be in [1,20]")
        tau_rise = min(rise_cap, float(c.tau_d))
        tau_base = torch.where(v_d_inf > self.v_d,
                               torch.full_like(self.v_d, tau_rise),
                               torch.full_like(self.v_d, float(c.tau_d)))
        tau_d_eff = (c.c_m * tau_base) / g_d_tot.clamp(min=1e-6)
        qd = torch.exp(-dt / tau_d_eff)
        next_v_d = (v_d_inf + (self.v_d - v_d_inf) * qd).clamp(-100.0, 40.0)

        # --- 2. Апикальный дендрит: EXACT-STEP (20% AMPA + 80% NMDA Jahr-Stevens + SST шунт) ---
        b_v = mg_block(self.v_a, c.mg)
        eff_nmda = 0.20 + 0.80 * nmda_gain * b_v
        g_fb_eff = g_nmda.clamp(min=0.0) * eff_nmda
        g_sst = torch.zeros_like(B) if g_gaba_d is None else g_gaba_d.clamp(min=0.0) * gaba_tonic
        g_a_tot = c.g_l + c.g_a + g_fb_eff + g_sst
        v_a_inf = (c.g_l * c.e_l + c.g_a * B + g_fb_eff * c.e_exc
                   + g_sst * c.e_cl) / g_a_tot.clamp(min=1e-6)
        tau_a_eff = (c.c_m * c.tau_d_apical) / g_a_tot.clamp(min=1e-6)
        qa = torch.exp(-dt / tau_a_eff)
        next_v_a = (v_a_inf + (self.v_a - v_a_inf) * qa).clamp(-100.0, 40.0)
        # An optional linear-attribution receipt is undefined at clipping.
        # Its admission must precede all state writes, including the OU draw.
        # The ordinary path commits the exact same clamped values as before.
        if integration_factors is not None and bool((
                ~torch.isfinite(next_v_d) | ~torch.isfinite(next_v_a)
                | (next_v_d <= -100) | (next_v_d >= 40)
                | (next_v_a <= -100) | (next_v_a >= 40)).any()):
            raise ValueError("Clipped or nonfinite dendritic voltage cannot be linearly attributed")
        self.v_d, self.v_a = next_v_d, next_v_a

        # Сохраняем токи для расчёта внеклеточного диполя LFP (Уровень 6)
        self.last_i_ff = g_ff_eff * (c.e_exc - self.v_d)
        self.last_i_fb = g_fb_eff * (c.e_exc - self.v_a)

        # --- 3. Сома: проводимости (не токи — Закон 3, шунт-физика) ---
        g_inh = g_gaba.clamp(min=0.0) * gaba_tonic * (1.0 + c.allo_gain * self.allo)
        # Keep compartment currents separate: PV acts at the soma, SST at the
        # apical dendrite. Folding SST into a soma-current estimate double
        # counted that pathway and made the E/I telemetry physically invalid.
        self.last_i_inh_soma = g_inh * (self.v_s - c.e_cl).clamp(min=0.0)
        self.last_i_inh_apical = g_sst * (self.v_a - c.e_cl).clamp(min=0.0)
        self.last_i_inh = self.last_i_inh_soma + self.last_i_inh_apical
        # Метаболический тормоз: KATP (ATP↓) + GIRK (Ado A1) → V_S к E_K.
        g_met = self.met_gain * (c.k_atp * (1.0 - self.energy) ** 2
                                 + c.k_girk * self.ado_i)
        # Мускариновый M-ток (Genesis §2.30): тормозит отклонение от медленной
        # базовой линии, подавляется ACh при фокусе внимания.
        m_inf = torch.sigmoid((self.v_s - (-45.0)) / 8.0)
        self.m_gate = self.m_gate + (m_inf - self.m_gate) * min(dt / 80.0, 1.0)
        self.m_baseline = self.m_baseline + (
            self.m_gate - self.m_baseline) * min(dt / 400.0, 1.0)
        m_release = 1.0 / (1.0 + ach / 0.5)
        g_m = 0.08 * m_release * (self.m_gate - self.m_baseline).clamp(min=0.0)
        h1_blk = (histamine / (histamine + 0.4)) if ahp_block is None else float(ahp_block)
        # CO (оксид углерода) открывает кальций-зависимые BK_Ca каналы (rate_ceiling),
        # защищая пирамиду от высокочастотного перегрева
        bk_gain = max(1.0, float(rate_ceiling))
        g_ahp = 0.08 * self.ca * (1.0 - h1_blk) * bk_gain
        g_gpcr = g_m + g_ahp
        ext = 0.0 if i_ext is None else i_ext
        if c.stochastic:
            # Уровень 2: Норадреналин (NE) через α2-рецепторы подавляет
            # коррелированный фоновый OU-шум, повышая отношение Сигнал/Шум (SNR)!
            ne_snr_damp = 1.0 / (1.0 + 1.5 * max(0.0, float(ne)))
            sigma_eff = c.sigma * ne_snr_damp
            ou_retention = math.exp(-dt / c.tau_ou)
            ou_innovation_scale = sigma_eff * math.sqrt(
                -math.expm1(-2.0 * dt / c.tau_ou) / 2.0)
            self.noise = self.noise * ou_retention + \
                randn_like(B, self) * ou_innovation_scale
        else:
            self.noise = torch.zeros_like(B)

        # --- сома: EXACT-STEP по проводимостям + эфаптическая связь LFP ---
        g_inh_tot = g_inh + g_met + g_gpcr  # все тормозные проводимости
        g_exc_tot = c.g_d + c.g_a           # связи с дендритами (к их V)
        g_tot = c.g_l + g_exc_tot + g_inh_tot
        eph_cur = 0.0 if ephaptic_mv is None else ephaptic_mv * c.g_l
        v_inf = (c.g_l * c.e_l + c.g_d * self.v_d + c.g_a * self.v_a
                 + g_inh * c.e_cl + (g_met + g_gpcr) * c.e_k
                 + ext + eph_cur + self.noise) / g_tot.clamp(min=1e-6)
        tau_eff = c.c_m / g_tot.clamp(min=1e-6)
        qs = torch.exp(-dt / tau_eff)
        self.v_s = v_inf + (B - v_inf) * qs

        # --- Спайк: адаптивный порог + апикальная фасилитация ---
        apical_plateau = 4.0 * torch.tanh(
            (self.v_a - (-60.0)).clamp(min=0.0) / 15.0)
        theta_eff = self.theta - vth_shift - 1.5 * ach - apical_plateau \
            + c.ado_theta_gain * self.ado_i \
            - c.hist_theta_gain * histamine   # H1: бодрость ↓Θ
        threshold_eff = theta_eff
        ip_gain_for_step = self.ip_gain
        refractory_dwell_raw_supra = None
        refractory_dwell_ref_blocked = None
        refractory_dwell_finite = None
        if capture_refractory_dwell:
            # Capture the exact values read by the hard comparator, before
            # either the metabolic output latch or the refractory decrement.
            # Normal inference allocates no diagnostic masks or reductions.
            refractory_dwell_finite = (
                torch.isfinite(self.v_s) & torch.isfinite(theta_eff)
                & torch.isfinite(self.refr))
            refractory_dwell_raw_supra = (
                refractory_dwell_finite & (self.v_s > theta_eff))
            refractory_dwell_ref_blocked = (
                refractory_dwell_raw_supra & (self.refr > 0.0))
        s = (self.v_s > theta_eff).float() * (self.refr <= 0).float()

        # --- Lab.html F#20, F#16, F#17, F#22: eLIF / mAdExp Metabolic Down-Phase Hysteresis Latch ---
        if getattr(self, "enable_elif_metabolic_gate", False):
            if not hasattr(self, "down_phase_mask") or self.down_phase_mask.shape != B.shape:
                self.down_phase_mask = torch.zeros_like(B, dtype=torch.bool)
            wake_cue = (g_ampa.abs() + g_nmda.abs()) >= self.wake_cue_threshold
            # Вход в даун-фазу: низкий АТФ (< theta_down_atp) ИЛИ глубокая ингибиция при отсутствии входа
            enter_down = (self.energy < self.theta_down_atp) | (
                (g_gaba > g_ampa + 0.15) & (~wake_cue) & (self.v_s < c.e_l - 1.5)
            )
            # Выход из даун-фазы (гистерезисная защёлка F#16 + реактивация <20 мс F#22):
            exit_down = (self.energy >= self.theta_up_atp) & wake_cue
            self.down_phase_mask = (self.down_phase_mask | enter_down) & (~exit_down)
            # This is an output/state latch: compartment, noise and conductance
            # calculations above have already run. It suppresses the emitted
            # spike and clamps soma state; it does not skip those computations.
            down_f = self.down_phase_mask.float()
            s = s * (1.0 - down_f)
            self.v_s = torch.where(self.down_phase_mask, B, self.v_s)
            if not getattr(self, "external_energy", False):
                self.energy = (self.energy + down_f * 0.008 * (1.0 - self.energy)).clamp(0.0, 1.0)
            self.last_down_phase_fraction = float(down_f.mean().item())
            self.cum_gated_energy_saved += self.last_down_phase_fraction
            self.cum_total_ticks += 1

        # Calibrate the next threshold from the membrane value that was
        # actually tested for a spike. The reset below must not make a
        # high-firing population look artificially hyperpolarized.
        v_s_pre_reset = self.v_s
        v_s_for_homeostasis = v_s_pre_reset.detach()
        # The partial reset is defined relative to rest. Homeostatic adaptation
        # can temporarily place theta below E_L; using (theta - E_L) directly
        # then turns a spike reset into a depolarizing jump. In that edge case,
        # reset to the lower of rest and the adaptive threshold instead.
        reset_level = self.theta.clamp(max=c.e_l)
        reset_drop = torch.where(
            self.theta >= c.e_l,
            (self.theta - c.e_l) * 0.5,
            v_s_pre_reset - reset_level,
        ).clamp(min=0.0)
        self.v_s = self.v_s - s * reset_drop
        if integration_factors is not None:
            # Passive attribution at the measured conductances. Read the
            # comparator and its reset before homeostasis changes theta.
            ds = (1 - qs) / g_tot.clamp(min=1e-6)
            dd = (1 - qd) / g_d_tot.clamp(min=1e-6)
            integration_factors.update(
                d_keep=qd, a_keep=qa, s_keep=qs,
                d_from_s=c.g_d * dd,
                a_from_s=c.g_a * (1 - qa) / g_a_tot.clamp(min=1e-6),
                s_from_d=c.g_d * ds, s_from_a=c.g_a * ds,
                d_input=dd * p_rel * (c.e_exc - c.e_l),
                down=(self.down_phase_mask.clone() if getattr(self, "enable_elif_metabolic_gate", False)
                      else torch.zeros_like(s, dtype=torch.bool)),
                reset=(s > 0) & (self.theta < c.e_l) & (reset_drop > 0))
        self.refr = (self.refr - 1.0).clamp(min=0.0) + s * c.refractory

        # --- Уровень 5 + Инновация 7: Информационная Интринсик-Пластичность Триша (Triesch 2005) ---
        # Максимизирует взаимную информацию при фиксированном бюджете АТФ (экспоненциальное
        # распределение частот со средним μ = rho_tgt), пробуждая молчащие клетки, укрощая
        # гиперактивные и сохраняя редкие высокоселективные концептуальные нейроны!
        if not hasattr(self, "r_ip"):
            self.r_ip = torch.full_like(s, 0.05)
            self.ip_gain = torch.ones_like(s)
            self.theta_base = torch.full_like(s, c.theta)
        alpha_ip = min(dt / 400.0, 1.0)
        self.r_ip = (1.0 - alpha_ip) * self.r_ip + alpha_ip * s
        rate_err = self.r_ip - rho_tgt
        # Градиент энтропии Триша: ΔΘ_i ∝ (r_i - μ) + 0.25·μ·((2 + 1/μ)r_i - r_i²/μ - 1)
        tiny_target = rho_tgt < torch.finfo(self.r_ip.dtype).tiny
        if tiny_target:
            # Algebraically push rho inside the clipped term, avoiding an
            # overflowing FP32 reciprocal at a valid, very small target.
            numerator = ((2.0 * rho_tgt) * self.r_ip + self.r_ip
                         - self.r_ip.square() - rho_tgt)
            triesch_grad = 0.75 * rate_err + 0.25 * numerator.clamp(
                -0.2 * rho_tgt, 0.2 * rho_tgt)
        else:
            triesch_grad = 0.75 * rate_err + 0.25 * rho_tgt * (
                (2.0 + 1.0 / rho_tgt) * self.r_ip - (self.r_ip ** 2) / rho_tgt - 1.0
            ).clamp(-0.2, 0.2)
        homeostasis_tau = max(dt, homeostasis_tau_cfg)
        # Exact first-order relaxation. The previous Euler step became a full
        # reset whenever dt >= tau and erased the distinct ALIF time constant.
        homeostasis_alpha = -math.expm1(-dt / homeostasis_tau)
        # Calibrate the population threshold to the measured voltage quantile
        # that corresponds to the target active fraction. This gives silent
        # checkpoints a real recovery path; a tiny rate error alone could need
        # thousands of tokens to close the observed membrane/threshold gap.
        target_quantile = 1.0 - rho_tgt
        n_pop = int(v_s_for_homeostasis.size(1))
        if n_pop <= 1:
            target_voltage = v_s_for_homeostasis
        else:
            q_pos = max(0.0, min(1.0, target_quantile)) * (n_pop - 1)
            q_lo = int(q_pos)
            q_frac = q_pos - q_lo
            v_lo = v_s_for_homeostasis.kthvalue(q_lo + 1, dim=1, keepdim=True).values
            if q_frac > 0.0 and q_lo + 1 < n_pop:
                v_hi = v_s_for_homeostasis.kthvalue(q_lo + 2, dim=1, keepdim=True).values
                target_voltage = v_lo + (v_hi - v_lo) * q_frac
            else:
                target_voltage = v_lo
        chemical_offset = (theta_eff.detach() - self.theta.detach())
        theta_target = (target_voltage - chemical_offset).expand_as(self.theta_base)
        # Keep Triesch's information-seeking term, and retain a slow rate-error
        # correction around the directly measured population target.
        theta_homeostasis = theta_gain * (self.r_ip - rho_tgt) * dt
        self.theta_base = (self.theta_base + homeostasis_alpha * (theta_target - self.theta_base)
                           + 0.015 * triesch_grad + theta_homeostasis).clamp(
            c.theta - theta_limit, c.theta + theta_limit)
        # Правило Триша для собственного гейна мембраны a_i:
        v_norm = ((self.v_s - c.e_l) / max(1.0, abs(c.theta - c.e_l))).clamp(0.0, 2.0)
        if tiny_target:
            # Multiply before dividing, with a wider exponent range, so a
            # zero voltage factor stays zero instead of 0 * inf -> NaN.
            scaled_error = (v_norm.double() * rate_err.double()) / rho_tgt
            da_ip = (0.002 * (1.0 / self.ip_gain.double().clamp(min=0.4)
                              - scaled_error)).to(self.ip_gain.dtype)
        else:
            da_ip = 0.002 * (1.0 / self.ip_gain.clamp(min=0.4) - v_norm * (rate_err / rho_tgt))
        self.ip_gain = (self.ip_gain + da_ip).clamp(0.5, 2.0)

        # ALIF adaptation relaxes toward theta_base only on tau_adapt. Population
        # calibration updates theta_base above; applying its alpha here as well
        # made the individual threshold snap to the population target every tick.
        alif_retention = math.exp(-dt / tau_adapt)
        self.theta = self.theta_base + (self.theta - self.theta_base) * alif_retention \
            + c.beta_adapt * s

        # Ca2+-след спайка (постсинаптический — драйвер 2-AG/NO/BDNF).
        # Exact first-order decay remains nonnegative even when dt exceeds tau_ca.
        residual = self.ca * math.exp(-dt / c.tau_ca)
        extra_ratio = _scaled_decay_ratio(dt, calcium_clearance_scale - 1.0, c.tau_ca)
        clearance_fraction = -math.expm1(-extra_ratio)
        removed = residual * clearance_fraction
        # When e^{-extra_ratio} is small, subtracting nearly equal materialized
        # values destroys the still-representable survivor. Switch only once
        # the subtraction's cancellation amplification exceeds 1/sqrt(eps)
        # in its actual storage dtype. At ordinary clearance the historical
        # subtraction and ATP pump receipt remain exactly unchanged.
        if extra_ratio > 0.0 and extra_ratio >= -0.5 * math.log(torch.finfo(residual.dtype).eps):
            survive_ratio = _scaled_decay_ratio(dt, calcium_clearance_scale, c.tau_ca)
            # s is FP32, so the resulting calcium owner can be at least FP32.
            # Do not destroy a survivor that fits that output dtype by first
            # materializing it in a reduced-precision pre-step calcium tensor.
            pre_ca = self.ca.to(torch.promote_types(self.ca.dtype, s.dtype))
            survivor = pre_ca * math.exp(-survive_ratio)
            if pre_ca.dtype != residual.dtype:
                removed = (pre_ca * math.exp(-dt / c.tau_ca)) * clearance_fraction
            self.ca = survivor + s
        else:
            self.ca = residual - removed + s
        self.last_scco_ca_removed = float(removed.mean())

        # --- Уровень 4 + P1: Метаболизм АТФ + Сомато-дендритная и Апикальная ошибка ---
        # Спайк тратит АТФ, а в покое глиальный лактатный шаттл медленно восстанавливает E_i
        if not getattr(self, "external_energy", False):
            self.energy = (self.energy - s * 0.004 + (1.0 - s) * 0.0004 * (1.0 - self.energy)
                           ).clamp(min=0.0, max=1.0)
        # Finish the ephemeral measurement only after this tick's calcium and
        # neuron-owned energy updates. Comparator masks still refer to the
        # exact pre-decrement/pre-latch values captured above.
        refractory_dwell_summary = None
        if capture_refractory_dwell:
            assert refractory_dwell_finite is not None
            assert refractory_dwell_raw_supra is not None
            assert refractory_dwell_ref_blocked is not None
            expiring = refractory_dwell_ref_blocked & (self.refr == 0.0)
            metabolic_enabled = bool(getattr(self, "enable_elif_metabolic_gate", False))
            metabolic_mask = self.down_phase_mask if metabolic_enabled else None
            if metabolic_mask is None:
                metabolic_open_for_expiring = expiring
                metabolic_blocked_tensor = torch.zeros((), dtype=torch.int64, device=s.device)
            else:
                metabolic_blocked_tensor = (refractory_dwell_raw_supra & metabolic_mask).sum().to(torch.int64).reshape(())
                metabolic_open_for_expiring = expiring & (~metabolic_mask)
            candidate_mask = metabolic_open_for_expiring & (s == 0.0)
            # Pack all 7 dwell counts into one D2H transfer (7->1 sync).
            dwell_counts = torch.stack((
                refractory_dwell_finite.sum().to(torch.int64).reshape(()),
                refractory_dwell_raw_supra.sum().to(torch.int64).reshape(()),
                refractory_dwell_ref_blocked.sum().to(torch.int64).reshape(()),
                expiring.sum().to(torch.int64).reshape(()),
                metabolic_blocked_tensor,
                candidate_mask.sum().to(torch.int64).reshape(()),
                (refractory_dwell_raw_supra & (s > 0.0)).sum().to(torch.int64).reshape(()),
            )).cpu().tolist()
            finite_count = int(dwell_counts[0])
            nonfinite_count = int(refractory_dwell_finite.numel() - finite_count)
            supra_count = int(dwell_counts[1])
            refractory_blocked_count = int(dwell_counts[2])
            expiring_count = int(dwell_counts[3])
            metabolic_blocked_count = int(dwell_counts[4])
            candidate_count = int(dwell_counts[5])
            emitted_count = int(dwell_counts[6])
            ca_before = dwell_ca_before.detach().float()
            ca_after = self.ca.detach().float()
            energy_before = dwell_energy_before.detach().float()
            energy_after = self.energy.detach().float()
            ahp_used = g_ahp.detach().float()
            # Pack all 13 dwell physical stats into one D2H transfer (13->1 sync).
            dwell_stats = torch.stack((
                ca_before.mean().reshape(()),
                ca_after.mean().reshape(()),
                (ca_after - ca_before).mean().reshape(()),
                ca_after.min().reshape(()),
                ca_after.max().reshape(()),
                energy_before.mean().reshape(()),
                energy_after.mean().reshape(()),
                (energy_after - energy_before).mean().reshape(()),
                energy_after.min().reshape(()),
                energy_after.max().reshape(()),
                ahp_used.mean().reshape(()),
                ahp_used.min().reshape(()),
                ahp_used.max().reshape(()),
            )).cpu().tolist()
            refractory_dwell_summary = {
                "valid": nonfinite_count == 0,
                "batch_size": int(self.v_s.shape[0]),
                "cell_count": int(self.v_s.numel()),
                "finite_count": finite_count,
                "nonfinite_count": nonfinite_count,
                "supra_count": supra_count,
                "refractory_blocked_supra_count": refractory_blocked_count,
                "refractory_expiring_supra_count": expiring_count,
                "metabolic_blocked_supra_count": metabolic_blocked_count,
                "emitted_supra_count": emitted_count,
                "qualifying_count": candidate_count if nonfinite_count == 0 else 0,
                "other_supra_blocker_count": max(
                    0, supra_count - emitted_count - candidate_count),
                "metabolic_gate_enabled": metabolic_enabled,
                "ca_before_mean": float(dwell_stats[0]),
                "ca_after_mean": float(dwell_stats[1]),
                "ca_delta_mean": float(dwell_stats[2]),
                "ca_after_min": float(dwell_stats[3]),
                "ca_after_max": float(dwell_stats[4]),
                "atp_before_mean": float(dwell_stats[5]),
                "atp_after_mean": float(dwell_stats[6]),
                "atp_delta_mean": float(dwell_stats[7]),
                "atp_after_min": float(dwell_stats[8]),
                "atp_after_max": float(dwell_stats[9]),
                "ahp_conductance_used_mean": float(dwell_stats[10]),
                "ahp_conductance_used_min": float(dwell_stats[11]),
                "ahp_conductance_used_max": float(dwell_stats[12]),
            }
        rate_d = self.phi(
            self.v_star_d(), theta=threshold_eff, ne=ne, ip_gain=ip_gain_for_step)
        rate_da = self.phi(
            self.v_star_da(), theta=threshold_eff, ne=ne, ip_gain=ip_gain_for_step)
        # Апикальный учитель (Sacramento et al. 2018; Mikulasch et al. 2023):
        # расхождение между потенциалом с учётом апикального входа V*_DA и чисто базальным V*_D
        # передаёт непрерывный градиент целевого предсказания сверху вниз даже без спайка!
        delta_apical = (rate_da - rate_d) / c.phi_max
        self.apical_error = delta_apical
        # Метаболическая цена спайка: при дефиците АТФ (1 - E_i) избыточные спайки
        # получают отрицательную поправку в локальной ошибке, обучая сеть экономить спайки!
        spike_cost = 0.25 * (1.0 - self.energy) * s
        err_local = (s - rate_d / c.phi_max) + 0.45 * delta_apical - spike_cost
        return NeuronOut(s=s, v_s=self.v_s, v_s_pre_reset=v_s_pre_reset,
                         v_d=self.v_d, v_a=self.v_a,
                         rate_d=rate_d, error=err_local,
                         energy=self.energy, ca=self.ca, theta_eff=threshold_eff,
                         refractory_dwell_summary=refractory_dwell_summary)
