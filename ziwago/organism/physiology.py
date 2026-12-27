"""Reduced, deliberately time-compressed v20 physiology (not biological calibration).

One NeuroChemistry owner, advanced in milliseconds, never by wave count. Loads
are supplied by the caller, including during sleep; there is no invented rest
load. ATP is a fractional pool, not a concentration of lactate. Extracellular
zonal adenosine and the global sleep-pressure filter are distinct states. The
calcium trace is normalized by its half-saturation before it contributes to
metabolic load; it is an activity trace, not a bounded ATP fraction.

Legacy ``update``/``ecb_update`` remain inherited for compatibility, but must not
be called alongside ``advance``. The v20 stepping entry point is ``advance``.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from numbers import Integral, Real
from typing import Dict
from weakref import WeakKeyDictionary

import torch

from ..chemistry.modulators import ChemState, NeuroChemistry, _relax
from ..config import ChemistryCfg


def _scalar(name: str, value, *, signed: bool = False) -> float:
    if isinstance(value, torch.Tensor):
        if value.ndim != 0 or value.is_complex() or value.dtype == torch.bool:
            raise ValueError(f"{name} must be a real scalar")
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar")
    value = float(value)
    if not math.isfinite(value) or (not signed and value < 0.0):
        raise ValueError(f"{name} must be finite" + ("" if signed else " and nonnegative"))
    return value


_MAX_FLOAT = float.fromhex("0x1.fffffffffffffp1023")
# Process-local admission memo. Only concrete config objects consisting
# entirely of immutable builtin scalar values can use this; each key/value
# identity is checked before reuse, not equality (which could let a tensor
# override masquerade as an equal float). No serialized runtime fields.
_VALIDATED_CONFIGS = WeakKeyDictionary()


def _same_immutable_values(current: dict, snapshot: dict) -> bool:
    return len(current) == len(snapshot) and all(
        key in snapshot and value is snapshot[key] for key, value in current.items())


def _runtime_config_scalar(name: str, value) -> None:
    """Validate immutable numeric config evidence without normalizing it."""
    if type(value) not in (int, float):
        if not isinstance(value, Real) or isinstance(value, bool):
            raise TypeError(f"{name} must be a real scalar")
    if not 0.0 <= value <= _MAX_FLOAT:
        raise ValueError(f"{name} must be finite and nonnegative")


def _scaled_nonnegative_product(*factors: float) -> float:
    """Rare overflow fallback: multiply nonnegative finite factors by exponent.

    The ordinary f_mod expression keeps its historical rounding.
    """
    for value in factors:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("plasticity gain factors must be finite and nonnegative")
    if any(value == 0.0 for value in factors):
        return 0.0
    mantissa, exponent = 1.0, 0
    for value in factors:
        m, e = math.frexp(value)
        mantissa *= m
        exponent += e
    try:
        return math.ldexp(mantissa, exponent)
    except OverflowError as exc:
        raise ValueError("plasticity gain exceeds finite representation") from exc


@dataclass
class PhysiologyConfig:
    """Explicit engineering constants; all times are compressed model ms.

    For constant effective load L, E' = r(1-E) - burn*L*E and
    A' = production*L*(1-A) - clearance*A. Thus both zonal pools stay
    in [0, 1] without an energy floor. Ca contributes an additive measured
    load. Control signals novelty/attention/stress/drive saturate at one;
    loads and Ca are not clipped. Normal chemistry time constants come from
    ChemistryCfg, except the explicitly compressed orexin time below.
    Legacy ado/lactate/bout gains are deliberately unused.
    """

    atp_recovery_tau_ms: float = 6000.0
    atp_burn_per_ms: float = 0.0002
    calcium_load_gain: float = 0.25
    sleep_recovery_multiplier: float = 3.0
    ado_production_per_ms: float = 0.0004
    ado_clearance_tau_ms: float = 6000.0
    sleep_ado_clearance_multiplier: float = 3.0
    process_s_tau_ms: float = 2000.0
    process_s_sleep_tau_ms: float = 1500.0
    process_s_wake_threshold: float = 0.25
    atp_wake_threshold: float = 0.8
    vlpo_tau_ms: float = 250.0
    ox_tau_ms: float = 500.0
    vlpo_pressure_gain: float = 12.0
    vlpo_ox_inhibition: float = 3.0
    ox_vlpo_inhibition: float = 4.0
    vlpo_sleep_threshold: float = 0.6
    vlpo_wake_threshold: float = 0.3
    ox_wake_threshold: float = 0.35
    ox_baseline: float = 0.6
    ox_drive_gain: float = 0.4
    nrem_min_ms: float = 2000.0
    rem_duration_ms: float = 1000.0
    # The nonlinear switch and pressure-coupled ACh source require substeps.
    integration_step_ms: float = 10.0
    phasic_reward_gain: float = 0.05
    phasic_limit: float = 2.0
    da_tonic_target: float = 0.5
    ne_baseline: float = 0.3
    ne_novelty_gain: float = 1.0
    ach_baseline: float = 0.4
    ach_attention_gain: float = 0.8
    # NREM suppresses wake attention quickly enough to expose the low-ACh SWR window.
    ach_nrem_tau_ms: float = 100.0
    ht_target: float = 0.3
    cort_baseline: float = 0.1
    cort_stress_gain: float = 1.0
    calcium_half_saturation: float = 0.5
    ecb_target_max: float = 1.2
    no_target_max: float = 1.0
    ach_ado_half_saturation: float = 0.6  # Hypothesized normalized pressure scale, not a measured constant.
    # Opt-in Phase 2 sleep-switch and dead-zone modes; popped when default so legacy snapshots stay byte-identical.
    plasticity_deadzone_mode: str = "hard_threshold"
    plasticity_pressure_taper: float = 0.10
    bistable_feedback_gain: float = 0.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if name == "plasticity_deadzone_mode":
                if value not in ("hard_threshold", "smooth_pressure"):
                    raise ValueError(f"Unknown plasticity_deadzone_mode: {value!r}")
                continue
            setattr(self, name, _scalar(name, value))
        self._validate_ranges()

    def _validate_runtime(self) -> None:
        # A mutable config may have been restored/edited without invoking
        # __post_init__. Do not normalize/replace values during a tick.
        for name in self.__dataclass_fields__:
            if name == "plasticity_deadzone_mode":
                continue
            _runtime_config_scalar(name, getattr(self, name))
        self._validate_ranges()

    def _validate_ranges(self) -> None:
        for name in (
            "atp_recovery_tau_ms", "ado_clearance_tau_ms", "process_s_tau_ms",
            "process_s_sleep_tau_ms", "vlpo_tau_ms", "ox_tau_ms", "nrem_min_ms",
            "rem_duration_ms", "integration_step_ms", "calcium_half_saturation",
            "sleep_recovery_multiplier", "sleep_ado_clearance_multiplier",
            "phasic_limit", "ach_ado_half_saturation", "ach_nrem_tau_ms",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        for name in (
            "process_s_wake_threshold", "atp_wake_threshold", "vlpo_sleep_threshold",
            "vlpo_wake_threshold", "ox_wake_threshold", "ox_baseline",
        ):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must lie strictly between zero and one")
        if self.vlpo_wake_threshold >= self.vlpo_sleep_threshold:
            raise ValueError("VLPO wake threshold must be below sleep threshold")
        if self.ox_wake_threshold >= self.ox_baseline:
            raise ValueError("orexin must be able to recover at zero drive")
        # Validate maximum reachable transmitter targets against the ranges
        # required by their existing consumers. Catch these at construction,
        # before chemistry advances the action/cortical clocks.
        if self.da_tonic_target > 2.0:
            raise ValueError("da_tonic_target must be in the ContextualActionGate range [0, 2]")
        if not 0.0 < self.ne_baseline <= 2.0:
            raise ValueError("ne_baseline must be positive and in the receptor range (0, 2]")
        if self.ne_baseline + self.ne_novelty_gain > 2.0:
            raise ValueError("maximum NE target must not exceed the chemistry state bound 2")
        if self.ach_baseline + self.ach_attention_gain > 2.0:
            raise ValueError("maximum ACh target must not exceed the action/state bound 2")
        if self.ht_target > 2.0:
            raise ValueError("ht_target must not exceed the action/state bound 2")
        if self.cort_baseline + self.cort_stress_gain > 2.0:
            raise ValueError("maximum cortisol target must not exceed the chemistry state bound 2")
        if self.ecb_target_max > 1.2:
            raise ValueError("ecb_target_max must not exceed the chemistry state bound 1.2")
        if self.plasticity_deadzone_mode not in ("hard_threshold", "smooth_pressure"):
            raise ValueError(f"Unknown plasticity_deadzone_mode: {self.plasticity_deadzone_mode!r}")
        if self.plasticity_pressure_taper <= 0.0:
            raise ValueError("plasticity_pressure_taper must be positive")
        if self.bistable_feedback_gain < 0.0:
            raise ValueError("bistable_feedback_gain must be nonnegative")


@dataclass
class V20ChemState(ChemState):
    da_phasic: float = 0.0  # Signed impulse trace; never folded into tonic da.


class OrganismPhysiology(NeuroChemistry):
    """Single, snapshot-safe chemistry owner with a hysteretic sleep switch.

    Zonal tensors are detached CPU float64 vectors (one entry per zone).
    ``tick`` counts positive-duration advance calls, not integration substeps.
    Zero-duration advances validate their inputs but are otherwise no-ops.
    """

    def __init__(self, n_zones: int, cfg: PhysiologyConfig | None = None,
                 chemistry_cfg: ChemistryCfg | None = None):
        if isinstance(n_zones, bool) or not isinstance(n_zones, Integral) or n_zones <= 0:
            raise ValueError("n_zones must be a positive integer")
        if cfg is not None and not isinstance(cfg, PhysiologyConfig):
            raise TypeError("cfg must be PhysiologyConfig")
        if chemistry_cfg is not None and not isinstance(chemistry_cfg, ChemistryCfg):
            raise TypeError("chemistry_cfg must be ChemistryCfg")
        self.physiology_cfg = cfg if cfg is not None else PhysiologyConfig()
        self.physiology_cfg.__post_init__()
        super().__init__(chemistry_cfg if chemistry_cfg is not None else ChemistryCfg())
        self._validate_chemistry_config()
        p = self.physiology_cfg
        self.n_zones = int(n_zones)
        self.s = V20ChemState(ox=p.ox_baseline)
        self.phase = "awake"
        # Keep the phase flag explicit instead of relying on the base chemistry
        # class to initialize it as a side effect.
        self.is_awake = True
        self.time_ms = 0.0
        self.tick = 0
        self.phase_elapsed_ms = 0.0
        self.zone_atp = torch.ones(self.n_zones, dtype=torch.float64)
        self.zone_ado = torch.zeros(self.n_zones, dtype=torch.float64)
        self.zone_load = torch.zeros(self.n_zones, dtype=torch.float64)
        self.vlpo = 0.0
        self.phase_events: list[dict] = []
        self.reward_events = 0
        self.last_reward: dict | None = None
        self.last_inputs: dict = {}

    def _validate_chemistry_config(self) -> None:
        for name in (
            "da_tau_phasic", "da_tau_tonic", "ne_tau", "ach_tau", "ht_tau",
            "cort_tau_nongenomic", "ecb_tau", "no_tau", "ecb_ic50", "theta_stress",
        ):
            value = getattr(self.cfg, name)
            _runtime_config_scalar(name, value)
            if value <= 0.0:
                raise ValueError(f"chemistry {name} must be positive")
        for name in ("alpha_da", "beta_ne", "kappa_ecb"):
            _runtime_config_scalar(name, getattr(self.cfg, name))
        for name in ("sleep_threshold", "theta_energy", "ox_collapse"):
            value = getattr(self.cfg, name)
            _runtime_config_scalar(name, value)
            if not 0.0 < value < 1.0:
                raise ValueError(f"chemistry {name} must lie between zero and one")
        p = self.physiology_cfg
        if p.process_s_wake_threshold >= self.cfg.sleep_threshold:
            raise ValueError("sleep-pressure wake threshold must be below sleep threshold")
        if p.atp_wake_threshold <= self.cfg.theta_energy:
            raise ValueError("ATP wake threshold must exceed plasticity threshold")
        if p.ox_wake_threshold <= self.cfg.ox_collapse:
            raise ValueError("orexin wake threshold must exceed collapse threshold")

    def _validate_configuration(self, *, fresh: bool = False) -> None:
        p, c = self.physiology_cfg, self.cfg
        memo_allowed = type(self) is OrganismPhysiology
        cached = _VALIDATED_CONFIGS.get(self) if memo_allowed and not fresh else None
        if cached is not None:
            old_p, old_c, p_snapshot, c_snapshot = cached
            if (type(p) is PhysiologyConfig and type(c) is ChemistryCfg
                    and p is old_p and c is old_c
                    and _same_immutable_values(vars(p), p_snapshot)
                    and _same_immutable_values(vars(c), c_snapshot)):
                return
        p._validate_runtime()
        self._validate_chemistry_config()
        # Concrete dataclasses with primitive scalar attributes only. A
        # subclass/custom object may compute values dynamically; always
        # revalidate it. Snapshots retain the original immutable objects.
        if (memo_allowed and type(p) is PhysiologyConfig and type(c) is ChemistryCfg
                and all(type(v) in (float, int) for v in vars(p).values())
                and all(type(v) in (float, int) for v in vars(c).values())):
            _VALIDATED_CONFIGS[self] = (p, c, vars(p).copy(), vars(c).copy())
        elif memo_allowed:
            _VALIDATED_CONFIGS.pop(self, None)

    def normalize_restored_state(self) -> Dict[str, Dict[str, float]]:
        """Normalize inherited axes and the signed v20 DA trace visibly."""
        # Revalidate mutable config objects at the restore boundary too: a
        # checkpoint must not postpone a cross-consumer error until its next tick.
        self._validate_configuration(fresh=True)
        self.physiology_cfg.__post_init__()
        report = super().normalize_restored_state()
        # A dataclass default can live on the class and make hasattr() true
        # even when an older unpickled instance never stored this field.
        if "da_phasic" not in vars(self.s):
            self.s.da_phasic = 0.0
            report["da_phasic"] = {
                "source": "legacy_state_default",
                "raw": None,
                "clamped": 0.0,
                "low": -float(self.physiology_cfg.phasic_limit),
                "high": float(self.physiology_cfg.phasic_limit),
            }
            return report
        try:
            raw = float(self.s.da_phasic)
        except (TypeError, ValueError) as exc:
            raise ValueError("restored da_phasic must be a real scalar") from exc
        limit = float(self.physiology_cfg.phasic_limit)
        clamped = min(limit, max(-limit, raw)) if math.isfinite(raw) else 0.0
        if clamped != raw:
            self.s.da_phasic = clamped
            report["da_phasic"] = {
                "raw": raw,
                "clamped": clamped,
                "low": -limit,
                "high": limit,
            }
        return report

    @property
    def process_s(self) -> float:
        # One authoritative pressure scalar, also visible through legacy s.ado.
        return self.s.ado

    @process_s.setter
    def process_s(self, value: float) -> None:
        self.s.ado = value

    def reward(self, rpe: float) -> dict:
        """Apply reward-linked DA and negative-outcome 5HT impulses."""
        rpe = _scalar("rpe", rpe, signed=True)
        self._validate_configuration()
        self._validate_owned_state()
        p = self.physiology_cfg
        # min/max are not validity checks: Python can turn NaN into a
        # plausible saturated level, hiding an invalid restored reward state.
        limit = _scalar("phasic_limit", p.phasic_limit)
        gain = _scalar("phasic_reward_gain", p.phasic_reward_gain)
        da_before = _scalar("da_phasic", self.s.da_phasic, signed=True)
        ht_before = _scalar("ht", self.s.ht)
        if limit <= 0.0 or not -limit <= da_before <= limit or ht_before > 2.0:
            raise ValueError("reward state must be within its physiological bounds")
        da_after = max(-limit, min(limit, da_before + gain * rpe))
        # Preserve the existing negative-RPE to patience response from
        # NeuroChemistry.update. Its receptor consumer is ContextualActionGate.
        ht_after = min(2.0, max(0.0, ht_before + max(0.0, -rpe) * 0.02))
        da_delta = da_after - da_before
        ht_delta = ht_after - ht_before
        if not math.isfinite(da_delta) or not math.isfinite(ht_delta):
            raise ValueError("reward impulse receipt exceeds finite representation")
        # Build the returned chemical receipt before committing either axis.
        # The bundle includes DA-phasic/5HT only as direct output scalars;
        # f_mod and p_release depend on other axes. Invalid unrelated
        # chemistry must not consume this reward transaction.
        result = self.bundle()
        result["da_phasic"], result["ht"] = da_after, ht_after
        if not all(math.isfinite(v) for v in result.values()
                   if isinstance(v, Real) and not isinstance(v, bool)):
            raise ValueError("reward bundle must contain finite chemical observations")
        self.s.da_phasic = da_after
        self.s.ht = ht_after
        # Integral subclasses (e.g. NumPy int64) have fixed-width arithmetic;
        # receipts are unbounded Python integer counts, never wrapping clocks.
        self.reward_events = int(self.reward_events) + 1
        self.last_reward = {
            "rpe": rpe,
            "delta": da_delta,
            "da_phasic_delta": da_delta,
            "ht_delta": ht_delta,
            "time_ms": self.time_ms,
            "tick": int(self.tick),
        }
        return result

    def request_sleep(self) -> dict:
        """Enter NREM explicitly, recording provenance without resetting pools.

        Repeated NREM requests are recorded but do not restart the dwell timer.
        """
        self._validate_configuration()
        self._validate_owned_state()
        old_phase, old_awake, old_elapsed = self.phase, self.is_awake, self.phase_elapsed_ms
        before_events = len(self.phase_events)
        self._transition("nrem", "requested", "requested")
        try:
            return self.bundle()
        except Exception:
            self.phase, self.is_awake, self.phase_elapsed_ms = old_phase, old_awake, old_elapsed
            del self.phase_events[before_events:]
            raise

    def _transition(self, phase: str, reason: str, provenance: str = "natural") -> None:
        self.phase_events.append({
            "event": "transition" if phase != self.phase else "sleep_request",
            "from": self.phase, "to": phase, "reason": reason,
            "provenance": provenance, "time_ms": self.time_ms, "tick": int(self.tick),
            "phase_elapsed_ms": self.phase_elapsed_ms,
            "process_s": self.process_s, "atp_mean": float(self.zone_atp.mean()),
            "vlpo": self.vlpo, "ox": self.s.ox,
        })
        if phase != self.phase:
            self.phase = phase
            self.phase_elapsed_ms = 0.0
        self.is_awake = phase == "awake"

    def _recovered(self) -> bool:
        p = self.physiology_cfg
        return (self.process_s <= p.process_s_wake_threshold
                and float(self.zone_atp.mean()) >= p.atp_wake_threshold
                and self.vlpo <= p.vlpo_wake_threshold
                and self.s.ox >= p.ox_wake_threshold)

    def _check_phase(self) -> None:
        p = self.physiology_cfg
        if self.phase == "awake":
            if (self.process_s >= self.cfg.sleep_threshold
                    and self.vlpo >= p.vlpo_sleep_threshold
                    and self.s.ox <= self.cfg.ox_collapse):
                self._transition("nrem", "sleep_pressure")
        elif self.phase == "nrem":
            if self.phase_elapsed_ms >= p.nrem_min_ms and self._recovered():
                self._transition("rem", "nrem_recovered")
        elif self.phase_elapsed_ms >= p.rem_duration_ms:
            # A bounded REM cannot force an unrecovered organism awake.
            if self._recovered():
                self._transition("awake", "rem_recovered")
            else:
                self._transition("nrem", "rem_recovery_lost")

    def _switch_targets(self, pressure: float, vlpo: float, ox: float,
                        drive: float) -> tuple[float, float]:
        p = self.physiology_cfg
        bistable_gain = float(getattr(p, "bistable_feedback_gain", 0.0))
        x = (p.vlpo_pressure_gain * (pressure - self.cfg.sleep_threshold)
             - p.vlpo_ox_inhibition * ox
             + (bistable_gain * (vlpo - 0.5) if bistable_gain > 0.0 else 0.0))
        # Stable sigmoid even for large configured gains.
        v_target = 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))
        ox_source = min(1.0, p.ox_baseline + p.ox_drive_gain * min(1.0, drive))
        return v_target, ox_source * math.exp(-p.ox_vlpo_inhibition * vlpo)

    def _ach_pressure_suppression(self, pressure: float) -> float:
        """Instantaneous source factor; no extra state or per-call ACh kick."""
        ratio = pressure / self.physiology_cfg.ach_ado_half_saturation
        # Multiplication saturates instead of raising on tiny valid pressure scales.
        return 1.0 / (1.0 + ratio * ratio)

    @staticmethod
    def _calcium_saturation(calcium: float, half_saturation: float) -> float:
        """Bounded Hill-1 calcium response shared by load and transmitter paths."""
        if calcium <= 0.0:
            return 0.0
        total = calcium + half_saturation
        if math.isfinite(total):
            return calcium / total
        # Positive finite operands can exceed the representable sum; reduce
        # by calcium in that exceptional case, without changing ordinary math.
        return 1.0 / (1.0 + half_saturation / calcium)

    @staticmethod
    def _tiny_pressure_step(old_pressure: float, old_ado: torch.Tensor,
                            ado_target: torch.Tensor, ado_rate: torch.Tensor,
                            x: float, dt: float) -> float:
        """Cancellation-resistant exact-filter limit for k*dt < 1e-8.

        The coefficient F is the integral of a rising ADO step through the
        pressure filter. Direct subtraction of two O(dt) terms loses the
        physically real O(dt**2) initial response. Series terms through
        fifth degree give double-precision relative accuracy for y<1e-4.
        """
        ax = -math.expm1(-x)
        y = ado_rate * dt
        small = y < 1e-4
        ys = torch.where(small, y, torch.zeros_like(y))
        f_series = (0.5 * x * ys) * (
            1.0 - (x + ys) / 3.0
            + (x * x + x * ys + ys.square()) / 12.0
            - (x**3 + x*x*ys + x*ys.square() + ys**3) / 60.0)
        # When y is not small, y >> x here. Scale out y so a finite y
        # product cannot overflow and y=+Inf has the correct fast-source limit.
        ratio = x / torch.where(small, torch.ones_like(y), y)
        f_large = (ax + ratio * torch.expm1(-y)) / (1.0 - ratio)
        f = torch.where(small, f_series, f_large)
        return (old_pressure + (float(old_ado.mean()) - old_pressure) * ax
                + float(((ado_target - old_ado) * f).mean()))

    def _integrate(self, effective_load: torch.Tensor, inputs: dict, dt: float) -> None:
        p, c, s = self.physiology_cfg, self.cfg, self.s
        sleeping = self.phase != "awake"
        recovery = (p.sleep_recovery_multiplier if sleeping else 1.0) / p.atp_recovery_tau_ms
        rate = recovery + p.atp_burn_per_ms * effective_load
        target = recovery / rate
        next_atp = target + (self.zone_atp - target) * torch.exp(-rate * dt)
        if recovery * dt < 1e-8:
            # Preserve the nonzero held source when the exponential rounds
            # to 1, whilst retaining default integration rounding.
            rate_dt = rate * dt
            next_atp = torch.where(rate_dt < 1e-8,
                self.zone_atp + (target - self.zone_atp) * -torch.expm1(-rate_dt),
                next_atp)
        self.zone_atp = next_atp
        s.lactate = float(self.zone_atp.mean())

        clearance = (p.sleep_ado_clearance_multiplier if sleeping else 1.0) / p.ado_clearance_tau_ms
        production = p.ado_production_per_ms * effective_load
        ado_rate = production + clearance
        ado_target = production / ado_rate
        ado_offset = self.zone_ado - ado_target
        ado_decay = torch.exp(-ado_rate * dt)
        old_pressure = self.process_s
        if sleeping:
            self.process_s *= math.exp(-dt / p.process_s_sleep_tau_ms)
        else:
            # Exact convolution of the zonal exponential sources with the
            # global linear pressure filter, rather than an endpoint Euler step.
            # Process S is intentionally a global mean-pressure signal; local
            # ATP/ADO state remains zonal and is not replaced by this average.
            k = 1.0 / p.process_s_tau_ms
            x = k * dt
            decay = math.exp(-x)
            if x < 1e-8:
                pressure = self._tiny_pressure_step(
                    old_pressure, self.zone_ado, ado_target, ado_rate, x, dt)
            else:
                delta = k - ado_rate
                gap = delta.abs()
                coincident = gap < 1e-12
                safe_delta = torch.where(coincident, torch.ones_like(delta), delta)
                difference = ado_decay - decay
                convolution = k * difference / safe_delta
                # Coincident-rate limit x*exp(-x) also tends to 0 when
                # x overflows. Do not feed IEEE Inf*0 to the pressure clamp.
                limit = x * decay if math.isfinite(x) else 0.0
                if decay == 0.0 and 0.0 < x < 800.0:
                    # Multiplying a prematurely underflowed exp by x
                    # can erase a still-representable subnormal limit.
                    limit = math.exp(math.log(x) - x)
                convolution = torch.where(coincident, torch.full_like(delta, limit), convolution)
                # Absolute coincidence preserves the historical small-gap
                # limit, but the adjacent branch can subtract nearly equal
                # rounded exponentials and lose several significant digits
                # even at 1ms. Evaluate a stable divided difference in the
                # ill-conditioned noncoincident region (dimensionless gap
                # <1e-9), plus the previously verified exceptional cases.
                threshold = 1e-9 / dt
                exceptional = dt > 1e4 or dt < 1e-3 or x > 100.0
                # One reduction on the ordinary CPU zonal path; materialize
                # additional masks only if a near-cancellation is possible.
                repair = None
                if exceptional or float(gap.min()) < threshold:
                    repair = ~coincident & (gap < threshold)
                    available = True if decay > 0.0 else (ado_decay > 0.0)
                    if decay == 0.0:
                        repair = repair & available
                    if exceptional:
                        separation = gap * dt
                        repair = (repair | (coincident & (separation >= 1e-8))
                                  | (~coincident & (difference == 0.0) & available))
                    if bool(repair.any()):
                        safe_gap = torch.where(repair, gap, torch.ones_like(gap))
                        stable = (k / safe_gap) * torch.maximum(ado_decay, torch.full_like(ado_decay, decay)) * (
                            -torch.expm1(-safe_gap * dt))
                        convolution = torch.where(repair, stable, convolution)
                weighted = ado_offset * convolution
                if decay == 0.0 and 0.0 < x < 800.0 and repair is not None:
                    # In this subnormal coincident limit, multiply the
                    # offset in log-space before rounding: rounding the
                    # tiny convolution first can induce double rounding.
                    weighted_limit = (ado_offset.sign() * torch.exp(
                        torch.log(ado_offset.abs()) + (math.log(x) - x)))
                    weighted = torch.where(coincident & ~repair, weighted_limit, weighted)
                mean_target = float(ado_target.mean())
                pressure = (mean_target + (old_pressure - mean_target) * decay
                            + float(weighted.mean()))
            self.process_s = max(0.0, min(1.0, pressure))
        next_ado = ado_target + ado_offset * ado_decay
        if clearance * dt < 1e-8:
            rate_dt = ado_rate * dt
            next_ado = torch.where(rate_dt < 1e-8,
                self.zone_ado - ado_offset * -torch.expm1(-rate_dt), next_ado)
        self.zone_ado = next_ado
        pressure_mid = (old_pressure + self.process_s) * 0.5

        # Exponential midpoint for the mutually inhibiting nonlinear switch.
        # The source targets are always finite and bounded, not per-call kicks.
        v_target, ox_target = self._switch_targets(old_pressure, self.vlpo, s.ox, inputs["drive"])
        v_mid = _relax(self.vlpo, v_target, p.vlpo_tau_ms, dt * 0.5)
        ox_mid = _relax(s.ox, ox_target, p.ox_tau_ms, dt * 0.5)
        v_target, ox_target = self._switch_targets(
            pressure_mid, v_mid, ox_mid, inputs["drive"])
        self.vlpo = _relax(self.vlpo, v_target, p.vlpo_tau_ms, dt)
        s.ox = _relax(s.ox, ox_target, p.ox_tau_ms, dt)
        s.da = _relax(s.da, p.da_tonic_target, c.da_tau_tonic, dt)
        s.da_phasic *= math.exp(-dt / c.da_tau_phasic)
        s.ne = _relax(s.ne, p.ne_baseline + p.ne_novelty_gain * min(1.0, inputs["novelty"]), c.ne_tau, dt)
        # Suppress the midpoint source, not the already relaxed concentration.
        nrem = self.phase == "nrem"
        ach_attention = 0.0 if nrem else min(1.0, inputs["attention"])
        ach_source = p.ach_baseline + p.ach_attention_gain * ach_attention
        ach_target = ach_source * self._ach_pressure_suppression(pressure_mid)
        ach_tau = p.ach_nrem_tau_ms if nrem else c.ach_tau
        s.ach = _relax(s.ach, ach_target, ach_tau, dt)
        s.ht = _relax(s.ht, p.ht_target, c.ht_tau, dt)
        s.cort = _relax(s.cort, p.cort_baseline + p.cort_stress_gain * min(1.0, inputs["stress"]), c.cort_tau_nongenomic, dt)
        ca_signal = self._calcium_saturation(inputs["ca_mean"], p.calcium_half_saturation)
        s.ecb = _relax(s.ecb, p.ecb_target_max * ca_signal, c.ecb_tau, dt)
        s.no = _relax(s.no, p.no_target_max * ca_signal, c.no_tau, dt)

    def _validated_fraction_pool(self, name: str) -> torch.Tensor:
        """State-neutral admission shared by readers and physical writers."""
        value = getattr(self, name)
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or not value.is_floating_point() or value.device.type != "cpu"
                or tuple(value.shape) != (self.n_zones,)):
            raise ValueError(f"{name} must be a floating CPU zonal vector")
        lo, hi = map(float, torch.aminmax(value))
        if not 0.0 <= lo <= hi <= 1.0:
            raise ValueError(f"{name} must be finite and in [0,1]")
        return value

    def _validate_owned_state(self) -> None:
        """Reject a malformed restored pool/phase before a physical write."""
        for name in ("zone_atp", "zone_ado"):
            self._validated_fraction_pool(name)
        self._validate_live_scalar_state()

    def _validate_live_scalar_state(self) -> None:
        """Shared admission of the physical transmitter/phase/clock owner.

        Keep standalone f_mod's legacy mathematical saturation behavior;
        publishing live actuator evidence requires the physical state bounds.
        """
        for name, value in (("process_s", self.process_s), ("vlpo", self.vlpo),
                            ("orexin", self.s.ox)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and in [0,1]")
        s = self.s
        for name in ("da", "ne", "ach", "ht", "cort"):
            if not 0.0 <= getattr(s, name) <= 2.0:
                raise ValueError(f"{name} must be finite and in [0,2]")
        if not 0.0 <= s.ecb <= 1.2:
            raise ValueError("ecb must be finite and in [0,1.2]")
        if not math.isfinite(s.no) or s.no < 0.0:
            raise ValueError("no must be finite and nonnegative")
        limit = self.physiology_cfg.phasic_limit
        if not -limit <= s.da_phasic <= limit:
            raise ValueError("da_phasic must be finite and within its signed limit")
        if (self.phase not in ("awake", "nrem", "rem") or type(self.is_awake) is not bool
                or self.is_awake != (self.phase == "awake")):
            raise ValueError("invalid physiology phase/awake state")
        if (not math.isfinite(self.time_ms) or self.time_ms < 0.0
                or not math.isfinite(self.phase_elapsed_ms) or self.phase_elapsed_ms < 0.0
                or isinstance(self.tick, bool) or not isinstance(self.tick, Integral) or self.tick < 0
                or not isinstance(self.phase_events, list)):
            raise ValueError("invalid physiology clock state")
        for name in ("ticks_awake", "ticks_asleep", "reward_events"):
            value = getattr(self, name)
            if ((type(value) is not int and (isinstance(value, bool) or not isinstance(value, Integral)))
                    or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer receipt count")

    def _advance_undo(self):
        """Lightweight local undo for an exceptional later substep.

        The native integrator replaces its zonal tensors rather than editing
        them in-place, writes only scalar chemistry fields, and appends
        phase receipts. Holding the old references preserves their exact
        tensors/identity without a clone of the organism or event history.
        """
        names = ("zone_atp", "zone_ado", "zone_load", "last_inputs",
                 "phase", "is_awake", "time_ms", "tick", "phase_elapsed_ms",
                 "vlpo", "ticks_awake", "ticks_asleep")
        return ({name: getattr(self, name) for name in names},
                self.s, vars(self.s).copy(), self.phase_events, len(self.phase_events))

    def _restore_advance_undo(self, undo) -> None:
        attrs, state, scalar_values, events, event_count = undo
        for name, value in attrs.items():
            setattr(self, name, value)
        self.s = state
        vars(state).clear()
        vars(state).update(scalar_values)
        self.phase_events = events
        del events[event_count:]

    def advance(self, zone_load: torch.Tensor, *, ca_mean: float = 0.0,
                ca_by_zone: torch.Tensor | None = None,
                novelty: float = 0.0, attention: float = 0.0, stress: float = 0.0,
                drive: float = 0.0, dt_ms: float = 1.0) -> dict:
        """Advance measured physiology; validate every input before mutation."""
        if not isinstance(zone_load, torch.Tensor):
            raise TypeError("zone_load must be a tensor")
        if zone_load.ndim != 1 or zone_load.shape[0] != self.n_zones:
            raise ValueError(f"zone_load must have shape ({self.n_zones},)")
        if zone_load.layout != torch.strided or zone_load.is_complex() or zone_load.dtype == torch.bool:
            raise ValueError("zone_load must be a dense real numeric tensor")
        load = zone_load.detach().to(device="cpu", dtype=torch.float64, copy=True)
        load_lo, load_hi = map(float, torch.aminmax(load))
        if not math.isfinite(load_lo) or not math.isfinite(load_hi) or load_lo < 0.0:
            raise ValueError("zone_load must be finite and nonnegative")
        inputs = {name: _scalar(name, value) for name, value in (
            ("ca_mean", ca_mean), ("novelty", novelty), ("attention", attention),
            ("stress", stress), ("drive", drive),
        )}
        if ca_by_zone is None:
            calcium = torch.full((self.n_zones,), inputs["ca_mean"], dtype=torch.float64)
            calcium_source = "legacy_global_mean"
        else:
            if not isinstance(ca_by_zone, torch.Tensor):
                raise TypeError("ca_by_zone must be a tensor when provided")
            if (ca_by_zone.ndim != 1 or ca_by_zone.shape[0] != self.n_zones
                    or ca_by_zone.layout != torch.strided or ca_by_zone.is_complex()
                    or ca_by_zone.dtype == torch.bool):
                raise ValueError(f"ca_by_zone must be a dense real tensor of shape ({self.n_zones},)")
            calcium = ca_by_zone.detach().to(device="cpu", dtype=torch.float64, copy=True)
            calcium_source = "per_zone_measurement"
            ca_lo, ca_hi = map(float, torch.aminmax(calcium))
            if not math.isfinite(ca_lo) or not math.isfinite(ca_hi) or ca_lo < 0.0:
                raise ValueError("ca_by_zone must be finite and nonnegative")
        dt = _scalar("dt_ms", dt_ms)
        self._validate_configuration()
        end_time = self.time_ms + dt
        p = self.physiology_cfg
        calcium_load_signal = self._calcium_saturation(
            inputs["ca_mean"], p.calcium_half_saturation)
        calcium_total = calcium + p.calcium_half_saturation
        calcium_load_signal_by_zone = calcium / calcium_total
        # The overflow branch is only reachable for extreme finite inputs
        # and custom half-saturations. The ordinary tensor expression is
        # unchanged; avoid dividing by zero in unselected positions.
        if p.calcium_half_saturation >= 1e291 and bool(torch.isinf(calcium_total).any()):
            calcium_load_signal_by_zone = torch.where(
                torch.isinf(calcium_total),
                1.0 / (1.0 + p.calcium_half_saturation / calcium),
                calcium_load_signal_by_zone)
        effective_load = load + p.calcium_load_gain * calcium_load_signal_by_zone
        min_load, max_load = map(float, torch.aminmax(effective_load))
        if not math.isfinite(end_time) or not math.isfinite(min_load) or not math.isfinite(max_load):
            raise ValueError("inputs overflow the physiology clock or rates")
        # Positive relaxation rates are required in both phases. Each
        # summand may be finite yet their sum overflow, or a reciprocal
        # of a tiny positive custom tau may itself be nonfinite.
        recovery = max(1.0, p.sleep_recovery_multiplier) / p.atp_recovery_tau_ms
        clearance = max(1.0, p.sleep_ado_clearance_multiplier) / p.ado_clearance_tau_ms
        atp_rate = recovery + p.atp_burn_per_ms * max_load
        ado_rate = clearance + p.ado_production_per_ms * max_load
        pressure_rate = 1.0 / p.process_s_tau_ms
        # Previous admission checked only the fastest phase/highest load,
        # missing zero-rate underflow in a slower phase at idle.
        min_atp_rate = (min(1.0, p.sleep_recovery_multiplier) / p.atp_recovery_tau_ms
                        + p.atp_burn_per_ms * min_load)
        min_ado_rate = (min(1.0, p.sleep_ado_clearance_multiplier) / p.ado_clearance_tau_ms
                        + p.ado_production_per_ms * min_load)
        if not all(math.isfinite(r) and r > 0.0 for r in (
                atp_rate, ado_rate, pressure_rate, min_atp_rate, min_ado_rate)):
            raise ValueError("inputs overflow the physiology clock or rates")
        if dt == 0.0:
            return self.bundle()
        self._validate_owned_state()
        # DA/NE relax toward bounded targets. Only extreme configured
        # coefficients can make their reachable raw sum nonrepresentable.
        # Do not let a physical advance commit before its final bundle
        # fails: the attenuation can itself change over the interval.
        c = self.cfg
        if c.alpha_da > _MAX_FLOAT / 4.0 or c.beta_ne > _MAX_FLOAT / 4.0:
            da_bound = max(self.s.da, p.da_tonic_target)
            ne_bound = max(self.s.ne, p.ne_baseline + p.ne_novelty_gain)
            if not math.isfinite(c.alpha_da * da_bound + c.beta_ne * ne_bound):
                raise ValueError("reachable unattenuated plasticity gain exceeds finite representation")
        # With huge dt (or an extreme configured integration step), float
        # subtraction can leave remaining unchanged forever. Conversely,
        # a positive duration smaller than the clock ULP cannot advance
        # physical time. Reject before touching load, ledger or tick.
        first_step = min(dt, p.integration_step_ms)
        # Match the first known positive phase boundary as well. A valid
        # nominal substep is not enough if a shorter current REM/NREM
        # dwell would record a transition at an unchanged physical time.
        if self.phase == "rem" and self.phase_elapsed_ms < p.rem_duration_ms:
            first_step = min(first_step, p.rem_duration_ms - self.phase_elapsed_ms)
        elif self.phase == "nrem" and self.phase_elapsed_ms < p.nrem_min_ms:
            first_step = min(first_step, p.nrem_min_ms - self.phase_elapsed_ms)
        expired_rem = self.phase == "rem" and self.phase_elapsed_ms >= p.rem_duration_ms
        if (end_time <= self.time_ms or first_step <= 0.0
                or dt - first_step >= dt or self.time_ms + first_step <= self.time_ms
                or (not expired_rem and self.phase_elapsed_ms + first_step <= self.phase_elapsed_ms)):
            raise ValueError("duration cannot advance the represented physiology clock")

        # Only a multi-substep advance (or zero-time REM reconciliation)
        # can encounter a later, state-dependent, unrepresentable boundary.
        # Ordinary one-step ticks retain their no-snapshot hot path.
        undo = self._advance_undo() if dt > first_step or expired_rem else None
        self.zone_load = load
        self.last_inputs = {
            **inputs,
            "calcium_load_signal": calcium_load_signal,
            "calcium_load_signal_by_zone": calcium_load_signal_by_zone.tolist(),
            "calcium_by_zone": calcium.tolist(),
            "calcium_source": calcium_source,
            "effective_load": effective_load.tolist(),
            "dt_ms": dt,
        }
        self.tick = int(self.tick) + 1
        remaining = dt
        elapsed = correction = 0.0
        try:
            while remaining > 0.0:
                step = min(remaining, p.integration_step_ms)
                if self.phase == "rem":
                    step = min(step, p.rem_duration_ms - self.phase_elapsed_ms)
                elif self.phase == "nrem" and self.phase_elapsed_ms < p.nrem_min_ms:
                    step = min(step, p.nrem_min_ms - self.phase_elapsed_ms)
                if step <= 0.0:
                    # An expired restored REM dwell can already be past its
                    # boundary; reconcile it without inventing time.
                    old_phase = self.phase
                    self._check_phase()
                    if self.phase == old_phase:
                        raise RuntimeError(f"Non-positive physiology substep in {self.phase!r} phase")
                    continue
                next_time = self.time_ms + step
                next_dwell = self.phase_elapsed_ms + step
                next_remaining = remaining - step
                if undo is not None:
                    # Independent compensated relative elapsed sum is used
                    # only to identify a phantom endpoint remainder from
                    # repeated subtraction (e.g. ten 0.1ms substeps of 1ms).
                    # It must never erase a real positive later phase gap.
                    corrected_step = step - correction
                    next_elapsed = elapsed + corrected_step
                    correction = (next_elapsed - elapsed) - corrected_step
                    elapsed = next_elapsed
                    if next_remaining > 0.0 and elapsed == dt:
                        next_remaining = 0.0
                        next_time = end_time
                # A tiny positive later phase gap can fail to advance
                # absolute time or its own elapsed counter/remaining budget.
                # A final rounding overshoot is limited to the admitted
                # endpoint *before* recording its phase transition.
                if next_remaining == 0.0 and next_time > end_time:
                    next_time = end_time
                if (next_time <= self.time_ms or next_dwell <= self.phase_elapsed_ms
                        or next_remaining >= remaining or next_time > end_time
                        or (next_remaining > 0.0 and next_time >= end_time)):
                    raise ValueError("later substep cannot advance the represented physiology clock")
                self._integrate(effective_load, inputs, step)
                self.time_ms = next_time
                self.phase_elapsed_ms = next_dwell
                remaining = next_remaining
                self._check_phase()
            self.time_ms = end_time
            self.ticks_awake = int(self.ticks_awake) + int(self.is_awake)
            self.ticks_asleep = int(self.ticks_asleep) + int(not self.is_awake)
            return self.bundle()
        except Exception:
            if undo is not None:
                self._restore_advance_undo(undo)
            raise

    def f_mod(self, energy_ok: float = 1.0) -> float:
        """A genuinely zero gate in sleep, energy deficit or high pressure.

        The optional legacy energy_ok can further suppress, never override,
        measured mean ATP. No positive floor is applied to the resulting gate.
        """
        energy_ok = _scalar("energy_ok", energy_ok)
        # An admissible mean can conceal a negative or over-full zone.
        # This reader authorizes real learning before the next physical tick.
        try:
            energy = float(self._validated_fraction_pool("zone_atp").mean())
        except ValueError as exc:
            raise ValueError(f"plasticity energy and pressure: {exc}") from exc
        if not 0.0 <= energy <= 1.0 or not 0.0 <= self.process_s <= 1.0:
            raise ValueError("plasticity energy and pressure must be finite and in [0,1]")
        if self.phase != "awake" or not self.is_awake or energy <= self.cfg.theta_energy:
            return 0.0
        deadzone_mode = str(getattr(self.physiology_cfg, "plasticity_deadzone_mode", "hard_threshold"))
        pressure_gate = 1.0
        if deadzone_mode == "smooth_pressure":
            if self.process_s >= self.cfg.sleep_threshold:
                taper = float(getattr(self.physiology_cfg, "plasticity_pressure_taper", 0.10))
                pressure_gate = max(0.0, 1.0 - (self.process_s - self.cfg.sleep_threshold) / taper)
                if pressure_gate == 0.0:
                    return 0.0
        elif self.process_s >= self.cfg.sleep_threshold:
            return 0.0
        raw = self.cfg.alpha_da * self.s.da + self.cfg.beta_ne * self.s.ne
        if math.isnan(raw):
            raise ValueError("plasticity chemical drive must be finite or representably attenuated")
        chemical = max(0.0, raw)
        ecb_gate = max(0.0, 1.0 - self.cfg.kappa_ecb * self.s.ecb)
        modulation = min(1.0, energy_ok) * pressure_gate
        # A closed gate is exactly zero even when a large finite DA/NE
        # coefficient overflows the unattenuated sum; Inf*0 is not a
        # physiological observation.
        if ecb_gate == 0.0 or modulation == 0.0:
            return 0.0
        cort_gate = self.phi_cort()
        if math.isfinite(chemical):
            return chemical * ecb_gate * cort_gate * energy * modulation
        common = (ecb_gate, cort_gate, energy, modulation)
        result = (_scaled_nonnegative_product(self.cfg.alpha_da, self.s.da, *common)
                  + _scaled_nonnegative_product(self.cfg.beta_ne, self.s.ne, *common))
        if not math.isfinite(result):
            raise ValueError("plasticity gain exceeds finite representation")
        return result

    def bundle(self) -> dict:
        try:
            self._validate_live_scalar_state()
        except (ValueError, TypeError) as exc:
            raise ValueError(f"chemical bundle: {exc}") from exc
        result = {name: float(getattr(self.s, name)) for name in (
            "ach", "ne", "da", "da_phasic", "ht", "ox", "ado", "cort", "ecb", "no", "lactate",
        )}
        # lactate remains a legacy compatibility alias; the owned quantity is
        # the fractional zonal ATP pool, not a modeled lactate concentration.
        gain = self.f_mod()  # admits every ATP zone before publishing the receipt
        result["atp_mean"] = float(self.zone_atp.mean())
        result.update(p_release=float(self.p_release()), f_mod=float(gain))
        # This receipt is also consumed by pre-tick dwell planning, not
        # only by advance(). Never publish a NaN chemical actuator for a
        # restored state that has not passed physical admission yet.
        if (not all(math.isfinite(v) for v in result.values())
                or not math.isfinite(self.time_ms)
                or (type(self.tick) is not int and (isinstance(self.tick, bool) or not isinstance(self.tick, Integral)))
                or self.tick < 0):
            raise ValueError("chemical bundle must contain finite observations and a nonnegative integer tick")
        result.update(awake=bool(self.is_awake), phase=self.phase,
                      time_ms=self.time_ms, tick=int(self.tick))
        return result

    def telemetry(self) -> dict:
        """Detached JSON-safe values; no tensors, owners or core references."""
        return {
            **self.bundle(), "phase_elapsed_ms": self.phase_elapsed_ms,
            "process_s": self.process_s, "vlpo": self.vlpo,
            # Current-state factor, not the last substep's midpoint target.
            "ach_pressure_suppression": self._ach_pressure_suppression(self.process_s),
            "n_zones": self.n_zones,
            "zone_atp": self.zone_atp.tolist(), "zone_ado": self.zone_ado.tolist(),
            "zone_load": self.zone_load.tolist(), "state": asdict(self.s),
            "physiology_config": asdict(self.physiology_cfg),
            "chemistry_config": asdict(self.cfg),
            "last_inputs": deepcopy(self.last_inputs),
            "reward_events": self.reward_events,
            "last_reward": None if self.last_reward is None else dict(self.last_reward),
            "phase_events": [dict(event) for event in self.phase_events],
        }
