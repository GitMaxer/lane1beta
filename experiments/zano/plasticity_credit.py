"""Wave46: bounded causal eligibility memory and budgeted contact credit.

Pure CPU NumPy research controller. No task labels in observation; no graph
mutation, no optimizer or native owner writes. Energy is a proposal-mass
proxy, not ATP consumption or wall-clock savings.
"""
from dataclasses import dataclass
import math
import numpy as np

MODES = ("native_raw", "native_budget", "history_budget", "dual",
         "dual_chemical", "dual_protected", "full")


@dataclass(frozen=True)
class CreditPolicy:
    budget: float = .035
    max_scale: float = 16.
    slow_decay: float = .975
    slow_mix: float = .8
    energy_floor: float = .15
    protection: float = .8
    importance_decay: float = .985

    def __post_init__(self):
        if not all(type(v) in (float, int) and math.isfinite(v)
                   for v in vars(self).values()):
            raise ValueError("finite policy")
        if not (0 < self.budget <= 1 and 1 <= self.max_scale <= 32
                and .85 < self.slow_decay < 1 and 0 <= self.slow_mix <= 1
                and 0 < self.energy_floor <= 1 and 0 <= self.protection < 1
                and 0 < self.importance_decay < 1):
            raise ValueError("policy bounds")


def _array(x, shape, lo, hi):
    if (not isinstance(x, np.ndarray) or x.dtype != np.float32
            or x.shape != shape or not np.isfinite(x).all()
            or np.any(x < lo) or np.any(x > hi)):
        raise ValueError("FP32 array domain")
    return x


@dataclass(frozen=True)
class Proposal:
    traces: tuple
    scale: float
    raw_mass: float
    routed_mass: float
    proposed_mass: float
    opposed_mass: float
    suppressed_mass: float


class CreditRouter:
    """One bounded memory per contact. Reset transient state explicitly at
    independent episode boundaries; consolidate only actual applied changes.
    The incremental signal is the *observable* nonnegative trace increment
    after native clamping, not a reconstruction of saturated events.
    """
    def __init__(self, targets, masks, mode="full", policy=CreditPolicy()):
        if mode not in MODES or type(policy) is not CreditPolicy:
            raise ValueError("mode/policy")
        if len(targets) != 2 or len(masks) != 2:
            raise ValueError("zonal/recurrent")
        z, r = targets
        if (z.ndim != 3 or r.ndim != 2 or z.shape[1:] != r.shape
                or min(z.shape) < 1 or z.size + r.size > 2_000_000):
            raise ValueError("graph domain")
        self.n = r.shape[0]
        self.targets = tuple(t.copy() for t in targets)
        self.masks = tuple(m.copy() for m in masks)
        for t, m in zip(self.targets, self.masks):
            if (t.dtype != np.int64 or m.dtype != np.bool_ or m.shape != t.shape
                    or np.any(t < 0) or np.any(t >= self.n)):
                raise ValueError("target or contact mask")
            t.flags.writeable = False
            m.flags.writeable = False
        self.mode, self.policy = mode, policy
        self.signed = self._zeros()
        self.importance = self._zeros()
        self.last_tick = -1
        self.pending = False
        self.reset_episode()

    def _zeros(self):
        return tuple(np.zeros(t.shape, dtype=np.float32) for t in self.targets)

    def reset_episode(self):
        if self.pending:
            raise ValueError("unsettled proposal")
        self.latest = self._zeros()
        self.history = self._zeros()
        self.fast = self._zeros()
        self.slow = self._zeros()
        self.observations = 0

    @property
    def retained_bytes(self):
        return sum(a.nbytes for group in (self.targets, self.masks, self.signed,
                   self.importance, self.latest, self.history, self.fast, self.slow)
                   for a in group)

    def observe(self, tick, traces, zone_gain):
        if (self.pending or type(tick) is not int or tick != self.last_tick + 1
                or len(traces) != 2):
            raise ValueError("observation order")
        values = tuple(_array(t, ref.shape, 0, 8)
                       for t, ref in zip(traces, self.targets))
        gain = _array(zone_gain, (self.targets[0].shape[0],), 0, 1)
        p = self.policy
        # Reliability of local transmission, not a calibrated metabolic cost.
        # No local receptor for recurrent contacts: use zone mean as heuristic.
        gates = (p.energy_floor + (1-p.energy_floor)*gain[:, None, None],
                 p.energy_floor + (1-p.energy_floor)*float(gain.mean()))
        if self.mode not in ("dual_chemical", "full"):
            gates = (1., 1.)
        for i, t in enumerate(values):
            if self.mode == "history_budget":
                self.history[i][:] += (t - self.history[i]) / (self.observations + 1)
            if self.mode.startswith("dual") or self.mode == "full":
                event = np.maximum(t - np.float32(.85)*self.latest[i], 0.)
                event *= self.masks[i]
                event *= gates[i]
                self.fast[i][:] = .85*self.fast[i] + event
                self.slow[i][:] = p.slow_decay*self.slow[i] + event
            self.latest[i][:] = t
        self.last_tick = tick
        self.observations += 1

    def propose(self, credit, learning_rate, da_gain, nmda_gain):
        if self.pending or not self.observations:
            raise ValueError("no unsettled observed evidence")
        credit = _array(credit, (self.n,), -1e3, 1e3)
        if not (math.isfinite(learning_rate) and 0 < learning_rate <= 1
                and math.isfinite(da_gain) and .25 <= da_gain <= 2
                and math.isfinite(nmda_gain) and .1 <= nmda_gain <= 2):
            raise ValueError("native gain domain")
        p = self.policy
        src = self.latest
        if self.mode == "history_budget":
            src = self.history
        elif self.mode.startswith("dual") or self.mode == "full":
            src = tuple((1-p.slow_mix)*f+p.slow_mix*s
                        for f, s in zip(self.fast, self.slow))
        traces, raw, routed, opposed, suppressed = [], 0., 0., 0., 0.
        for i, t in enumerate(src):
            t = t.copy()
            t *= self.masks[i]
            dst_credit = credit[self.targets[i]]
            coefficient = learning_rate*da_gain*(nmda_gain if i else 1.)
            mass = np.abs(t.astype(np.float64)*dst_credit)*coefficient
            raw += float(mass.sum())
            conflict = self.signed[i]*dst_credit < 0.
            opposed += float(mass[conflict].sum())
            if self.mode in ("dual_protected", "full"):
                consensus = np.clip(np.abs(self.signed[i]) /
                                    (self.importance[i]+1e-8), 0., 1.)
                t *= 1-p.protection*conflict*consensus
            newmass = float((np.abs(t.astype(np.float64)*dst_credit)*coefficient).sum())
            routed += newmass
            suppressed += max(0., float(mass.sum())-newmass)
            traces.append(t)
        # Exact pre-normalization L1 budget, up to bounded amplification.
        scale = (1. if self.mode == "native_raw" else
                 min(p.max_scale, p.budget/routed) if routed else 0.)
        self.pending = True
        return Proposal(tuple(traces), scale, raw, routed, routed*scale,
                        opposed, suppressed)

    def settle(self, deltas):
        """One settlement per proposal; signed consensus from *actual* native
        post-normalization change. Vacant contacts can never carry credit."""
        if not self.pending or len(deltas) != 2:
            raise ValueError("unmatched settlement")
        vals = tuple(_array(d, t.shape, -1., 1.)
                     for d, t in zip(deltas, self.targets))
        if any(np.any(d[~m] != 0) for d, m in zip(vals, self.masks)):
            raise ValueError("vacancy changed")
        decay = self.policy.importance_decay
        for i, d in enumerate(vals):
            self.signed[i][:] = decay*self.signed[i] + d
            self.importance[i][:] = decay*self.importance[i] + np.abs(d)
        self.pending = False
