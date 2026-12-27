"""Wave 41: causal prediction of profitable *witness search*, never a witness.

Only an independent bitwise native witness can omit a projection. A sleeping
or delayed predictor runs native integration on every unadmitted logical tick.
All times are selected observed wall costs, not ATP or an energy model.
"""
from collections import deque
from dataclasses import dataclass, field
import math


def _integer(x, lo, hi):
    return type(x) is int and lo <= x <= hi


def _number(x, lo, hi):
    return type(x) in (float, int) and math.isfinite(x) and lo <= x <= hi


@dataclass(frozen=True)
class MetabolicProfile:
    width: int
    fanout: int
    ticks: int
    retention_bin: int
    release_bin: int
    # Each zone preserves its position, density, gain and weight bin.
    zones: tuple

    def __post_init__(self):
        if (not _integer(self.width, 1, 2**31-1)
                or not _integer(self.fanout, 1, self.width)
                or not _integer(self.ticks, 1, 512)
                or not _integer(self.retention_bin, 0, 3)
                or not _integer(self.release_bin, 0, 3)
                or type(self.zones) is not tuple or not 1 <= len(self.zones) <= 64
                or any(type(z) is not tuple or len(z) != 3 or
                       not _integer(z[0], 0, 3) or not _integer(z[1], 0, 3) or
                       not _integer(z[2], 0, 3) for z in self.zones)):
            raise ValueError("metabolic profile")


def zone_profile(width, fanout, ticks, retention, release, counts, gains, weights):
    """Use only the currently held causal input; bins predict cost, not state."""
    if (not _integer(width, 1, 2**31-1) or not _number(retention, .35, .92)
            or not _number(release, 0, 2) or type(counts) is not tuple
            or type(gains) is not tuple or type(weights) is not tuple
            or not 1 <= len(counts) == len(gains) == len(weights) <= 64):
        raise ValueError("zone features")
    rows = []
    for count, gain, weight in zip(counts, gains, weights):
        if not _integer(count, 0, width) or not _number(gain, 0, 1) or not _number(weight, 0, 2):
            raise ValueError("zone features")
        density = 0 if count == 0 else 1 if count*4 <= width else 2 if count*2 <= width else 3
        rows.append((density, min(3, int(gain*4)), min(3, int(weight*2))))
    return MetabolicProfile(width, fanout, ticks, min(3, int((retention-.35)/.15)),
                            min(3, int(release*2)), tuple(rows))


@dataclass(frozen=True)
class PredictivePolicy:
    min_saved_checks: int = 8
    sentinel_samples: int = 3
    jitter: int = 4
    guard: int = 2
    validation_samples: int = 2
    lease_epochs: int = 3
    max_blind: int = 5
    max_age: int = 32
    max_trials: int = 18
    per_profile_trials: int = 4
    max_contexts: int = 32
    max_epochs: int = 4096
    idle_after: int = 6
    idle_epochs: int = 4
    margin: float = .02

    def __post_init__(self):
        for x, lo, hi in (
            (self.min_saved_checks, 1, 510), (self.sentinel_samples, 2, 8),
            (self.jitter, 0, 64), (self.guard, 1, 64),
            (self.validation_samples, 2, 4), (self.lease_epochs, 1, 16),
            (self.max_blind, 2, 32), (self.max_age, 4, 4096),
            (self.max_trials, 0, 4096), (self.per_profile_trials, 0, 128),
            (self.max_contexts, 1, 512), (self.max_epochs, 1, 4096),
            (self.idle_after, 1, 64), (self.idle_epochs, 1, 64),
        ):
            if not _integer(x, lo, hi):
                raise ValueError("predictive policy")
        if (self.validation_samples+self.lease_epochs > self.max_blind
                or self.sentinel_samples+self.max_blind > self.max_age
                or not _number(self.margin, 0, .5) or self.margin == 0):
            raise ValueError("predictive policy")


@dataclass(frozen=True)
class ProbePlan:
    serial: int
    ticks: int
    profile: MetabolicProfile | None
    first_probe: int | None
    reason: str


@dataclass
class _Cell:
    sentinels: deque = field(default_factory=deque)
    attempts: int = 0
    candidate: int | None = None
    candidate_kind: str | None = None
    candidate_costs: list = field(default_factory=list)
    started: int = 0
    base_cost: int = 0
    lease: int = 0
    blind: int = 0
    inhibited: bool = False


class Predictor:
    """One bounded, causal session on one sealed graph.

    A sentinel checks each eligible tick. Its first witness is exact;
    absence is right-censored at the final eligible tick. Delayed/sleep
    outcomes never enter the onset sample window. A probe at its first
    delayed check is left-censored and rejects the candidate.
    """
    def __init__(self, policy=PredictivePolicy()):
        if type(policy) is not PredictivePolicy:
            raise ValueError("predictive policy")
        self.policy = policy
        self.serial = 0
        self.pending = None
        self.cells = {}
        self.trials = 0
        self.idle_left = 0
        self.unpromising = 0
        self.exhausted = policy.max_trials < policy.validation_samples
        self.events = []
        self.history = []

    def needs_profile(self):
        if self.pending is not None or self.serial >= self.policy.max_epochs:
            raise ValueError("predictor lifecycle")
        # Global exhaustion does not kill a previously validated lease.
        # Idle means Always with no chemistry/density profiling.
        return not self.exhausted and self.idle_left == 0

    def _fresh(self, cell):
        while cell.sentinels and self.serial-cell.sentinels[0][0] > self.policy.max_age:
            cell.sentinels.popleft()
        if cell.candidate_kind is not None and self.serial-cell.started > self.policy.max_age:
            self._retire(cell, "age_expired")

    def _retire(self, cell, reason, *, inhibit=False):
        self.events.append(dict(serial=self.serial, reason=reason,
                                kind=cell.candidate_kind))
        cell.candidate = None
        cell.candidate_kind = None
        cell.candidate_costs.clear()
        cell.lease = 0
        cell.blind = 0
        cell.sentinels.clear()
        cell.inhibited |= inhibit

    def _nominate(self, cell, ticks):
        p = self.policy
        if cell.inhibited or len(cell.sentinels) < p.sentinel_samples:
            return None, None
        onsets = [x[1] for x in cell.sentinels]
        if all(x is None for x in onsets) and ticks-2 >= p.min_saved_checks:
            return "sleep", None
        if all(x is not None for x in onsets):
            first = min(onsets)-p.guard
            if max(onsets)-min(onsets) <= p.jitter and first >= p.min_saved_checks:
                return "delay", first
        return None, None

    def choose(self, profile, ticks):
        if (self.pending is not None or self.serial >= self.policy.max_epochs
                or not _integer(ticks, 1, 512)):
            raise ValueError("predictor decision")
        p = self.policy
        if self.exhausted:
            if profile is not None:
                raise ValueError("budget path must not profile")
            plan = ProbePlan(self.serial, ticks, None, 0, "budget_always")
        elif self.idle_left:
            if profile is not None:
                raise ValueError("idle path must not profile")
            self.idle_left -= 1
            plan = ProbePlan(self.serial, ticks, None, 0, "idle_always")
        elif profile is None:
            # Unsupported zone count: exact Always, no profile admission.
            plan = ProbePlan(self.serial, ticks, None, 0, "unsupported_always")
        else:
            if type(profile) is not MetabolicProfile or profile.ticks != ticks:
                raise ValueError("current predictive profile")
            if profile not in self.cells and len(self.cells) < p.max_contexts:
                self.cells[profile] = _Cell()
            cell = self.cells.get(profile)
            if cell is None:
                plan = ProbePlan(self.serial, ticks, profile, 0, "capacity_always")
            else:
                self._fresh(cell)
                if cell.candidate_kind is not None and cell.blind >= p.max_blind:
                    self._retire(cell, "resentinel")
                if cell.candidate_kind is None:
                    kind, first = self._nominate(cell, ticks)
                    if (kind is not None and self.trials+p.validation_samples <= p.max_trials
                            and cell.attempts+p.validation_samples <= p.per_profile_trials):
                        cell.candidate_kind, cell.candidate = kind, first
                        cell.started = cell.sentinels[0][0]
                        # Robust conservative selected-cost baseline.
                        cell.base_cost = min(s[2] for s in cell.sentinels)
                if cell.lease:
                    cell.blind += 1
                    plan = ProbePlan(self.serial, ticks, profile, cell.candidate,
                                     "lease_"+cell.candidate_kind)
                elif cell.candidate_kind is not None:
                    if self.trials >= p.max_trials or cell.attempts >= p.per_profile_trials:
                        self._retire(cell, "trial_budget_exhausted")
                        plan = ProbePlan(self.serial, ticks, profile, 0, "sentinel")
                    else:
                        self.trials += 1
                        cell.attempts += 1
                        cell.blind += 1
                        plan = ProbePlan(self.serial, ticks, profile, cell.candidate,
                                         "trial_"+cell.candidate_kind)
                else:
                    plan = ProbePlan(self.serial, ticks, profile, 0, "sentinel")
        self.pending = plan
        return plan

    def observe(self, plan, onset, checks, elapsed_ns):
        if (self.pending is None or plan is not self.pending
                or not _integer(checks, 0, 510) or not _integer(elapsed_ns, 1, 10**15)):
            raise ValueError("predictor receipt")
        first = plan.first_probe
        if onset is not None:
            if first is None or not _integer(onset, first, plan.ticks-3):
                raise ValueError("ineligible or unchecked witness")
            expected = onset-first+1
        else:
            expected = 0 if first is None else max(0, plan.ticks-2-first)
        if checks != expected:
            raise ValueError("witness count mismatch")
        p = self.policy
        cell = self.cells.get(plan.profile)
        cost = elapsed_ns
        if cell is not None and plan.reason == "sentinel":
            cell.sentinels.append((self.serial, onset, cost))
            while len(cell.sentinels) > p.sentinel_samples:
                cell.sentinels.popleft()
            # Purely cheap-context prediction. Early outcomes, inhibited
            # profiles, and insufficient horizon are non-opportunities.
            unpromising = (cell.inhibited or onset is not None and onset-p.guard < p.min_saved_checks
                           or plan.ticks-2 < p.min_saved_checks
                           or self.trials+p.validation_samples > p.max_trials
                           or cell.attempts+p.validation_samples > p.per_profile_trials
                           or (len(cell.sentinels) == p.sentinel_samples
                               and self._nominate(cell, plan.ticks)[0] is None))
            self.unpromising = self.unpromising+1 if unpromising else 0
        elif cell is not None and plan.reason.startswith(("trial_", "lease_")):
            self.unpromising = 0
            left_censored = first is not None and onset == first
            if left_censored:
                # Earlier first settlement is unknown, not equal to first.
                self._retire(cell, "left_censored_veto", inhibit=True)
            elif cost >= cell.base_cost*(1-p.margin):
                self._retire(cell, "cost_veto", inhibit=True)
            elif plan.reason.startswith("trial_"):
                cell.candidate_costs.append(cost)
                if len(cell.candidate_costs) == p.validation_samples:
                    cell.lease = p.lease_epochs
                    self.events.append(dict(serial=self.serial, reason="lease_admitted",
                                            kind=cell.candidate_kind,
                                            baseline_ns=cell.base_cost,
                                            worst_trial_ns=max(cell.candidate_costs)))
            else:
                cell.lease -= 1
                if not cell.lease:
                    self._retire(cell, "lease_complete")
        elif plan.reason not in ("idle_always", "budget_always"):
            self.unpromising += 1
        # A dormant path uses Always, never sleep. No profiling costs or
        # training on dormant receipts. Bounded resumption even if chemistry
        # changes while dormant.
        if self.unpromising >= p.idle_after:
            self.idle_left = p.idle_epochs
            self.unpromising = 0
        # No possible complete fresh trial and no active trial/lease:
        # permanently avoid expensive context extraction for this session.
        if self.trials >= p.max_trials:
            for c in self.cells.values():
                if c.candidate_kind is not None and not c.lease:
                    self._retire(c, "trial_budget_exhausted")
        if (self.trials+p.validation_samples > p.max_trials
                and not any(c.candidate_kind is not None for c in self.cells.values())):
            self.exhausted = True
        self.history.append(dict(serial=self.serial, reason=plan.reason,
                                 first_probe=first, onset=onset, checks=checks,
                                 elapsed_ns=cost))
        self.pending = None
        self.serial += 1
