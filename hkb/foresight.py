"""One-step hazard learning and strictly sequential, budgeted inspections."""
from dataclasses import dataclass
from math import ceil
import numpy as np
from .continuity import LiveMonitor
from .core import digest
from .panels import Origin
from .witness import Source


@dataclass(frozen=True)
class History:
    source: Source
    telemetry: tuple
    events: tuple

    def __post_init__(self):
        if (not isinstance(self.source, Source) or type(self.telemetry) is not tuple
                or type(self.events) is not tuple or len(self.events) < 4
                or np.shape(self.telemetry) != (len(self.events), 4)
                or any(type(row) is not tuple for row in self.telemetry)
                or not np.isfinite(self.telemetry).all()
                or any(type(e) is not bool for e in self.events)):
            raise ValueError("one four-channel reading and a change flag per tick")

    @property
    def origin(self):
        return Origin(self.source.groups, frozenset([digest(self.telemetry)]),
                      frozenset([digest([self.telemetry, self.events])]))


def features(past):
    """The row at t is not yet available when forecasting the hazard for t."""
    recent = np.zeros((3, 4))
    if len(past):
        rows = np.asarray(past[-3:], dtype=float)
        if rows.shape != (min(3, len(past)), 4) or not np.isfinite(rows).all():
            raise ValueError("expected lagged four-channel readings")
        recent[:len(rows)] = rows[::-1]
    return np.concatenate((recent.ravel(), recent[0]-recent[1]))


def sigmoid(v):
    return 1/(1+np.exp(-np.clip(v, -40, 40)))


@dataclass(frozen=True)
class Hazard:
    center: tuple
    scale: tuple
    coefficients: tuple
    origin: Origin

    def risk(self, past):
        x = (features(past)-self.center)/self.scale
        return float(sigmoid(self.coefficients[0]+x@self.coefficients[1:]))


def learn_hazard(episodes):
    """Ridge logistic regression on historical transitions only."""
    origin = Origin(frozenset(), frozenset(), frozenset())
    rows, flags = [], []
    for episode in episodes:
        origin = origin.separate(episode.origin)
        rows.extend(features(episode.telemetry[:t]) for t in range(len(episode.events)))
        flags.extend(episode.events)
    if len(set(flags)) < 2 or min(flags.count(False), flags.count(True)) < 4:
        raise ValueError("insufficient event diversity")
    x, y = np.array(rows), np.array(flags, dtype=float)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    table = np.column_stack((np.ones(len(y)), (x-center)/scale))
    beta = np.zeros(table.shape[1])
    ridge = np.eye(len(beta))*2.
    ridge[0, 0] = 0.
    for _ in range(50):
        p = sigmoid(table@beta)
        gradient = table.T@(p-y)+ridge@beta
        curvature = table.T@((p*(1-p))[:, None]*table)+ridge
        step = np.linalg.solve(curvature, gradient)
        beta -= step
        if np.max(abs(step)) < 1e-8:
            break
    return Hazard(tuple(center.tolist()), tuple(scale.tolist()), tuple(beta.tolist()), origin)


@dataclass(frozen=True)
class Appointment:
    time: int
    probability: float | None
    inspect: bool
    reason: str


class Foresight:
    """Plan, act, then ingest this tick's telemetry. No future tape is passed in."""
    def __init__(self, book, key, path, source, *, policy="learned", model=None,
                 inspections=8, reserve=4, threshold=.35, targeted=False):
        if policy not in ("uniform", "paced", "learned", "delayed"):
            raise ValueError("unknown schedule")
        if (not isinstance(source, Source) or type(inspections) is not int
                or not 1 <= inspections <= len(path) or not 0 < threshold < 1):
            raise ValueError("invalid stream or allocation")
        if policy in ("learned", "delayed") and not isinstance(model, Hazard):
            raise ValueError("historical model required")
        origin = Origin(source.groups, frozenset(), frozenset())
        if model is not None:
            origin = origin.separate(model.origin)
        self.monitor = LiveMonitor(book, key, path, distinguish=True, reserve=reserve,
                                   evidence=origin, targeted=targeted)
        self.policy, self.model, self.threshold = policy, model, threshold
        self.limit, self._ticks, self._past = inspections, (), ()
        self._plans = ()

    @property
    def plans(self):
        return self._plans

    def plan(self):
        t = len(self._plans)
        n = len(self.monitor.path)
        if t != len(self._past) or t >= n:
            raise ValueError("complete the current tick before planning")
        risk = None
        if self.policy in ("learned", "delayed"):
            past = self._past if self.policy == "learned" else self._past[:-4]
            risk = self.model.risk(past)
        left = self.limit-len(self._ticks)
        if t == 0:
            reason = "initial"
        elif not left:
            reason = "exhausted"
        elif self.policy == "uniform":
            reason = "regular" if t >= len(self._ticks)*n//self.limit else "wait"
        else:
            last = self._ticks[-1]
            due = last+ceil((n-1-last)/left)
            if risk is not None and risk >= self.threshold:
                reason = "warning"
            else:
                reason = "regular" if t >= due else "wait"
        return Appointment(t, risk, reason not in ("wait", "exhausted"), reason)

    def act(self, appointment, menu, observe):
        if self.plan() != appointment:
            raise ValueError("stale or modified plan")
        t = appointment.time
        if appointment.inspect:
            decision = self.monitor.advance(t, 1, menu, observe, adaptive=True)
            self._ticks += (t,)
        else:
            decision = self.monitor.hold(t)
        self._plans += (appointment,)
        return decision

    def ingest(self, time, values):
        if (type(time) is not int or time != len(self._past) or time+1 != len(self._plans)
                or np.shape(values) != (4,) or not np.isfinite(values).all()):
            raise ValueError("only one reading after the decision at this time")
        self._past += (tuple(map(float, values)),)
