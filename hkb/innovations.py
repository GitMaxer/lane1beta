"""One unforced predictive coordinate in the unexplained part of a history."""
from dataclasses import dataclass
import numpy as np
from .core import digest
from .panels import Origin
from .temporal import rms
from .theories import FIT
from .timeline import _Session
from .witness import Unresolved


def _past(signal, lag, power):
    result = np.zeros_like(signal)
    result[:, lag:] = signal[:, :-lag]**power
    return result


def _residual(d, commands, aux):
    baseline = d.basis.project(commands) @ np.asarray(d.basis.loading)
    if baseline.shape != aux.shape or not np.isfinite(aux).all():
        raise ValueError("unmatched auxiliary histories")
    return aux-baseline


@dataclass(frozen=True)
class Predictor:
    parent: str
    direction: tuple
    lag: int
    power: int
    weight: float

    def forecast(self, law, commands, aux):
        if law.key != self.parent:
            raise ValueError("wrong dynamic law")
        score = _residual(law, commands, aux) @ self.direction
        return law.forecast(commands)+self.weight*_past(score, self.lag, self.power)


def _identify(law, commands, aux, target):
    residual = _residual(law, commands, aux)
    flat = residual.reshape(-1, residual.shape[-1])
    _, s, axes = np.linalg.svd(flat, full_matrices=False)
    if rms(flat) < .004 or s[0]**2 < .83*(s@s):
        raise Unresolved("no_shared_innovation")
    direction = axes[0]
    if np.count_nonzero(abs(direction) >= .2) < 2:
        raise Unresolved("single_sensor")
    if direction[np.argmax(abs(direction))] < 0:
        direction = -direction
    score = residual @ direction
    # The target enters only after the direction is fixed. Never search lag 0.
    y = target-law.forecast(commands)
    models = []
    for lag in range(1, 7):
        for power in (1, 2):
            x = _past(score, lag, power)
            weight = float(np.sum(x*y)/max(1e-12, np.sum(x*x)))
            model = Predictor(law.key, tuple(direction.tolist()), lag, power, weight)
            models.append((rms(y-weight*x), model))
    models.sort(key=lambda t: t[0])
    if models[0][0] > FIT or models[0][0] > .5*rms(y):
        raise Unresolved("unexplained_innovation")
    if models[1][0]-models[0][0] <= FIT:
        raise Unresolved("ambiguous_lag")
    return models[0][1]


@dataclass(frozen=True)
class Innovation:
    parent: str
    status: str
    candidate: Predictor | None
    origin: Origin
    trace: tuple
    checks: tuple
    bias: tuple

    @property
    def key(self):
        return digest([self.parent, self.trace, self.status, self.checks,
                       vars(self.candidate) if self.candidate else None])

    def read(self, memory, joint, commands):
        """Return absolute predictions only for unseen, physically masked heads."""
        if self.status != "predictive":
            raise Unresolved(self.status)
        if not joint.target.blind or joint.linked or joint.settings_linked:
            raise ValueError("need a masked independent Joint")
        if memory.excluded & self.origin.groups:
            raise Unresolved("withdrawn_evidence")
        self.origin.separate(joint.origin)
        law = next((d for d in memory.history if d.key == self.parent), None)
        if law is None or memory.resolve(law.rig) is not law or law.rig.laws != joint.laws:
            raise Unresolved("unavailable_parent")
        shape = np.asarray(commands).shape
        if len(shape) != 3 or shape[0]*shape[1] != len(joint.x):
            raise ValueError("unaligned episode lengths")
        aux = (np.asarray(joint.x)-1).reshape(*shape[:2], -1)
        result = self.candidate.forecast(law, commands, aux)
        return (1+result.ravel())*joint.target.base


def detect_innovation(law, schedule, read, *, seed):
    if (not law.accepted or schedule.rig.laws != law.rig.laws
            or schedule.rig.ports != law.rig.ports):
        raise ValueError("a matching published law is required")
    s = _Session(schedule, read, seed)
    roots = frozenset(g for l in law.rig.laws for g in l.sources)
    now = s.acquisition.origin
    law.origin.separate(Origin(now.groups-roots, now.subjects, now.facts))
    candidate, checks = None, []
    status = s.independence.status
    try:
        if status != "ready":
            raise Unresolved(status)
        if not schedule.reversal and not schedule.bypass:
            raise Unresolved("unverified_frontend")
        commands = schedule.opening+schedule.frontier
        data = s.batch("innovation", commands)
        candidate = _identify(law, commands, data[:, :, 1:], data[:, :, 0])
        for cmd in schedule.audits:
            measured = s.episode("audit", cmd)
            estimate = candidate.forecast(law, [cmd], measured[None, :, 1:])
            checks.append((rms(estimate-measured[:, 0]), rms(law.forecast([cmd])-measured[:, 0])))
        status = "predictive" if all(a <= min(FIT, .5*b) for a, b in checks) else "audit_failed"
    except Unresolved as exc:
        status = str(exc)
    return Innovation(law.key, status, candidate, law.origin.merge(s.acquisition.origin),
                      tuple(s.acquisition.trace), tuple(checks), tuple(s.bias))
