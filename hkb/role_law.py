"""Bind two public temporal coordinates to an independently audited residual."""
from dataclasses import dataclass
import numpy as np
from .language import Decision
from .witness import Source, Unresolved


def _inputs(law, axes, commands):
    if (type(axes) is not tuple or len(axes) != 2 or len(set(axes)) != 2
            or any(type(a) is not int or not 0 <= a < len(law.basis.modes) for a in axes)):
        raise ValueError("two different temporal coordinates required")
    base = law.forecast(commands)
    return law.basis.project(commands)[..., list(axes)], base


@dataclass(frozen=True)
class RoleLaw:
    """The parent and each operator must still be readable at prediction time."""
    parent: str
    axes: tuple
    decision: Decision

    def forecast(self, memory, rig, language, commands):
        law = memory.resolve(rig)
        if law is None or law.key != self.parent or memory.excluded & self.decision.origin.groups:
            raise Unresolved("unavailable_parent")
        states, base = _inputs(law, self.axes, commands)
        value = language.predict(self.decision, states.reshape(-1, 2))
        return base+value.reshape(base.shape)


def learn_residual(memory, rig, language, source, axes, train, audits, *, budget=12000):
    """Fit on suffixes after the reset transient. Keep complete histories for replay."""
    law = memory.resolve(rig)
    if law is None or source.groups & (law.origin.groups | memory.excluded):
        raise Unresolved("unavailable_or_dependent_parent")
    bound = Source(source.name, tuple(sorted((source.groups-{source.name}) | law.origin.groups)))
    histories = set()

    def block(pair):
        commands, target = pair
        z, base = _inputs(law, axes, commands)
        y = np.asarray(target, dtype=float)
        if y.shape != base.shape or not np.isfinite(y).all() or base.shape[1] < 16:
            raise ValueError("unaligned temporal responses")
        for wave in np.asarray(commands, dtype="<f8"):
            if wave.tobytes() in histories:
                raise ValueError("duplicate history")
            histories.add(wave.tobytes())
        return z[:, 8:].reshape(-1, 2), (y-base)[:, 8:].ravel()
    result = language.study(bound, block(train), tuple(map(block, audits)), budget=budget)
    return RoleLaw(law.key, axes, result)
