"""Rebind or evolve a donor's step without inheriting its hidden state."""
from dataclasses import dataclass
import numpy as np
from .experimental import Gap
from .induction import Shift, induce
from .temporal import rms
from .witness import Unresolved


def stride(step, count):
    """Advance the companion matrix several times before taking one reading."""
    if type(count) is not int or count not in (1, 2, 3):
        raise ValueError("supported strides are one, two and three")
    if count == 1:
        return step
    companion = np.eye(len(step), k=1)
    companion[-1] = step
    move = np.linalg.matrix_power(companion, count)
    return tuple((-np.poly(move)[:0:-1]).tolist())


@dataclass(frozen=True)
class Kernel:
    shift: Shift
    source: str | None = None
    stride: int = 1


def choose(profile, library, policy, *, alternatives=None):
    if policy not in ("local", "reuse", "evolve"):
        raise ValueError("invalid inheritance strategy")
    candidates = []
    if policy != "local":
        for key, step in library:
            for d in ((1,) if policy == "reuse" else (1, 2, 3)):
                try:
                    inherited = stride(step, d)
                    candidates.append(Kernel(induce(profile, inherited=inherited), key, d))
                except (Unresolved, np.linalg.LinAlgError, ValueError):
                    continue
    try:
        candidates.append(Kernel(induce(profile)))
    except Unresolved:
        pass
    if not candidates:
        raise Gap("missing_operator", "longer_axis")
    # Prefer the smallest order, then the better fit on available evidence.
    def score(candidate):
        model = candidate.shift
        error = rms(model.values(len(profile)-1)-profile)
        return len(model.step), round(error, 8), candidate.stride

    winner = min(candidates, key=score)
    for candidate in candidates:
        if candidate == winner:
            continue
        if rms(candidate.shift.values(63)-winner.shift.values(63)) > .03:
            raise Gap("ambiguous_continuation", "longer_axis")
    if alternatives is not None:
        alternatives.append(tuple(candidates))
    return winner


def challenge_indices(alternatives, strategy, rng):
    """Three disjoint long-axis probes, all independent of target observations."""
    if strategy == "random":
        if rng is None:
            raise ValueError("provide a private control random stream")
        return tuple(sorted(rng.choice(np.arange(64, 128), 3, replace=False).tolist()))
    if strategy != "active":
        raise ValueError("unknown continuation challenge")
    spread = np.zeros(64)
    for group in alternatives:
        curves = np.array([k.shift.values(127)[64:] for k in group])
        spread = np.maximum(spread, np.ptp(curves, axis=0))
    ranked = np.lexsort((-np.arange(64), -spread.round(9)))
    return tuple(sorted((64+ranked[:3]).tolist()))
