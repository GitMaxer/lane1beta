"""Prospective paired pulses on one continuous trajectory with simultaneous paths."""
from dataclasses import dataclass
from itertools import product
from hashlib import sha256
import numpy as np
from .core import digest
from .witness import Source

FLIPS = np.asarray(list(product((-1, 1), repeat=12)))
FLIPS.flags.writeable = False


@dataclass(frozen=True)
class Pulse:
    index: int
    sign: int
    paths: tuple
    trial: str

    @property
    def ticks(self):
        return tuple(range(8*self.index, 8*self.index+8))


@dataclass(frozen=True)
class Reading:
    request: Pulse
    ticks: tuple
    values: np.ndarray  # 8 successive ticks x 1 or 3 simultaneous paths


def plan(seed, paths):
    if (type(paths) is not tuple or len(paths) not in (1, 3)
            or not all(isinstance(s, Source) for s in paths)):
        raise ValueError("primary or primary, reference and isolated control required")
    if len(set(s.name for s in paths)) != len(paths):
        raise ValueError("repeated path")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(171,)))
    order = rng.choice([-1, 1], 24)
    signs = np.column_stack((order, -order)).ravel().tolist()
    trial = digest(["pulse.1", seed, signs, [vars(s) for s in paths]])
    return tuple(Pulse(i, v, tuple(s.name for s in paths), trial) for i, v in enumerate(signs))


def _test(contrasts):
    """Enumerate all within-pair swaps under the sharp no-effect null."""
    mean = contrasts.mean(axis=0)
    signed = FLIPS@contrasts/len(contrasts)
    p = (abs(signed) >= abs(mean)-1e-12).mean(axis=0)
    return mean, p


@dataclass(frozen=True)
class Window:
    effect: tuple  # half the (+1 versus -1) contrast on each route
    p: tuple
    baseline: tuple
    tail: tuple
    status: str


def _window(x, signs):
    # Blocks in a pair have opposite signs. Never shuffle ticks or reset state.
    def contrast(z):
        return (signs[:, None]*z).reshape(12, 2, -1).mean(axis=1)
    base = x[:, :2].mean(axis=1)
    before = x[:, 2:4].mean(axis=1)-base
    after = x[:, 4:6].mean(axis=1)-base
    tail = x[:, 6:].mean(axis=1)-base
    pairs = contrast(after)
    effect, p = _test(pairs)
    pre, end = [contrast(z).mean(axis=0) for z in (before, tail)]
    strong = (abs(effect) >= .08) & (p <= .01)
    # Practical smallness guard, not an equivalence confidence interval.
    small = abs(effect)+3*pairs.std(axis=0, ddof=1)/np.sqrt(12) <= .02
    if max(abs(pre)) > .02:
        status = "anticipation"
    elif max(abs(end)) > .02:
        status = "carryover"
    elif len(p) == 1:
        status = "unattributed"
    elif np.sqrt(np.mean((pairs[:, 0]-pairs[:, 1]-pairs[:, 2])**2)) > .02:
        status = "inconsistent_paths"
    elif not np.all((strong | small)[1:]):
        status = "weak_or_uncertain"
    elif strong[1] and strong[2]:
        status = "both"
    elif strong[1]:
        status = "object"
    elif strong[2]:
        status = "pickup"
    else:
        status = "below_margin"
    return Window(*(tuple(a.tolist()) for a in (effect, p, pre, end)), status)


@dataclass(frozen=True)
class Attribution:
    status: str
    groups: frozenset
    trace: tuple
    windows: tuple

    @property
    def estimate(self):
        if self.status not in ("both", "object", "pickup", "below_margin"):
            return None
        return tuple(np.mean([w.effect[1:] for w in self.windows], axis=0).tolist())


def interrogate(paths, read, *, seed):
    """One call per block. The callback never receives the future assignments."""
    schedule = plan(seed, paths)
    groups = frozenset().union(*(s.groups for s in paths))
    if len(groups) < sum(len(s.groups) for s in paths):
        return Attribution("dependent_paths", groups, (), ())
    log, windows = [], []
    for half in (schedule[:24], schedule[24:]):
        blocks = []
        for q in half:
            r = read(q)
            if r.request != q or r.ticks != q.ticks:
                raise ValueError("wrong order or pulse")
            x = np.array(r.values, dtype="<f8", order="C", copy=True)
            if x.shape != (8, len(paths)) or not np.isfinite(x).all():
                raise ValueError("invalid synchronous record")
            log.append(digest([vars(q), sha256(x.tobytes()).hexdigest()]))
            blocks.append(x)
        windows.append(_window(np.array(blocks), np.array([q.sign for q in half])))
    a, b = windows
    status = a.status
    if status != b.status or (status not in ("anticipation", "carryover", "unattributed",
                                             "inconsistent_paths", "weak_or_uncertain")
                              and max(abs(np.subtract(a.effect, b.effect))) > .03):
        status = "unstable"
    return Attribution(status, groups, tuple(log), tuple(windows))
