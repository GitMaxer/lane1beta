"""Bounded three-factor MAP resonator for proposal-only routing.

No decoder result supplies evidence, changes M or grants permission.
Factor dictionaries are role-specific; query coordinates have no source
authority. Separate candidate tuples are never averaged.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Candidate:
    factors: tuple
    cosine: float
    support: tuple
    interpretation: str = "hypothesis"


@dataclass(frozen=True)
class Result:
    hypotheses: tuple
    status: str
    steps: int
    comparisons: int
    converged_starts: int


def books(seed, width, sizes):
    if width not in (256, 512) or len(sizes) != 3 or min(sizes) < 2:
        raise ValueError("three nonempty role dictionaries in 256D/512D")
    rng = np.random.default_rng(seed)
    return tuple(np.frombuffer(rng.choice(np.array([-1., 1.], dtype=np.float32),
                                            (n, width)).tobytes(),
                               dtype=np.float32).reshape(n, width)
                 for n in sizes)


def bind(codebooks, key):
    return codebooks[0][key[0]] * codebooks[1][key[1]] * codebooks[2][key[2]]


def factorize(codebooks, signal, *, support=None, starts=32, sweeps=12,
              seed=0, floor=.42, gap=.12, maximum=3, fixed=None):
    """Fixed-budget soft cleanup -> hard attractor refinement; no proof of completeness.

    support is independent live evidence indexed by exact tuple. It is included
    only as attribution context; this function never returns observed facts.
    All returned candidates remain proposals. No winner-only interpretation
    when competing candidates satisfy the confidence floor.
    """
    if (len(codebooks) != 3 or starts < 1 or sweeps < 1 or maximum < 1
            or not 0 < floor < 1 or gap < 0):
        raise ValueError("invalid bounded solver policy")
    fixed = {} if fixed is None else dict(fixed)
    if any(type(axis) is not int or axis not in (0,1,2) or type(k) is not int or not 0 <= k < len(codebooks[axis]) for axis,k in fixed.items()):
        raise ValueError("invalid fixed factor")
    q = np.array(signal, dtype=np.float32)
    width = codebooks[0].shape[1]
    if (q.shape != (width,) or not np.isfinite(q).all()
        or width not in (256,512)
        or any(b.ndim != 2 or b.shape[1] != width or not np.isin(b,[-1.,1.]).all()
               for b in codebooks)):
        raise ValueError("invalid signal or codebook")
    norm = float(np.linalg.norm(q))
    if not norm:
        return Result((), "empty", 0, 0, 0)
    q /= norm
    rng = np.random.default_rng(seed)
    found = {}
    total = comparisons = stable_starts = 0
    for start in range(starts):
        states = [np.sign(b.sum(axis=0)) if start == 0 else
                  b[rng.integers(len(b))].copy() for b in codebooks]
        for axis,k in fixed.items(): states[axis] = codebooks[axis][k]
        previous = None
        for step in range(sweeps):
            keys = []
            for axis, b in enumerate(codebooks):
                if axis in fixed:
                    keys.append(fixed[axis]); continue
                others = [states[i] for i in range(3) if i != axis]
                scores = b @ (q * others[0] * others[1])
                comparisons += len(b)
                k = int(np.argmax(scores))
                keys.append(k)
                if step < 3 and start == 0:
                    # Search in weighted superposition, then saturate.
                    weights = np.exp(5 * (scores - scores.max()))
                    states[axis] = np.where(weights @ b >= 0, 1., -1.).astype(np.float32)
                else:
                    states[axis] = b[k]
            total += 1
            key = tuple(keys)
            if step >= 4 and key == previous:
                stable_starts += 1
                score = float(q @ bind(codebooks,key) / np.sqrt(width))
                if score >= floor:
                    found[key] = max(score, found.get(key, -1.))
                break
            previous = key
    ordered = sorted(found.items(), key=lambda k: (-k[1], k[0]))
    rows = tuple(Candidate(key, score, tuple((support or {}).get(key, ())))
                 for key,score in ordered[:maximum])
    if not rows:
        status = "refuse_no_converged_candidate"
    elif len(ordered) > 1 and ordered[0][1] - ordered[1][1] <= gap:
        status = "ambiguous"
    elif rows[0].cosine < .90:
        status = "uncertain"
    else:
        status = "proposal"
    return Result(rows, status, total, comparisons, stable_starts)
