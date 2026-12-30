"""Detached source-only lexical separation from Frontier 03.3.5 (0faf7f3e).
Only exact input-document frequencies and actual native cue/query vectors enter.
No role parser, prepared-answer calibration, target IDs, row selection or authority.
Caller must supply independently verified train-only BPE source and current actual
query/cue vectors; this numerical diagnostic does not authenticate physical input.
"""
import math
from collections import Counter
import numpy as np
DIM=64
FLOOR=.85

def rows(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim < 1 or x.shape[-1] != DIM or not np.isfinite(x).all():
        raise ValueError("invalid native code")
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm < 1e-10) or not np.isfinite(norm).all():
        raise ValueError("degenerate code")
    return x/norm


def distinctive(documents):
    """Document frequency over distinct input sentences only."""
    docs = set(tuple(p) for p in documents)
    counts = Counter(i for doc in docs for i in set(doc))
    return frozenset(i for i, n in counts.items() if 2 <= n <= len(docs)/4)


def cue_in(tokens, eligible):
    candidates = eligible.intersection(tokens)
    return next(iter(candidates)) if len(candidates) == 1 else None


def separate(raw, cue, floor=FLOOR):
    """Shortest rotation imposing a minimum cosine while keeping query energy."""
    v, x = rows([raw, cue])
    if not 0 < floor < 1:
        raise ValueError("invalid floor")
    similarity = float(v @ x)
    if similarity >= floor:
        return None
    other = v-similarity*x
    if np.linalg.norm(other) < 1e-10:
        return None
    return math.hypot(*raw)*(floor*x+math.sqrt(1-floor*floor)*rows(other))

