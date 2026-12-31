"""Variable depth before HKB. Only synaptic currents can resolve two hypotheses."""

from dataclasses import dataclass

import numpy as np
import torch

from .weights_probe import MIN_GAP, MIN_SIM, SLOTS, WIDTH, candidates


@dataclass(frozen=True)
class Packet:
    """One count byte per query plus zero, one or two absolute slot bytes."""

    counts: bytes
    slots: bytes

    def __post_init__(self):
        if (
            type(self.counts) is not bytes
            or type(self.slots) is not bytes
            or not self.counts
            or max(self.counts) > 2
            or sum(self.counts) != len(self.slots)
        ):
            raise ValueError("invalid sparse packet")
        j = 0
        for n in self.counts:
            if n == 2 and self.slots[j] // SLOTS == self.slots[j + 1] // SLOTS:
                raise ValueError("competing hypotheses need distinct sources")
            j += n

    @property
    def nbytes(self):
        return len(self.counts) + len(self.slots)


def decompose(keys, routes, s, winner, relative):
    """Fit the residual to four keys on the other route, without a 256x256 Gram."""
    rows = np.arange(len(s))
    other = (1 - winner // SLOTS)[:, None] * SLOTS + np.arange(SLOTS)
    first = keys[routes[rows, winner // SLOTS], winner % SLOTS]
    alternatives = keys[routes[rows, 1 - winner // SLOTS]]
    best = s[rows, winner, None]
    second = s[rows[:, None], other]
    if relative:
        # Advanced indexing above makes copies. Match the two axes masked
        # from the query before normalizing the keys of either hypothesis.
        first[rows[:, None], routes] = 0
        alternatives[rows[:, None], :, routes] = 0
        d1 = np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-8)
        d2 = np.maximum(np.linalg.norm(alternatives, axis=2), 1e-8)
        best, second = best / d1, second / d2
        first, alternatives = first / d1, alternatives / d2[:, :, None]
    corr = np.einsum("nd,nkd->nk", first, alternatives)
    # Orthogonal component of the alternative after deflation by the winner.
    norm2 = 1.0 - corr**2
    residual = second - best * corr
    beta = residual / np.maximum(norm2, 1e-8)
    alpha = best - beta * corr
    gain = beta * residual
    fits = (norm2 > 1e-8) & (best**2 + gain >= 0.90)
    if relative:
        fits &= (alpha > 0) & (beta > 0) & (gain >= 0.5 * np.maximum(1 - best**2, 1e-8))
    else:
        fits &= (alpha >= 0.30) & (beta >= 0.30) & (gain >= 0.10)
    return fits.sum(1), other[rows, np.argmax(fits, axis=1)]


def pack(q, keys, *, policy="threshold"):
    if policy not in ("threshold", "residual", "relative"):
        raise ValueError("unrecognized address policy")
    q, keys = np.asarray(q), np.asarray(keys)
    # The residual model assumes unit context directions; a zero key is an
    # unsupported slot. Arbitrary norm scaling can fabricate a match.
    if (
        q.dtype.kind != "f" or keys.dtype.kind != "f"
        or q.dtype.itemsize < 4 or keys.dtype.itemsize < 4
        or not np.isfinite(q).all() or not np.isfinite(keys).all()
        or np.max(np.abs(q), initial=0) > 1e8
        or np.max(np.abs(keys), initial=0) > 1 + 1e-5
    ):
        raise ValueError("out-of-domain context vectors")
    routes, s = candidates(q, keys)
    norm = np.linalg.norm(keys, axis=-1)
    if not np.all((norm == 0) | np.isclose(norm, 1, atol=1e-5, rtol=0)):
        raise ValueError("context keys must be unit directions or empty slots")
    rows = np.arange(len(q))
    rank = np.argsort(-s, axis=1)
    a, b = rank[:, 0], rank[:, 1]
    n = (s >= MIN_SIM).sum(1)
    single = (n == 1) & (s[rows, a] - s[rows, b] >= MIN_GAP)
    pair = (n == 2) & (a // SLOTS != b // SLOTS)
    counts = single.astype(np.uint8) + 2 * pair.astype(np.uint8)
    cols = rank[:, :2].copy()
    if policy != "threshold":
        nfit, second = decompose(keys, routes, s, a, policy == "relative")
        double = (nfit == 1) & (n <= 2)
        counts[nfit > 1] = 0
        counts[double] = 2
        cols[double, 1] = second[double]
    selected = routes[rows[:, None], cols // SLOTS] * SLOTS + cols % SLOTS
    address = selected[np.arange(2) < counts[:, None]]
    return Packet(counts.tobytes(), address.astype(np.uint8).tobytes())


def read_packet(packet, plan, projection, *, mode="agreement"):
    """Read the requested poles. The ordinal coordinate is outside this task."""
    if mode not in ("agreement", "first", "average"):
        raise ValueError("unknown read policy")
    counts = np.frombuffer(packet.counts, dtype=np.uint8)
    slots = np.frombuffer(packet.slots, dtype=np.uint8)
    start = np.cumsum(counts, dtype=int) - counts
    active = np.flatnonzero(counts)
    result = torch.zeros((len(counts), WIDTH))
    if not len(active):
        return result
    if mode == "first":
        # Ablation: pay for and use only the strongest key.
        frame = plan.separate(slots[start[active]])
        result[active] = projection.current(frame.signal)
        return result
    frame = plan.separate(slots)
    current = projection.current(frame.signal)
    single = np.flatnonzero(counts == 1)
    result[single] = current[start[single]]
    double = np.flatnonzero(counts == 2)
    if not len(double):
        return result
    head = start[double]
    a, b = current[head], current[head + 1]
    # Equality of recovered polar distributions is meaningful only within
    # one typed facet. Missing or revoked evidence cancels the entire pair.
    valid = np.array(
        [
            frame.status[i : i + 2] == ("supported", "supported")
            and plan.same_facet(slots[i], slots[i + 1])
            for i in head
        ]
    )
    if mode == "agreement":
        valid &= (torch.nn.functional.cosine_similarity(a, b) >= 0.95).numpy()
    result[double[valid]] = (a[valid] + b[valid]) * 0.5
    return result
