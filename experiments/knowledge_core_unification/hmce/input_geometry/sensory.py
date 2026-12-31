"""Read-only native input. The learner receives cortical vectors, never token IDs."""

from dataclasses import dataclass

import numpy as np


def freeze(a):
    x = np.ascontiguousarray(a, dtype="<f4")
    return np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)


@dataclass(frozen=True)
class Stimulus:
    pooled: np.ndarray
    tokens: np.ndarray
    parts: np.ndarray

    def __post_init__(self):
        for name in ("pooled", "tokens", "parts"):
            x = np.asarray(getattr(self, name))
            if (
                x.dtype.kind != "f"
                or x.ndim != (1 if name == "pooled" else 2)
                or x.shape[-1] != 64
                or (name != "parts" and not x.size)
                or not np.isfinite(x).all()
                or np.max(np.abs(x), initial=0) > 1e8
            ):
                raise ValueError("invalid native 64D stimulus")
            object.__setattr__(self, name, freeze(x))


def observe(core, text):
    ids = core.encode_text(text)
    if not ids:
        raise ValueError("empty input")
    pooled = core.compute_stimulus_vec64(ids).detach().cpu().numpy()
    if core.last_temporal_report["mode"] != "normal":
        raise RuntimeError("normal temporal coding required")
    # Optional additional observations from the encoder's existing merge tree.
    # Avoid single bytes. Expand each internal node once per observation.
    children = core.vsa_encoder.bpe_children
    pending = list(ids)
    roots = set(ids)
    seen = set()
    while pending:
        token = pending.pop()
        if token in seen:
            continue
        seen.add(token)
        if token in children:
            pending.extend(child for child in children[token] if child >= 256)

    def cortical(tokens):
        if not tokens:
            return np.empty((0, 64), dtype=np.float32)
        return np.stack([core.get_vec64(i).detach().cpu().numpy() for i in tokens])

    return Stimulus(pooled, cortical(ids), cortical(sorted(seen - roots)))
