"""An optional layout-only inverse for repeated reads. It never sees page values."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .contract import encode, require
from .superposition import _field


def _layout(memory, page):
    return sha256(
        encode(
            [
                "hkb.plan.v1",
                memory.owner._owner.namespace,
                memory.seed,
                memory.width,
                [(s.key, hex(s.mask)) for s in page.slots],
            ]
        )
    ).hexdigest()


@dataclass(frozen=True)
class ReadPlan:
    key: tuple
    layout: str
    dual: bytes

    @classmethod
    def compile(cls, memory, key):
        require(memory.current(), "stale source")
        for page in memory.pages:
            start = 0
            for slot in page.slots:
                count = slot.mask.bit_count() * 4
                if slot.key == key:
                    a = page.design(memory.seed)
                    # Only admitted, well conditioned layouts from Memory.acquire.
                    # Columns of the dual suppress every other addressed subspace.
                    pick = np.eye(a.shape[1])[:, start : start + count]
                    dual = (a @ np.linalg.solve(a.T @ a, pick)).T
                    require(
                        np.max(np.abs(dual @ a - pick.T)) < 1e-10,
                        "unresolved interference",
                    )
                    return cls(key, _layout(memory, page), dual.astype("<f8").tobytes())
                start += count
        raise ValueError("address not in memory")

    def recover(self, memory, key):
        if not memory.current():
            return "stale", None
        if not memory.content_current():
            return "interference", None
        if key != self.key:
            return "wrong_address", None
        for page in memory.pages:
            for slot in page.slots:
                if slot.key != key:
                    continue
                if self.layout != _layout(memory, page):
                    return "stale_layout", None
                dual = np.frombuffer(self.dual, "<f8").reshape(-1, memory.width)
                field = _field(slot, dual @ page.vector)
                return (
                    ("recovered", field)
                    if field is not None
                    else ("interference", None)
                )
        return "missing", None

    def nbytes(self):
        return len(encode([self.key, self.layout])) + len(self.dual)
