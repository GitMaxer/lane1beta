"""An optional layout-only inverse for repeated reads. It never sees page values."""

from dataclasses import dataclass, field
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


def _plan_seal(key,layout,dual):
    digest=sha256(encode(["hkb.plan.seal.v1",key,layout]))
    digest.update(dual)
    return digest.hexdigest()


@dataclass(frozen=True)
class ReadPlan:
    key: tuple
    layout: str
    dual: bytes
    _seal: str = field(default="",init=False,repr=False)

    def content_current(self):
        try:
            return (type(self.key) is tuple and type(self.layout) is str
                    and type(self.dual) is bytes and type(self._seal) is str
                    and self._seal == _plan_seal(self.key,self.layout,self.dual))
        except (TypeError,ValueError,OverflowError):
            return False

    @classmethod
    def compile(cls, memory, key):
        require(memory.current() and memory.content_current(), "stale or corrupt source")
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
                    layout=_layout(memory,page)
                    payload=dual.astype("<f8").tobytes()
                    result=cls(key,layout,payload)
                    object.__setattr__(result,"_seal",_plan_seal(key,layout,payload))
                    return result
                start += count
        raise ValueError("address not in memory")

    def recover(self, memory, key):
        if not memory.current():
            return "stale", None
        if not memory.content_current():
            return "interference", None
        if key != self.key:
            return "wrong_address", None
        if not self.content_current():
            return "interference", None
        for page in memory.pages:
            for slot in page.slots:
                if slot.key != key:
                    continue
                if self.layout != _layout(memory, page):
                    return "stale_layout", None
                if len(self.dual)!=memory.width*4*slot.mask.bit_count()*8:
                    return "interference", None
                dual = np.frombuffer(self.dual, "<f8").reshape(-1, memory.width)
                field = _field(slot, dual @ page.vector)
                return (
                    ("recovered", field)
                    if field is not None
                    else ("interference", None)
                )
        return "missing", None

    def nbytes(self):
        return len(encode([self.key, self.layout])) + len(self.dual) + len(self._seal)
