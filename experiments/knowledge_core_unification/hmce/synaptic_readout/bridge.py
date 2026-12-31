"""Experimental, read-only HKB superposition to neural current. See README for the pin."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import torch

from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse

from ...hkb.superposition import LIMIT, TOL, Memory, basis
from .weights_probe import PARENTS, SLOTS, WIDTH


@dataclass(frozen=True)
class Frame:
    generation: str
    status: tuple
    signal: np.ndarray

    def __post_init__(self):
        # A writeable=False flag on an owning ndarray can be reversed by a
        # caller. Immutable bytes prevent a read receipt from being rewritten.
        x = np.ascontiguousarray(self.signal)
        if (x.ndim != 2 or x.shape[1] != WIDTH or x.dtype.kind != "f"
                or len(self.status) != len(x) or not np.isfinite(x).all()):
            raise ValueError("invalid read frame")
        object.__setattr__(
            self, "signal", np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)
        )

    @property
    def execution_permitted(self):
        return False


def dual(page, seed):
    """Same conditioned subspace as Page.unbind. Contains no measured values."""
    design = page.design(seed)
    u, d, vt = np.linalg.svd(design, full_matrices=False)
    if len(d) != design.shape[1] or d[-1] <= 0 or d[0] > LIMIT * d[-1]:
        raise ValueError("unqualified HKB page")
    return (vt.T / d) @ u.T


def checked_roles(roles):
    roles = np.asarray(roles)
    if (
        roles.shape != (WIDTH, WIDTH)
        or roles.dtype.kind != "f"
        or not np.isfinite(roles).all()
        or not np.allclose(roles.T @ roles, np.eye(WIDTH), atol=TOL, rtol=0)
    ):
        raise ValueError("orthonormal role frame required")
    return np.frombuffer(roles.tobytes(), dtype=roles.dtype).reshape(roles.shape)


def chart(seed):
    """Signed orthogonal role frame shared across both memory widths."""
    return basis(WIDTH) * np.random.default_rng(seed).choice([-1.0, 1.0], WIDTH)


@dataclass(frozen=True, init=False, eq=False)
class ReadMap:
    """Immutable generation-specific plan, with no decoded property cache.

    An address map is caller-supplied experimental routing metadata, not
    evidence of identity or authorization.
    """

    memory: Memory
    generation: str
    roles: np.ndarray
    plan: MappingProxyType

    def __init__(self, memory, addresses, facets, roles):
        if not memory.current() or not memory.content_current():
            raise ValueError("stale or damaged HKB memory")
        facets = np.asarray(facets)
        if (
            len(addresses) != PARENTS
            or len(set(addresses)) != PARENTS
            or facets.shape != (PARENTS, SLOTS)
            or facets.dtype.kind not in "iu"
            or np.any(facets < 0)
            or np.any(facets >= PARENTS)
            or any(len(set(row)) != SLOTS for row in facets)
        ):
            raise ValueError("four distinct typed facets per source required")
        object.__setattr__(self, "memory", memory)
        object.__setattr__(self, "generation", memory.generation)
        object.__setattr__(self, "roles", checked_roles(roles))
        plan = {}
        keys = {address: i for i, address in enumerate(addresses)}
        for page in memory.pages:
            # Validate the page as HKB does. Never send decoded values or target
            # IDs to the reader. The physical calculation below uses page.vector.
            if page.unbind(memory.seed) is None:
                raise ValueError("interfering HKB page")
            left = dual(page, memory.seed)
            if (
                np.max(
                    np.abs(
                        page.design(memory.seed) @ (left @ page.vector) - page.vector
                    )
                )
                > TOL
            ):
                raise ValueError("invalid signal")
            left = np.frombuffer(left.tobytes(), dtype=left.dtype).reshape(left.shape)
            offset = 0
            for slot in page.slots:
                parent = keys.get(slot.key)
                for facet in slot.indices():
                    if parent is not None:
                        for k in np.flatnonzero(facets[parent] == facet):
                            cols = (
                                3 * facet,
                                3 * facet + 1,
                                3 * facet + 2,
                                192 + facet,
                            )
                            address = parent * SLOTS + k
                            if address in plan:
                                raise ValueError("duplicated HKB slot in plan")
                            plan[address] = (
                                page,
                                left[offset : offset + 4],
                                cols,
                            )
                    offset += 4

        if memory.generation != self.generation or not memory.current() or not memory.content_current():
            raise ValueError("HKB changed while compiling read plan")
        object.__setattr__(self, "plan", MappingProxyType(plan))

    def same_facet(self, a, b):
        return a in self.plan and b in self.plan and self.plan[a][2] == self.plan[b][2]

    def _bind(self, k):
        page, projector, cols = self.plan[k]
        return self.roles[:, cols] @ (projector @ page.vector)

    def separate(self, addresses):
        """One channel per retained route. Keep hypotheses separate until after W."""
        a = np.asarray(addresses)
        if a.ndim != 1 or a.dtype != np.uint8:
            raise ValueError("expected uint8 slot addresses")
        out = np.zeros((len(a), WIDTH))

        def denied(reason):
            return Frame(self.generation, (reason,) * len(a), np.zeros_like(out))

        if self.memory.generation != self.generation or not self.memory.current():
            return denied("stale")
        if not self.memory.content_current():
            return denied("interference")
        status = []
        for j, k in enumerate(a):
            if k not in self.plan:
                status.append("unsupported")
            else:
                status.append("supported")
                out[j] = self._bind(k)
        if self.memory.generation != self.generation or not self.memory.current():
            return denied("stale")
        return Frame(self.generation, tuple(status), out)

    def read(self, z):
        """Contract each admitted query against the bound page before mixing."""
        z = np.asarray(z)
        if (
            z.ndim != 2
            or z.shape[1] != WIDTH
            or z.dtype.kind not in "iuf"
            or not len(z)
            or not np.isfinite(z).all()
            or np.any(z < 0)
            or np.any(z > 1)
            or np.any((z.reshape(-1, PARENTS, SLOTS).sum(2) > 0).sum(1) > 2)
            or np.any((z.sum(1) != 0) & (np.abs(z.sum(1) - 1) > 1e-5))
        ):
            raise ValueError("at most two parent routes with normalized typed candidates required")
        out = np.zeros((len(z), WIDTH))

        def denied(status):
            return Frame(self.generation, (status,) * len(z), np.zeros_like(out))

        if self.memory.generation != self.generation or not self.memory.current():
            return denied("stale")
        if not self.memory.content_current():
            return denied("interference")
        status = []
        for j, row in enumerate(z):
            active = np.flatnonzero(row)
            if not len(active):
                status.append("unknown")
                continue
            if any(k not in self.plan for k in active):
                # No reassignment of a missing alternative's probability.
                status.append("unsupported")
                continue
            for k in active:
                out[j] += row[k] * self._bind(k)
            status.append("supported")
        if self.memory.generation != self.generation or not self.memory.current():
            return denied("stale")
        return Frame(self.generation, tuple(status), out)


class FrozenProjection:
    """Calibrate on the three pure poles for each role, without subject associations."""

    def __init__(self, roles, sensory):
        # Orthogonal least squares. The fourth, balanced state is held out.
        x = checked_roles(roles)[:, : 3 * PARENTS]
        sensory = np.asarray(sensory)
        if (
            sensory.shape != (4, WIDTH)
            or sensory.dtype.kind != "f"
            or not np.isfinite(sensory).all()
        ):
            raise ValueError("invalid calibration responses")
        y = np.tile(sensory[:3].T, PARENTS)
        w = y @ x.T
        self.scale = max(1.0, np.max(np.abs(w)) / 1.99)
        self.synapses = []
        for sign, w_part in [("exc", np.maximum(w, 0)), ("inh", np.minimum(w, 0))]:
            syn = GenesisSynapse(
                WIDTH, WIDTH, USSynapseCfg(density=1.0, sign=sign), seed=0
            )
            syn.w = torch.tensor(w_part / self.scale, dtype=torch.float32)
            syn.learning_enabled = False
            self.synapses.append(syn)

    def current(self, signal):
        x = torch.tensor(signal, dtype=torch.float32)
        positive, negative = self.synapses
        return (positive.drive(x) + negative.drive(x)) * float(self.scale)
