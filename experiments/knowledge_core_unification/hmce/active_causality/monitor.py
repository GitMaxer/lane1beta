"""A confirmed forward map can fail later. Suspend only its affected context."""

import numpy as np

from .model import TOLERANCE
from .observations import Receipt, Request


class Monitor:
    def __init__(self, decisions, *, previous=()):
        self.decisions = tuple(decisions)
        self.groups = set(previous)
        self.suspended = {}
        self.pending = None
        self.journal = []

    def _address(self, q):
        if not isinstance(q, Request) or q.port >= len(self.decisions):
            raise ValueError("unavailable port")
        v = self.decisions[q.port]
        gate = v.proposal.gate if v.status == "verified" else None
        return q.port, None if gate is None else q.condition[gate]

    def predict(self, q, *, inverse=False):
        if self._address(q) in self.suspended:
            return None
        return self.decisions[q.port].predict(q.state, q.condition, inverse=inverse)

    def observe(self, r):
        if not isinstance(r, Receipt) or r.group in self.groups:
            raise ValueError("new independent specimen required")
        q = r.request
        key = self._address(q)
        if self.pending is not None and q.key != self.pending.key:
            raise ValueError("retest must use the same conditions")
        self.groups.add(r.group)
        value, discord = r.estimate()
        old = self.decisions[q.port].predict(q.state, q.condition)
        if self.pending is not None:
            self.pending = None
            if value is None:
                status = "missing_retest"
            elif np.linalg.norm(old - value) <= TOLERANCE:
                status = "intermittent"
            else:
                status = "repeated_mismatch"
            self.suspended[key] = status
        elif old is None or key in self.suspended:
            status = "unavailable"
        elif value is None:
            status = "no_quorum"
        elif np.linalg.norm(old - value) > TOLERANCE:
            status = "suspect"
            self.suspended[key] = status
            self.pending = q
        else:
            status = "consistent"
        self.journal.append((r, status, discord))
        return status
