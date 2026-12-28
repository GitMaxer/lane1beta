"""Wave52: short owner-bound query preparation, never a theta phase reset."""
from contextlib import contextmanager
from contextvars import ContextVar

from ziwago.cognition.language.episodic_credit import verified_next

_SCOPE = ContextVar("native_theta_preparation", default=None)


class ThetaPreparation:
    def __init__(self, hippo, *, adaptive, retry):
        if type(adaptive) is not bool or type(retry) is not bool:
            raise ValueError("Invalid Wave52 preparation flags")
        self.hippo = hippo
        self.adaptive = adaptive
        self.retry = retry
        self.deferred = 0
        self.completed_extra = 0
        self.stop_status = "fixed_budget" if not adaptive else "budget_exhausted"
        self.last_recall_status = None
        self.verified_episode_ids = []
        self.search_rows = []

    def defer_associative(self, direct_ids, associative_ids):
        """One deferral per request; only after a real permitted search.
        A second associative hit consumes the window normally. No phase
        write, no new direct call, no allowance outside the preparation.
        """
        if self.retry and not self.deferred and not direct_ids and associative_ids:
            self.deferred += 1
            return True
        return False

    def observe_search(self, *, phase, allowed, direct_ids, scores, associative_ids,
                       deferred, consumed):
        # Every observation comes from the actual native verify call; do not
        # run an independent search or inspect a teacher during preparation.
        self.search_rows.append({"theta": float(phase), "allowed": bool(allowed),
            "direct_ids": list(direct_ids), "direct_scores": [float(x) for x in scores],
            "associative_count": len(associative_ids), "deferred": bool(deferred),
            "consumed": bool(consumed)})

    def stop_after(self, last, query):
        if not self.adaptive or self.hippo is None or last is None:
            return False
        votes, status, diag = self.hippo.language_evidence(
            last, query, [], return_diagnostics=True)
        self.last_recall_status = status
        nxt, owners = verified_next(diag)
        if nxt is not None and votes.get(nxt, 0.) > 0.:
            self.stop_status = "verified_recall"
            self.verified_episode_ids = owners
            return True
        return False

    def report(self):
        return {"adaptive": self.adaptive, "retry": self.retry,
                "deferred_associative": self.deferred,
                "completed_extra": self.completed_extra,
                "stop_status": self.stop_status,
                "last_recall_status": self.last_recall_status,
                "verified_episode_ids": list(self.verified_episode_ids),
                "search_rows": list(self.search_rows)}


def current_theta_preparation(hippo):
    preparation = _SCOPE.get()
    return preparation if preparation is not None and hippo is not None and preparation.hippo is hippo else None


@contextmanager
def theta_preparation(preparation):
    if _SCOPE.get() is not None or not isinstance(preparation, ThetaPreparation):
        raise RuntimeError("Nested or invalid Wave52 query preparation")
    token = _SCOPE.set(preparation)
    try:
        yield preparation
    finally:
        _SCOPE.reset(token)
