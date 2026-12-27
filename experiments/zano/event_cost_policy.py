"""Wave43 causal per-bin compute arbitration; timings never decide physics."""
from dataclasses import dataclass
import math


@dataclass
class _Bin:
    count: int = 0
    native: float | None = None
    event: float | None = None
    last: str | None = None


class EventCostPolicy:
    """Explore both engines, periodically refresh, use observed EWMA only.

    The bins describe the current cache's dirty fraction and epoch horizon.
    No future inputs or user-supplied timing record enters native replay.
    """
    def __init__(self):
        self.bins = {}

    def choose(self, dirty, zones, ticks):
        if (type(dirty) is not int or type(zones) is not int or type(ticks) is not int
                or zones < 1 or not 0 <= dirty <= zones or ticks < 1):
            raise ValueError("event cost geometry")
        key = (0 if dirty == 0 else 1 if dirty*4 <= zones else 2 if dirty*2 <= zones else 3,
               0 if ticks == 1 else 1 if ticks <= 4 else 2)
        b = self.bins.setdefault(key, _Bin())
        if b.event is None:
            action, reason = "event", "explore_event"
        elif b.native is None:
            action, reason = "native", "explore_native"
        elif b.count % 8 == 0:
            action, reason = ("native" if b.last == "event" else "event"), "refresh"
        else:
            # 10% hysteresis suppresses switching for near-identical costs.
            if b.last == "event":
                action = "native" if b.native < .9*b.event else "event"
            else:
                action = "event" if b.event < .9*b.native else "native"
            reason = "measured"
        return key, action, reason

    def observe(self, key, action, elapsed_ns, ticks):
        if (key not in self.bins or action not in ("event", "native")
                or type(elapsed_ns) is not int or elapsed_ns <= 0
                or type(ticks) is not int or ticks <= 0):
            raise ValueError("invalid cost observation")
        b = self.bins[key]
        cost = elapsed_ns/ticks
        if not math.isfinite(cost):
            raise ValueError("nonfinite cost")
        prior = getattr(b, action)
        setattr(b, action, cost if prior is None else .75*prior+.25*cost)
        b.count += 1
        b.last = action
