"""Wave46: bounded cortical replay cadence from native energy and queue pressure.

No tag, priority, queue, quota or transfer-law writes. Thresholds are engineering
hypotheses; receipt coverage is not semantic memory or a biological engram.
"""
from dataclasses import dataclass
import math

from .replay_resilience import queue_coverage


def _unit(value, name):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return float(value)


@dataclass(frozen=True)
class ReplayScanPlan:
    reason: str
    interval_ms: int
    release_min: float
    distinct_events: int
    located_records: int
    pressure: float

    @property
    def permitted(self):
        return self.reason == "scan"


def plan_scan(queue, capacity, zone_atp, zone_ado, energy_floor, base_interval_ms, elapsed_ms):
    """Use paired ATP/Ado (never min ATP combined with max Ado from another zone).

    The same engineering release proxy as SCCO metabolic replay is used.
    At/below the native plasticity energy floor, hold. Above it, permit a
    scan no faster than the original interval, slowing by 2x/4x according
    to energy reserve and addressed event pressure. Sparse or duplicate
    queues do not earn maximum frequency merely by occupying slots.
    Elapsed time is since both the last actual scan and the last replay.
    """
    if type(capacity) is not int or capacity < 1:
        raise ValueError("invalid replay capacity")
    if type(base_interval_ms) is not int or base_interval_ms < 1:
        raise ValueError("invalid base replay interval")
    try:
        valid_elapsed = type(elapsed_ms) in (int, float) and math.isfinite(elapsed_ms)
    except OverflowError:
        valid_elapsed = False
    if not valid_elapsed:
        raise ValueError("invalid elapsed replay clock")
    floor = _unit(energy_floor, "energy floor")
    atp, ado = tuple(zone_atp), tuple(zone_ado)
    if not atp or len(atp) != len(ado):
        raise ValueError("paired zonal evidence required")
    release = min(_unit(e, "ATP") / (1 + (_unit(a, "Ado") / .35)**2)
                  for e, a in zip(atp, ado))
    coverage = queue_coverage(queue)
    distinct, located = coverage["distinct_events"], coverage["located_records"]
    pressure = min(1., max(distinct / capacity, .5 * located / capacity))
    queue_stride = 1 if pressure >= .75 else 2 if pressure >= .25 else 4
    reserve = (release - floor) / (1 - floor) if floor < 1 else 0.
    energy_stride = 1 if reserve >= .5 else 2 if reserve >= .25 else 4
    interval = base_interval_ms * max(queue_stride, energy_stride)
    reason = ("energy_hold" if release <= floor else
              "no_addressed_receipts" if not distinct else
              "cadence_hold" if elapsed_ms < interval else "scan")
    return ReplayScanPlan(reason, interval, release, distinct, located, pressure)
