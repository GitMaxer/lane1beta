"""Wave55: opt-in cohort-aware ordering, not fabricated replay or priority writes.

Freshness is a pinned presentation cohort from a real queue and a physical
admission clock. Cue overlap is not proof of episode-specific transfer.
"""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import math

_SCOPE = ContextVar("native_fresh_replay", default=None)
MODES = ("qualified_priority", "fresh_balanced")


def identity(record):
    receipt = record.get("learning_receipt") or {}
    return receipt.get("wave55_presentation_id"), receipt.get("wave55_admitted_tick")


def pin_fresh(queue, *, first_tick, final_tick):
    if (type(first_tick) is not int or type(final_tick) is not int
            or not 0 <= first_tick < final_tick):
        raise ValueError("Invalid fresh replay cohort clock")
    fresh = {}
    for row in queue:
        pid, tick = identity(row)
        if pid is None and tick is None:
            continue
        if (not isinstance(pid,str) or not pid.startswith("wave55/") or pid in fresh
                or type(tick) is not int or not first_tick < tick <= final_tick
                or row["learning_receipt"].get("loss_status") != "scored"):
            raise ValueError("Invalid fresh presentation provenance")
        fresh[pid] = tick
    return fresh


def cohort_order(queue, fresh, positives, mode):
    if mode not in MODES:
        raise ValueError("Invalid cohort ordering mode")
    cohorts = []
    for row in queue:
        pid, tick = identity(row)
        if pid is None and tick is None:
            cohorts.append("carried")
        elif pid in fresh and fresh[pid] == tick:
            cohorts.append("fresh")
        else:
            raise ValueError("Unpinned replay presentation")
    preferred = ("fresh" if positives.get("fresh",0) <= positives.get("carried",0) else "carried")
    order = sorted(range(len(queue)), key=lambda i: (
        int(mode == "fresh_balanced" and cohorts[i] == preferred), queue[i]["priority"]), reverse=True)
    return order, cohorts, preferred


def energy_release(atp, ado, floor):
    if (not atp or len(atp) != len(ado) or
            any(type(x) not in (int,float) or not math.isfinite(x) or not 0 <= x <= 1
                for x in (*atp,*ado,floor))):
        raise ValueError("Invalid zonal energy evidence")
    release = min(e/(1+(a/.35)**2) for e,a in zip(atp,ado))
    return release, release > floor


class FreshReplay:
    def __init__(self, core, mode, fresh):
        if mode not in MODES:
            raise ValueError("Invalid fresh replay mode")
        self.core, self.mode, self.fresh = core, mode, dict(fresh)
        self.positives = Counter()
        self.scans, self.captures, self.energy = [], [], []
        self.pending = None

    def admit(self, chem):
        release, permitted = energy_release(chem.zone_atp.detach().cpu().tolist(),
            chem.zone_ado.detach().cpu().tolist(), float(chem.cfg.theta_energy))
        self.energy.append({"tick": int(chem.tick), "release_min": release,
                            "floor": float(chem.cfg.theta_energy), "permitted": permitted})
        return permitted

    def select(self, columns, queue, factor, tick):
        from .replay_qualification import _select_capture_ordered
        if self.pending is not None:
            raise RuntimeError("Unconsumed replay candidate")
        order, cohorts, preferred = cohort_order(queue,self.fresh,self.positives,self.mode)
        index, stats = _select_capture_ordered(columns,queue,factor,order)
        row = {"tick": int(tick), "preferred": preferred if self.mode == "fresh_balanced" else None,
               "available": dict(Counter(cohorts)), "prior_positive": dict(self.positives),
               "selected": cohorts[index] if index is not None else None, **stats}
        if index is not None:
            pid, admitted = identity(queue[index])
            row.update(presentation_id=pid, admitted_tick=admitted,
                       age_ticks=tick-admitted if admitted is not None else None)
            if admitted is not None and admitted >= tick:
                raise RuntimeError("Fresh replay cannot precede admission")
            self.pending = (queue[index],row)
        self.scans.append(row)
        return index,stats

    def captured(self, record, stats, audit, tick):
        if self.pending is None or self.pending[0] is not record or self.pending[1]["tick"] != tick:
            raise RuntimeError("Replay capture lacks exact selected candidate")
        _, row = self.pending
        applied = stats["applied_transfer_l1"]
        if not math.isfinite(applied) or applied < 0:
            raise ValueError("Invalid actual replay transfer")
        if applied > 0:
            self.positives[row["selected"]] += 1
        self.captures.append({**row,"transfer": dict(stats),"audit": dict(audit),"positive": applied>0})
        self.pending = None


def current_fresh_replay(core):
    scope = _SCOPE.get()
    if scope is None or scope.core is not core or getattr(core,"_evaluation_depth",0):
        return None
    if not core.learning_enabled or not core.life.learning_enabled or core.life.training_active:
        raise RuntimeError("Fresh replay is restricted to native non-training waits")
    cfg = core.life.cfg
    if (not cfg.replay_qualification_enabled or not cfg.replay_audit_enabled
            or cfg.replay_balanced_enabled or cfg.replay_resilience_enabled or cfg.replay_homeostasis_enabled):
        raise RuntimeError("Fresh replay cannot stack incompatible native replay policies")
    return scope


@contextmanager
def fresh_replay_scope(core, mode, fresh):
    if (_SCOPE.get() is not None or getattr(core,"_evaluation_depth",0)
            or not core.chemistry.is_awake):
        raise RuntimeError("Exclusive awake replay experiment required")
    scope = FreshReplay(core,mode,fresh)
    token = _SCOPE.set(scope)
    try:
        current_fresh_replay(core)
        yield scope
        if scope.pending is not None:
            raise RuntimeError("Unconsumed fresh replay capture")
    finally:
        _SCOPE.reset(token)
