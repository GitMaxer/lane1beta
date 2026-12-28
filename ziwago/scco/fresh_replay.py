"""Wave55: opt-in cohort-aware ordering, not fabricated replay or priority writes.

Freshness is a pinned presentation cohort from a real queue and a physical
admission clock. Cue overlap is not proof of episode-specific transfer.
"""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import math
from .episodic_replay import EPISODIC_MODE, PERSISTENT_MODE

_SCOPE = ContextVar("native_fresh_replay", default=None)
MODES = ("qualified_priority", "fresh_balanced")
SPECIFIC_MODE = "fresh_specific"
CLOSURE_MODE = "fresh_closure"
NAMESPACES = ("wave55","wave56","wave57")


def identity(record, namespace="wave55"):
    if namespace not in NAMESPACES:
        raise ValueError("Invalid fresh presentation namespace")
    receipt = record.get("learning_receipt") or {}
    return receipt.get(f"{namespace}_presentation_id"), receipt.get(f"{namespace}_admitted_tick")


def pin_fresh(queue, *, first_tick, final_tick, namespace="wave55"):
    if (type(first_tick) is not int or type(final_tick) is not int
            or not 0 <= first_tick < final_tick or namespace not in NAMESPACES):
        raise ValueError("Invalid fresh replay cohort clock")
    fresh = {}
    for row in queue:
        pid, tick = identity(row,namespace)
        if pid is None and tick is None:
            continue
        if (not isinstance(pid,str) or not pid.startswith(namespace+"/") or pid in fresh
                or type(tick) is not int or not first_tick < tick <= final_tick
                or row["learning_receipt"].get("loss_status") != "scored"):
            raise ValueError("Invalid fresh presentation provenance")
        fresh[pid] = tick
    return fresh


def cohort_order(queue, fresh, positives, mode, namespace="wave55"):
    if mode not in MODES or namespace not in NAMESPACES:
        raise ValueError("Invalid cohort ordering mode")
    cohorts = []
    for row in queue:
        pid, tick = identity(row,namespace)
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
    def __init__(self, core, mode, fresh, namespace="wave55", specificity=None, *, wave58=False):
        if (mode not in (*MODES,SPECIFIC_MODE,CLOSURE_MODE,EPISODIC_MODE,PERSISTENT_MODE) or namespace not in NAMESPACES
                or (namespace in ("wave56","wave57")) != (specificity is not None)
                or mode==SPECIFIC_MODE and namespace not in ("wave56","wave57")
                or mode==CLOSURE_MODE and namespace!="wave57"
                or type(wave58) is not bool or wave58 and namespace!="wave57"
                or mode in (EPISODIC_MODE,PERSISTENT_MODE) and not wave58):
            raise ValueError("Invalid fresh replay mode or specificity")
        self.core, self.mode, self.fresh = core, mode, dict(fresh)
        self.namespace = namespace
        self.wave58 = wave58
        self.reserve_receipts = []
        self.specificity = None
        if specificity is not None:
            from .replay_specificity import ReplaySpecificity
            if set(specificity) != set(fresh):
                raise ValueError("Incomplete fresh specificity")
            if wave58:
                from .episodic_replay import EpisodicSpecificity
                self.specificity = EpisodicSpecificity(specificity)
            elif namespace=="wave57":
                from .closure_specificity import ClosureSpecificity
                self.specificity = ClosureSpecificity(specificity)
            else:
                self.specificity = ReplaySpecificity(specificity)
        self.positives = Counter()
        self.scans, self.captures, self.energy = [], [], []
        self.pending = None

    def admit(self, chem):
        release, permitted = energy_release(chem.zone_atp.detach().cpu().tolist(),
            chem.zone_ado.detach().cpu().tolist(), float(chem.cfg.theta_energy))
        self.energy.append({"tick": int(chem.tick), "release_min": release,
                            "floor": float(chem.cfg.theta_energy), "permitted": permitted})
        return permitted

    def opportunities(self, columns, queue, factor, cohorts=None):
        """Read-only pre-scan or explicit boundary probe; no clock changes."""
        if not self.wave58:
            raise RuntimeError("Opportunity profile requires Wave58")
        from .replay_qualification import opportunity_profile
        if cohorts is None:
            _,cohorts,_=cohort_order(queue,self.fresh,self.positives,"fresh_balanced",self.namespace)
        profiles=opportunity_profile(columns,queue,factor)
        out=[]
        for record,cohort,profile in zip(queue,cohorts,profiles,strict=True):
            meta=self.specificity.row(record) if cohort=="fresh" else None
            out.append({**profile,"cohort":cohort,
                    "presentation_id":identity(record,self.namespace)[0],
                    "event_id":meta["event_id"] if meta else None,
                    "lane":meta["lane"] if meta else None})
        return out

    def select(self, columns, queue, factor, tick):
        from .replay_qualification import _select_capture_ordered
        if self.pending is not None:
            raise RuntimeError("Unconsumed replay candidate")
        mode = "fresh_balanced" if self.mode in (SPECIFIC_MODE,CLOSURE_MODE,EPISODIC_MODE,PERSISTENT_MODE) else self.mode
        order, cohorts, preferred = cohort_order(queue,self.fresh,self.positives,mode,self.namespace)
        if self.mode==SPECIFIC_MODE:
            order = self.specificity.order(queue,order,cohorts)
        elif self.mode==CLOSURE_MODE:
            order = self.specificity.closure_order(queue,order,cohorts)
        elif self.mode in (EPISODIC_MODE,PERSISTENT_MODE):
            order = self.specificity.episodic_order(queue,order,cohorts)
        opportunity = self.opportunities(columns,queue,factor,cohorts) if self.wave58 else None
        index, stats = _select_capture_ordered(columns,queue,factor,order)
        row = {"tick": int(tick), "preferred": preferred if mode == "fresh_balanced" else None,
               "available": dict(Counter(cohorts)), "prior_positive": dict(self.positives),
               "selected": cohorts[index] if index is not None else None, **stats}
        if opportunity is not None:
            row["opportunity"]=opportunity
            row["tag_reserve"]=0.
            if index is not None:
                if opportunity[index]["status"]!="positive":
                    raise RuntimeError("Wave58 opportunity disagrees with native capture preview")
                if self.mode==PERSISTENT_MODE:
                    eligible={r["event_id"] for i,r in enumerate(opportunity) if i!=index
                              and r["cohort"]=="fresh" and r["lane"]=="distinct" and r["status"]=="positive"}
                    row["tag_reserve"]=self.specificity.reserve(cohorts[index],self.specificity.row(queue[index]),eligible)
            elif any(r["status"]=="positive" for r in opportunity):
                raise RuntimeError("Wave58 empty scan had positive native opportunity")
        if index is not None:
            pid, admitted = identity(queue[index],self.namespace)
            row.update(presentation_id=pid, admitted_tick=admitted,
                       age_ticks=tick-admitted if admitted is not None else None)
            if admitted is not None and admitted >= tick:
                raise RuntimeError("Fresh replay cannot precede admission")
            if self.specificity is not None:
                row["specificity"] = self.specificity.row(queue[index])
            self.pending = (queue[index],row)
        self.scans.append(row)
        return index,stats

    def capture_function(self, record):
        from .replay_qualification import qualified_capture
        if not self.wave58 or self.mode!=PERSISTENT_MODE:
            return qualified_capture
        if self.pending is None or self.pending[0] is not record:
            raise RuntimeError("Tag reserve lacks selected admission")
        reserve=self.pending[1]["tag_reserve"]
        if not reserve:
            return qualified_capture
        def capture(syn,cue,factor,return_stats=True):
            result=qualified_capture(syn,cue,factor,return_stats=True,tag_reserve=reserve)
            self.reserve_receipts.append({k:result[k] for k in
                ("reserved_contacts","reserved_tag_l1","tag_before_l1","tag_after_l1","applied_transfer_l1")})
            return result if return_stats else result["matching_synapses"]
        return capture

    def captured(self, record, stats, audit, tick):
        if self.pending is None or self.pending[0] is not record or self.pending[1]["tick"] != tick:
            raise RuntimeError("Replay capture lacks exact selected candidate")
        _, row = self.pending
        applied = stats["applied_transfer_l1"]
        if not math.isfinite(applied) or applied < 0:
            raise ValueError("Invalid actual replay transfer")
        if applied > 0:
            self.positives[row["selected"]] += 1
        if self.specificity is not None:
            self.specificity.observe(row["specificity"],applied>0)
        if self.wave58:
            row={**row,"reserve_receipts":list(self.reserve_receipts)}
            self.reserve_receipts.clear()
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
def fresh_replay_scope(core, mode, fresh, *, namespace="wave55", specificity=None, wave58=False):
    if (_SCOPE.get() is not None or getattr(core,"_evaluation_depth",0)
            or not core.chemistry.is_awake):
        raise RuntimeError("Exclusive awake replay experiment required")
    scope = FreshReplay(core,mode,fresh,namespace,specificity,wave58=wave58)
    token = _SCOPE.set(scope)
    try:
        current_fresh_replay(core)
        yield scope
        if scope.pending is not None:
            raise RuntimeError("Unconsumed fresh replay capture")
    finally:
        _SCOPE.reset(token)
