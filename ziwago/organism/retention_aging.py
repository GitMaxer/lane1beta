"""Wave68 bounded, owner-bound opt-in physical FF reservoir aging.

No checkpoint fields and no changes to stock/evaluation/teaching behavior.
Only authorizes the existing native elapsed-time update, never a second tick.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import math

_SCOPE = ContextVar("wave68_retention_aging", default=None)


def current_aging_scope():
    return _SCOPE.get()


def _require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _durable(core):
    return (getattr(core, "_evaluation_depth", 0) == 0
            and core.learning_enabled and core.life.learning_enabled
            and not core.life.training_active)


class _AgingScope:
    def __init__(self, core, mode, ticks, max_cells, clearance_plan, origin_transport):
        self.core, self.mode, self.ticks = core, mode, ticks
        self.start = int(core.chemistry.tick)
        self.clearance_plan = clearance_plan
        self.origin_transport = origin_transport
        self.extra_fast_l1 = 0.
        self.by_syn = {}
        self.rows = []
        self.pending = {}
        self.last = {}
        cells = 0
        for cid, col in enumerate(core.moe_cortex.columns):
            syn = col.w_ff
            cells += syn.w_fast.numel()
            _require(id(syn) not in self.by_syn, "Aliased FF native clock")
            dt = float(col.pyr.cfg.dt)
            _require(math.isfinite(dt) and dt > 0, "Invalid native dt")
            self.by_syn[id(syn)] = (cid, syn, dt)
            self.last[cid] = self.start
        _require(self.by_syn and cells <= max_cells and ticks * len(self.by_syn) <= 32768,
                 "Wave68 FF audit cell/receipt budget exceeded")

    def summary(self):
        rows = self.rows
        return {"mode": self.mode, "start_tick": self.start,
                "end_tick": int(self.core.chemistry.tick), "calls": len(rows),
                "expected_calls": self.ticks * len(self.by_syn),
                "authorized_calls": sum(r["decay_authorized"] for r in rows),
                "actual_decay_calls": sum(r["native_decay_enabled"] for r in rows),
                "fast_delta_l1": sum(r["fast_delta_l1"] for r in rows),
                "slow_delta_l1": sum(r["slow_delta_l1"] for r in rows),
                "protected_change_count": sum(r["protected_change_count"] for r in rows),
                "tags_unchanged": all(r["tags_unchanged"] for r in rows),
                "eligibility_unchanged": all(r["eligibility_unchanged"] for r in rows),
                "rows": list(rows), **({"clearance_plan": self.clearance_plan.receipt,
                "extra_fast_l1": sum(r["clearance"]["extra_fast_l1"] for r in rows),
                "clearance_writes": sum(r["clearance"]["changed_contacts"] for r in rows)}
                if self.clearance_plan is not None else {})}


@contextmanager
def aging_scope(core, mode, *, ticks, max_cells=262144, clearance_plan=None, origin_transport=None):
    _require(_SCOPE.get() is None and _durable(core)
             and core.chemistry.is_awake and mode in ("stock", "autonomous_ff", "selective_ff")
             and type(ticks) is int and 1 <= ticks <= 4096
             and type(max_cells) is int and 1 <= max_cells <= 1048576,
             "Wave68 requires an exclusive durable non-teaching awake owner and bounded schedule")
    if mode == "selective_ff":
        from .replay_clearance import ClearancePlan
        _require(isinstance(clearance_plan, ClearancePlan) and clearance_plan.core is core
                 and clearance_plan.ticks == ticks and clearance_plan.start_tick == int(core.chemistry.tick),
                 "Wave73 requires a same-endpoint owner-bound clearance plan")
    else:
        _require(clearance_plan is None, "Unexpected Wave73 plan in stock clock")
    if origin_transport is not None:
        from .origin_transport import SlowOriginTransport
        _require(mode=="selective_ff" and isinstance(origin_transport,SlowOriginTransport)
                 and origin_transport.core is core and origin_transport.clearance is clearance_plan
                 and origin_transport.start==int(core.chemistry.tick) and origin_transport.ticks==ticks
                 and not origin_transport.sealed,"Wave77 invalid owner-bound transport")
    scope = _AgingScope(core, mode, ticks, max_cells, clearance_plan, origin_transport)
    if clearance_plan is not None:
        _require(all(sid in scope.by_syn and scope.by_syn[sid][:2] == entry[:2]
                     for sid,entry in clearance_plan.columns.items()),
                 "Wave73 plan no longer owns native synapses")
        clearance_plan.validate_endpoint()
    token = _SCOPE.set(scope)
    try:
        yield scope
        _require(not scope.pending and len(scope.rows) == ticks * len(scope.by_syn)
                 and int(core.chemistry.tick) == scope.start + ticks
                 and all(t == scope.start + ticks for t in scope.last.values()),
                 "Wave68 missed a physical FF clock")
    finally:
        _SCOPE.reset(token)


def before_aging(syn, *, clock_tick, dt_ms, decay_weights, plasticity_enabled, pre_active):
    scope = _SCOPE.get()
    if scope is None or id(syn) not in scope.by_syn:
        return None, decay_weights
    import torch
    from ..core.synapse import SCAFFOLD_PLASTIC
    cid, owner, native_dt = scope.by_syn[id(syn)]
    tick = int(scope.core.chemistry.tick)
    _require(owner is syn and _durable(scope.core)
             and type(clock_tick) is int and clock_tick == tick
             and scope.last[cid] + 1 == tick <= scope.start + scope.ticks
             and cid not in scope.pending and dt_ms == native_dt
             and bool(getattr(syn, "externally_clocked", False))
             and decay_weights is False and plasticity_enabled is False,
             "Wave68 FF clock is not one real non-teaching owner tick")
    authorize = scope.mode in ("autonomous_ff", "selective_ff") and scope.core.chemistry.is_awake
    enabled = authorize and bool(syn.learning_enabled)
    with torch.no_grad():
        fast, slow = syn.w_fast.clone(), syn.w_slow.clone()
        expected_fast, expected_slow = fast.clone(), slow.clone()
        mask = torch.ones_like(syn.mask)
        protected=syn._has_weight_protection()
        protection_mode="scaffold" if protected and syn.enable_scaffold else "protected" if protected else "scalar"
        if protected:
            mask = ~syn._protected_weight_mask()
            if syn.enable_scaffold:
                mask &= syn.scaffold_state == SCAFFOLD_PLASTIC
        rate = float(syn.cfg.decay)
        _require(math.isfinite(rate) and 0 <= rate <= 1, "Invalid native slow decay rate")
        if enabled:
            # Shared exact dtype/rounding law for the audit and both Wave77 references.
            from .origin_transport import decay_reference
            decay_reference(expected_fast,mask,.9995,dt_ms,protection_mode)
            decay_reference(expected_slow,mask,rate,dt_ms,protection_mode)
        # First audit the exact native baseline. A targeted adjustment uses
        # only its remaining fast reservoir and current mutable support.
        base_fast = expected_fast
        if scope.clearance_plan is not None:
            if enabled:
                expected_fast, clearance = scope.clearance_plan.preview(
                    syn, base_fast, dt=dt_ms, mutable=mask & syn.mask)
            else:
                clearance = {"eligible_contacts":0, "changed_contacts":0,
                             "extra_fast_l1":0., "rounding_abstentions":0}
        receipt = {"column_id": cid, "tick": tick, "phase": scope.core.chemistry.phase,
                   "dt_ms": dt_ms, "pre_active": pre_active, "decay_authorized": authorize,
                   "native_decay_enabled": enabled, "slow_rate": rate, "fast_rate": 0.9995,
                   "protected_contacts": int((~mask & syn.mask).sum())}
        if scope.clearance_plan is not None:
            receipt.update(clearance=clearance, clearance_committed=False)
        if scope.origin_transport is not None:
            receipt["origin_protection_mode"]=protection_mode
        payload = (receipt, fast, slow, expected_fast, expected_slow, mask,
                   syn.tag.clone(), syn.eligibility.clone(), base_fast)
    scope.pending[cid] = payload
    return payload, authorize


def commit_clearance(payload, syn):
    """One native FF clock continuation, after normal reservoir decay.

    No extra elapsed time, replay, resource expenditure, spike or teaching.
    This is the Wave73 actual write; before/after hooks independently audit it.
    """
    scope = _SCOPE.get()
    if payload is None or scope is None or scope.clearance_plan is None:
        return
    import torch
    row, _, _, expected, slow, mask, _, _, base = payload
    cid=row["column_id"]
    _require(scope.pending.get(cid) is payload and scope.by_syn[id(syn)][1] is syn
             and _durable(scope.core) and not row["clearance_committed"]
             and int(scope.core.chemistry.tick)==row["tick"],
             "Wave73 unmatched or duplicate clearance clock")
    with torch.no_grad():
        _require(torch.equal(syn.w_fast,base) and torch.equal(syn.w_slow,slow),
                 "Wave73 clearance must follow exact native decay")
        if row["native_decay_enabled"]:
            actual, details=scope.clearance_plan.preview(syn,syn.w_fast,
                dt=row["dt_ms"],mutable=mask & syn.mask)
            _require(torch.equal(actual,expected) and details==row["clearance"],
                     "Wave73 clearance preview changed")
            if details["changed_contacts"]:
                moved=actual!=syn.w_fast
                syn.w_fast[moved]=actual[moved]
        row["clearance_committed"]=True


def after_aging(payload, syn):
    if payload is None:
        return
    import torch
    scope = _SCOPE.get()
    row, fast, slow, ef, es, mask, tag, eligibility, base = payload
    cid = row["column_id"]
    _require(scope is not None and scope.pending.get(cid) is payload
             and scope.by_syn[id(syn)][1] is syn and _durable(scope.core),
             "Wave68 aging receipt owner mismatch")
    with torch.no_grad():
        if scope.clearance_plan is not None:
            _require(row["clearance_committed"] and
                     float((syn.w_fast.double()-base.double()).abs().sum())==row["clearance"]["extra_fast_l1"],
                     "Wave73 missing or unmatched actual clearance")
            dose=scope.extra_fast_l1+row["clearance"]["extra_fast_l1"]
            _require(dose<=scope.clearance_plan.receipt["max_extra_l1"]+1e-12,
                     "Wave73 clearance exceeded replay-derived budget")
            scope.extra_fast_l1=dose
        _require(torch.equal(ef, syn.w_fast) and torch.equal(es, syn.w_slow),
                 "Wave68 native reservoir clock disagrees with protected-aware law")
        fc, sc = syn.w_fast != fast, syn.w_slow != slow
        row.update(fast_delta_l1=float((syn.w_fast.double()-fast.double()).abs().sum()),
                   slow_delta_l1=float((syn.w_slow.double()-slow.double()).abs().sum()),
                   changed_contacts=int((fc | sc).sum()),
                   protected_change_count=int(((fc | sc) & ~mask).sum()),
                   tags_unchanged=torch.equal(tag, syn.tag),
                   eligibility_unchanged=torch.equal(eligibility, syn.eligibility))
        _require(row["protected_change_count"] == 0 and row["tags_unchanged"]
                 and row["eligibility_unchanged"], "Wave68 teaching/protection invariant violated")
        if scope.origin_transport is not None:
            row["origin_transport"]=scope.origin_transport.advance(syn,row,slow,syn.w_slow,mask,row["origin_protection_mode"])
    scope.rows.append(row)
    scope.last[cid] = row["tick"]
    del scope.pending[cid]
