"""Wave73 bounded post-capture fast-reservoir clearance, not a readout gain.

The policy is pinned to actual certified local replay writes. It is an
experimental elapsed-time decay adjustment, never another synapse tick.
"""
import math

EXTRA_BUDGET_FRACTION = .25
FAST_RATE = .9995


def clearance_fraction(post_l1, max_fast, ticks, dt):
    """Fixed additional per-tick fractional decay and mass allowance."""
    if (type(ticks) is not int or ticks < 1 or not all(math.isfinite(x) for x in
            (post_l1, max_fast, dt)) or min(post_l1, max_fast) < 0 or dt <= 0):
        raise ValueError("Invalid clearance inputs")
    quota = EXTRA_BUDGET_FRACTION * post_l1 / ticks
    return (min(1.-FAST_RATE**dt, quota/max_fast) if max_fast else 0.), quota


def _require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


class ClearancePlan:
    def __init__(self, journal, ticks):
        import torch
        from ..scco.compartment_journal import ORIGINS
        from ..core.synapse import SCAFFOLD_PLASTIC
        from .trainer_handoff import data_sha256
        core = journal.core
        _require(type(ticks) is int and 1 <= ticks <= 4096 and not journal.active
                 and core.chemistry.is_awake and not getattr(core, "_evaluation_depth", 0)
                 and journal.cells <= journal.max_cells <= 1048576,
                 "Wave73 requires bounded, closed awake replay journal")
        self.core, self.ticks = core, ticks
        self._source_journal = journal
        self.start_tick = int(core.chemistry.tick)
        self.columns = {}
        self.endpoints = {}
        rows = []
        with torch.no_grad():
            for cid in sorted(journal.columns):
                s,f,syn,_,_,_,_,paired = journal._certificates(cid)
                ds=syn.w_slow.double()-s["first"].double()
                df=syn.w_fast.double()-f["first"].double()
                d=f["by_origin"]
                closed=paired & (sum(d[k]["slow"] for k in ORIGINS)==ds) & (sum(d[k]["fast"] for k in ORIGINS)==df)
                for k,bit in ORIGINS.items():
                    a,b=d[k]["slow"],d[k]["fast"]
                    closed &= ((a==0)|(a*ds>0)) & ((b==0)|(b*df>0))
                    closed &= ((s["origin"] & bit)!=0)==((a!=0)|(b!=0))
                fresh=d["fresh_post"]
                eligible=closed & fresh["slow"].ne(0) & fresh["fast"].ne(0) & syn._mutable_weight_mask()
                if syn.enable_scaffold:
                    eligible &= syn.scaffold_state==SCAFFOLD_PLASTIC
                # Bound the fraction against BOTH endpoint histories, not just
                # the lower fast value after capture. Rates are identical in
                # the intact and reversed branches.
                maximum=torch.maximum(syn.w_fast.double().abs(),f["first"].double().abs())
                eligible &= maximum>0
                dt=float(core.moe_cortex.columns[cid].pyr.cfg.dt)
                _require(math.isfinite(dt) and dt>0, "Invalid native dt")
                post=fresh["slow"].abs()[eligible]
                cap=post*EXTRA_BUDGET_FRACTION
                quota=cap/ticks
                fractions=(quota/maximum[eligible]).clamp(max=1.-FAST_RATE**dt)
                _require(bool(torch.isfinite(fractions).all()) and bool((fractions>=0).all()), "Invalid clearance fractions")
                if bool(eligible.any()):
                    self.columns[id(syn)]=(cid,syn,eligible.clone(),fractions.clone(),quota.clone(),dt)
                    self.endpoints[id(syn)]=(syn.w_slow[eligible].clone(),syn.w_fast[eligible].clone(),
                                              s["first"][eligible].clone(),f["first"][eligible].clone())
                rows.append({"column_id":cid,"paired_contacts":int(paired.sum()),"closed_contacts":int(closed.sum()),
                    "eligible_contacts":int(eligible.sum()),"fresh_post_l1":float(post.sum()),
                    "max_extra_l1":float(cap.sum()),"max_fraction":float(fractions.max()) if fractions.numel() else 0.,
                    "indices_sha256":data_sha256(eligible.nonzero()),"rates_sha256":data_sha256(fractions)})
        self.receipt={"columns":rows,"start_tick":self.start_tick,"ticks":ticks,
                      "eligible_contacts":sum(r["eligible_contacts"] for r in rows),
                      "fresh_post_l1":sum(r["fresh_post_l1"] for r in rows),
                      "max_extra_l1":sum(r["max_extra_l1"] for r in rows),
                      "budget_fraction":EXTRA_BUDGET_FRACTION,"semantics":"fixed_local_rates_same_endpoint_histories"}

    def validate_endpoint(self):
        """Every selected contact must start in one of the two pinned histories."""
        import torch
        intact=reversed_=True
        for sid,(_,syn,mask,_,_,_) in self.columns.items():
            slow,fast,first_s,first_f=self.endpoints[sid]
            intact &= torch.equal(syn.w_slow[mask],slow) and torch.equal(syn.w_fast[mask],fast)
            reversed_ &= torch.equal(syn.w_slow[mask],first_s) and torch.equal(syn.w_fast[mask],first_f)
        _require(intact or reversed_, "Wave73 mismatched represented endpoint")

    def preview(self, syn, base, *, dt, mutable):
        """Exact dtype-aware post-decay write; abstain if rounding exceeds quota."""
        import torch
        entry=self.columns.get(id(syn))
        if entry is None:
            return base, {"eligible_contacts":0,"changed_contacts":0,"extra_fast_l1":0.,"rounding_abstentions":0}
        _,owner,mask,rates,quota,native_dt=entry
        _require(owner is syn and native_dt==dt and mask.shape==base.shape
                 and mask.device==base.device and mutable.shape==base.shape,
                 "Wave73 clearance geometry or clock changed")
        v=base[mask]
        target=(v.double()*(1.-rates)).to(v.dtype)
        move=(v.double()-target.double()).abs()
        valid=mutable[mask] & (move<=quota) & (target.abs()<=v.abs()) & ((target==0)|(target.sign()==v.sign()))
        result=base.clone()
        result[mask]=torch.where(valid,target,v)
        actual=(result.double()-base.double()).abs()
        return result, {"eligible_contacts":int((mask&mutable).sum()),"changed_contacts":int(actual.count_nonzero()),
            "extra_fast_l1":float(actual.sum()),"rounding_abstentions":int((mutable[mask] & (move>quota)).sum())}
