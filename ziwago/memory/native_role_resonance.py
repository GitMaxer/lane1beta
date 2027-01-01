"""Experimental, owner-scoped role-addressed post-CA3 transport.

No persistent hooks, new memory authority, lexical chart, or extra ticks.
The acquired-page API accepts only validated coordinate leases; the separate
source-only probe does not claim that its lanes are HKB pages.
"""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from dataclasses import dataclass
from threading import RLock
import numpy as np
from . import native_knowledge_port as port
from .native_knowledge_core import ROLES, digest
from .native_knowledge_coordinates import plan_role_read

_LOCK = RLock()
_BIND = ContextVar("role_resonance", default=None)


@dataclass(frozen=True)
class PhaseGOA:
    """Frozen FIT-only phase/role sensitivity. No token, label, or held inputs.

    Angles are not invented: measured local differential response determines
    precedence under bounded native time. Canonical field bytes never change.
    """
    ranks: tuple
    evidence: tuple

    @classmethod
    def fit(cls, pairs):
        # (position, role, matched dose, dendritic contrast, source contrast)
        cells = {}
        for pos, role, dose, response, contrast in pairs:
            if type(pos) is not int or pos < 0 or role not in ROLES:
                raise ValueError("invalid calibration address")
            if not np.isfinite([dose, response, contrast]).all() or min(dose,response,contrast)<0:
                raise ValueError("invalid contrast")
            if dose > 1e-10 and contrast > 1e-10 and response > 1e-10:
                cells.setdefault((pos,role),[]).append(response/(dose*contrast))
        ranks=[]; evidence=[]
        for pos in sorted({p for p,r in cells}):
            # At least two independently contrasted roles. Invariant or
            # unobserved roles retain their original positions; never impute.
            identified=tuple(r for r in ROLES if (pos,r) in cells)
            if len(identified)<2:continue
            val={r:float(np.median(cells[pos,r])) for r in identified}
            ranks.append((pos,tuple(sorted(identified,key=lambda r:(-val[r],ROLES.index(r))))))
            evidence.append((pos,tuple((r,len(cells[pos,r]),val[r]) for r in identified)))
        return cls(tuple(ranks),tuple(evidence))

    def order(self, position, lanes):
        rank=dict(self.ranks).get(position)
        if not rank:return tuple(lanes)
        ordered=iter(sorted((l for l in lanes if l.kind in rank),key=lambda l:rank.index(l.kind)))
        return tuple(next(ordered) if l.kind in rank else l for l in lanes)


class RoleWindow(port.Window):
    def __init__(self,s,q,position,binding):
        self.session=s;self.cortex=s.owner.moe_cortex;self.start=int(s.owner.chemistry.tick)
        self.position=int(position);self.delivered=[];self.ca3=port._hash_tensor(q);self.frame_rows=[]
        self.local_rows=[];self.binding=binding
        chem=s.owner.chemistry
        e=np.clip((chem.zone_atp*(1-chem.zone_ado)).detach().cpu().numpy(),0,1)
        rec=[]
        for z in range(s.core.zones):
            v=getattr(self.cortex,"_last_col_spikes",{}).get(z)
            rec.append(float((v!=0).float().mean()) if v is not None and v.numel() else 0.)
        c=tuple(float(np.clip(getattr(chem.s,k,0.)/2.,0,1)) for k in ("ach","ne","da","ht"))
        self.plan=s.core.plan(binding[6] or s.source,e,rec,c,s.budget,adaptive=s.mode in ("CB","observe"))
        self.by_zone={z:() for z in self.plan.zones};self.calls=0
        _,view,lease,phase,sham,_,_=binding
        if view is not None:
            p=plan_role_read(view,lease,self.plan)
            for route in p.routes:self.by_zone[route.zone]+=(route.lane,)
            self.readout=[dict(record=r.address.key,role=r.address.role,zone=r.zone,geometry=digest(r.lane.values)) for r in p.routes]
            self.deferred=[dict(record=a.key,role=a.role) for a in p.deferred]
            self.active_pairs=list(p.interaction_indices)
        else:
            # Explicit source-only probe: no pages, no acquisition, no sketch.
            self.readout=[];self.deferred=[];self.active_pairs=[]
            for z,w in zip(self.plan.zones,self.plan.weights):
                group=[]
                for name,sl,field in zip(ROLES,s.core.layout.slices,s.source.fields):
                    v=np.zeros(64,dtype=np.float32);v[sl]=field
                    group.append(port.Lane("source_only",name,0,v,w))
                self.by_zone[z]=tuple(group)
        for z,group in self.by_zone.items():
            if phase is not None:group=phase.order(self.position,group)
            if sham=="flat":group=port.collapse(group)
            self.by_zone[z]=group

    def finish(self,out):
        super().finish(out)
        row=self.session.windows[-1]
        row.update(role_addressed=True,deferred=self.deferred,eligible_pairs=self.active_pairs,
                   phase_calibrated=self.position in dict(self.binding[3].ranks) if self.binding[3] else False,
                   dendritic=self.local_rows,acquired=self.binding[1] is not None,
                   activation_source=self.plan.source)
        delivered={(r["record"],r["kind"]) for r in self.delivered if r["dose"]>0}
        row["undelivered"]=[r for r in self.readout if (r["record"],r["role"]) not in delivered]


def _snapshot(col,result,tick,zone):
    # Actual post-step states, not prediction models. Preserve all 7 branches.
    p=col.pyr
    def arr(t):return t.detach().float().cpu().numpy().tolist()
    return dict(tick=int(tick),zone=zone,branches=arr(col.dendrite._last_branch_act), branch_v=arr(col.dendrite.branch_v), vd=arr(p.v_d),vs=arr(p.v_s),spikes=arr(result.s))


@contextmanager
def role_session(owner,bank,*,view=None,lease=None,source=None,phase=None,sham=None,
                 mode="CB",budget=2,max_gain=.1,record_dendrites=True,activation_source=None):
    """Read-only owner-local opt-in, historical port remains unchanged.

    Passing source is explicitly source-only; it cannot fallback from lease.
    Context-bound factory dispatch preserves behavior for other owners.
    """
    if (view is None)!=(lease is None) or (view is None)==(source is None):
        raise ValueError("exactly one acquired lease or explicit source")
    if phase is not None and not isinstance(phase,PhaseGOA):raise ValueError("invalid phase model")
    if sham not in (None,"flat") or (view is not None and sham is not None):raise ValueError("invalid sham")
    h=view.validate(lease,owner=owner,bank=bank) if view is not None else source
    if activation_source is not None and (view is not None or activation_source.layout!=bank.layout):
        raise ValueError("fixed activation allowed only in source-only counterfactuals")
    before=bank.fingerprint();result=[]
    with _LOCK,port.knowledge_session(owner,bank,h,mode=mode,budget=budget,max_gain=max_gain) as s:
        if _BIND.get() is not None:raise RuntimeError("nested role scope")
        binding=(s,view,lease,phase,sham,record_dendrites,activation_source)
        token=_BIND.set(binding);orig=port.Window
        def factory(session,q,position):
            b=_BIND.get()
            return RoleWindow(session,q,position,b) if b is binding and session is s else orig(session,q,position)
        try:
            port.Window=factory
            with ExitStack() as stack:
                if record_dendrites:
                    for z,col in enumerate(owner.moe_cortex.columns):
                        old=col.step
                        def wrap(*a,_old=old,_z=z,_col=col,**kw):
                            out=_old(*a,**kw);w=port._WINDOW.get()
                            if isinstance(w,RoleWindow) and w.binding is binding:
                                w.local_rows.append(_snapshot(_col,out,owner.moe_cortex.global_clock_tick,_z))
                            return out
                        # Restore exact attribute ownership (method vs instance).
                        had="step" in col.__dict__;previous=col.__dict__.get("step")
                        setattr(col,"step",wrap)
                        stack.callback(setattr,col,"step",previous) if had else stack.callback(delattr,col,"step")
                yield result
        finally:
            port.Window=orig;_BIND.reset(token)
    if view is not None:view.validate(lease,owner=owner,bank=bank)
    if before!=bank.fingerprint():raise RuntimeError("read changed HKB")
    result.extend(s.windows)
