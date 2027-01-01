"""Experimental fixed-budget causal role-order probe on the existing RACR lease.

No new lane, gain, activation, learned utility, decoder or authority. A
low-observed-local-response heuristic is a physical diagnostic, not language
correctness. Sham reverses only the qualified rank in equal-multiplicity
scheduled slots, preserving original objects/weights and planned role counts.
"""
from __future__ import annotations
from dataclasses import dataclass
from contextlib import contextmanager, ExitStack, nullcontext
from collections import Counter
import math
import numpy as np
from ziwago.memory import native_knowledge_port as port
from ziwago.memory.native_role_resonance import role_session,RoleWindow
from role_window import RoleProtocol,_route_key,_delivery_key
from physical_window_extension import Bits,bits,observe_window,local_method

ARMS=('stock','clock','observe','structured','order_sham')
OPTIONAL_ARMS=('canonical','canonical_sham')

DTYPE={'torch.float32':'<f4','torch.float64':'<f8','torch.int64':'<i8','torch.int32':'<i4','torch.bool':'?','torch.uint8':'u1'}

def array(b):
    if b is None:return None
    if not isinstance(b,Bits):raise TypeError('exact immutable physical bytes required')
    a=np.frombuffer(b.data,dtype=np.dtype(DTYPE.get(b.dtype,b.dtype))).reshape(b.shape)
    if not np.isfinite(a).all():raise ValueError('invalid native observation')
    return a


def physical_evidence(prefix,rows):
    """First completed wave only; actual per-zone source tags and branches."""
    by={(r['tick'],r['zone']):r for r in rows}
    if len(by)!=len(rows):raise ValueError('duplicate local dendritic row')
    f_by={f.tick:f for f in prefix.frames}
    evidence={}
    for d in prefix.deliveries:
        if d.requested_dose<=0:continue
        row=by.get((d.tick,d.zone));f=f_by[d.tick]
        if row is None:continue
        mesh,tags=array(f.mesh),array(f.final_source)
        if mesh is None or tags is None:continue
        if mesh.shape!=tags.shape:raise ValueError('invalid local mesh shape')
        mass=float(mesh[tags==d.zone].astype(np.float64).sum())
        a=np.asarray(row['branches'],dtype=np.float64)
        if a.ndim<1 or a.shape[-1]!=7 or not np.isfinite(a).all():raise ValueError('invalid 7-branch capture')
        branch=float(np.linalg.norm(a))
        if mass<0 or d.measured_delta_norm<=0:raise ValueError('nonphysical first-wave evidence')
        k=_delivery_key(d)
        e=evidence.setdefault(k,dict(count=0,dose=0.,mass=0.,branch=0.))
        e['count']+=1;e['dose']+=d.requested_dose;e['mass']+=mass;e['branch']+=branch
    return evidence


def reorder_budgeted(inventory,evidence,*,elapsed,position,limit,sham=False):
    """Pure remaining order, no new geometry. All unchanged if under-evidenced.

    For each zone, compute how often each original lane slot occurs in the
    remaining physical clock. Permute only equally frequent slots with the
    same original weight. Role identity, per-role planned count, zone budget
    and original lane object are unchanged. Actual routing/dose may diverge;
    that is measured separately in actual paired native receipts.
    """
    if any(type(x) is not int for x in (elapsed,position,limit)) or not 1<=elapsed<limit<=16 or position<0:
        raise ValueError('invalid remaining physical span')
    out={};diagnostic=[]
    for z,ls in inventory.items():
        updated=list(ls)
        if not ls:
            out[z]=ls;continue
        n=len(ls)
        slot_ids=[(k+5*position+3*z)%n for k in range(elapsed,limit)]
        counts=Counter(slot_ids);groups={}
        for i in dict.fromkeys(slot_ids):
            # Weight equality exact, not a rescaling. No per-role count change.
            groups.setdefault((counts[i],float(ls[i].weight)),[]).append(i)
        for (freq,weight),slots in groups.items():
            qualified=[i for i in slots if _route_key(z,ls[i]) in evidence and evidence[_route_key(z,ls[i])]['dose']>0]
            vals=[evidence[_route_key(z,ls[i])] for i in qualified]
            # Require first-wave observed direct deliveries and a real final
            # local source event for at least one of the eligible roles.
            if len(qualified)<2 or not any(e['mass']>0 for e in vals):
                diagnostic.append(dict(zone=z,slots=slots,qualified=len(qualified),frequency=freq,weight=weight,used=False,reason='missing distinct local evidence/event'))
                continue
            def rate(i):
                e=evidence[_route_key(z,ls[i])]
                return e['mass']/e['dose'],e['branch']/e['dose']
            ranked=sorted(qualified,key=rate)
            lo,hi=rate(ranked[0]),rate(ranked[-1])
            # This is no native utility model. Do not select on exact ties or
            # branch-only noise when normalized delivered event mass is equal.
            if abs(hi[0]-lo[0])<=1e-8:
                diagnostic.append(dict(zone=z,slots=slots,qualified=len(qualified),frequency=freq,weight=weight,used=False,reason='tied grounded mass/dose'))
                continue
            if sham:ranked=list(reversed(ranked))
            # Slot order is prospective physical time, not dict order.
            for i,j in zip(qualified,ranked,strict=True):updated[i]=ls[j]
            diagnostic.append(dict(zone=z,slots=qualified,qualified=len(qualified),frequency=freq,weight=weight,used=True,
                previous=[ls[i].kind for i in qualified],chosen=[ls[j].kind for j in ranked],
                event_mass_per_dose=[rate(j)[0] for j in ranked],branch_norm_per_dose=[rate(j)[1] for j in ranked]))
        if Counter(id(ls[i]) for i in slot_ids)!=Counter(id(updated[i]) for i in slot_ids):
            raise ValueError('planned role occurrence counts changed')
        out[z]=tuple(updated)
    return out,tuple(diagnostic)


def reorder_canonical(inventory,prefix,*,limit,sham=False):
    """Static role-path diagnostic, not utility: continue from real last role.
    
    Eligible lanes remain exact; exchanges are restricted to equal original
    weights and upcoming slot multiplicities. This control is not learned
    and cannot be called a semantic gate, even if it changes native scores.
    """
    roles=('object','relation','context')
    elapsed=prefix.boundary-prefix.start
    if type(limit) is not int or not 1<=elapsed<limit<=16:raise ValueError('invalid remaining canonical span')
    out={};diag=[]
    for z,ls in inventory.items():
        updated=list(ls)
        seen=[d for d in prefix.deliveries if d.zone==z and d.requested_dose>0 and d.kind in roles]
        if not ls or not seen:
            out[z]=ls;continue
        origin=roles.index(seen[-1].kind);n=len(ls)
        slot_ids=[(k+5*prefix.position+3*z)%n for k in range(elapsed,limit)]
        counts=Counter(slot_ids);groups={}
        for i in dict.fromkeys(slot_ids):
            groups.setdefault((counts[i],float(ls[i].weight)),[]).append(i)
        for (freq,weight),slots in groups.items():
            qualified=[i for i in slots if ls[i].kind in roles]
            if len(qualified)<2:continue
            def rank(i):return (roles.index(ls[i].kind)-(origin+1))%len(roles)
            ordered=sorted(qualified,key=rank,reverse=sham)
            for i,j in zip(qualified,ordered,strict=True):updated[i]=ls[j]
            diag.append(dict(zone=z,slots=qualified,qualified=len(qualified),frequency=freq,weight=weight,
                             used=True,reason='fixed role-continuation path only',origin=roles[origin],
                             previous=[ls[i].kind for i in qualified],chosen=[ls[j].kind for j in ordered]))
        if Counter(id(ls[i]) for i in slot_ids)!=Counter(id(updated[i]) for i in slot_ids):
            raise ValueError('canonical planned role occurrence changed')
        out[z]=tuple(updated)
    return out,tuple(diag)


class CausalRoleProtocol(RoleProtocol):
    def __init__(self,*args,arm,**kw):
        if arm not in ('observe','structured','order_sham',*OPTIONAL_ARMS):raise ValueError('invalid causal arm')
        super().__init__(*args,**kw);self.arm=arm;self.decisions=[]
    def schedule(self,f,inventory,prefix,mode,limit):
        # Base callback and lease/source/plan guard. Always observe first.
        unchanged=super().schedule(f,inventory,prefix,'observe',limit)
        observed=physical_evidence(prefix,[r for r in f.win.local_rows if r['tick']<=prefix.boundary])
        if self.arm=='observe':
            out,groups=unchanged,()
        elif self.arm in OPTIONAL_ARMS:
            out,groups=reorder_canonical(inventory,prefix,limit=limit,sham=self.arm=='canonical_sham')
        else:
            out,groups=reorder_budgeted(inventory,observed,elapsed=prefix.boundary-prefix.start,position=prefix.position,limit=limit,sham=self.arm=='order_sham')
        self.decisions.append(dict(position=prefix.position,boundary=prefix.boundary,arm=self.arm,
            actual_first_delivery_roles=len(observed),qualified_groups=sum(int(g['used']) for g in groups),
            changed_schedule=any(tuple(map(id,out[z]))!=tuple(map(id,ls)) for z,ls in inventory.items()),groups=groups,
            native_utility_qualified=False))
        return out


@dataclass(frozen=True)
class LocalInput:
    tick:int
    zone:int
    basal:Bits
    apical:Bits


@contextmanager
def observe_inputs(owner,rows):
    """Capture actual arguments to native column.step, never reconstruct."""
    with ExitStack() as stack:
        for z,col in enumerate(owner.moe_cortex.columns):
            old=col.step
            def step(*args,_old=old,_z=z,**kwargs):
                w=port._WINDOW.get()
                live=isinstance(w,RoleWindow) and w.session.owner is owner
                if live:
                    x=args[0] if args else kwargs['x_ff']
                    y=args[1] if len(args)>1 else kwargs['x_fb']
                    tick=int(owner.moe_cortex.global_clock_tick)
                    a,b=bits(x),bits(y)
                out=_old(*args,**kwargs)
                if live:rows.append(LocalInput(tick,_z,a,b))
                return out
            stack.enter_context(local_method(col,'step',step))
        yield


@contextmanager
def causal_session(owner,bank,view,lease,input_source,*,arm,boundary=4,limit=8,budget=2,prefix_observer=None):
    """One RACR scope, one native projection per physical token Window.

    Upstream RACR's existing record_dendrites=True captures actual 7 branch
    post-step states. This adapter additionally captures real x_ff/x_fb args.
    No raw mutable Session leaves this scope, no learning/decoder hook.
    """
    if arm not in (*ARMS,*OPTIONAL_ARMS):raise ValueError('unknown arm')
    h=view.validate(lease,owner=owner,bank=bank)
    if input_source.layout!=h.layout or input_source.fingerprint!=h.fingerprint:raise ValueError('immutable typed input/lease mismatch')
    protocol=None;data={};inputs=[];records=[]
    before=bank.fingerprint()
    # stock is explicit observation-only RACR: same lease/ZAP/plan but no
    # positive HKB injection, not a matched-dose causal arm.
    with role_session(owner,bank,view=view,lease=lease,mode='observe' if arm=='stock' else 'CB',
                      budget=budget,record_dendrites=True) as windows:
        if arm not in ('stock','clock'):
            protocol=CausalRoleProtocol(owner,bank,view,lease,input_source,arm=arm,prefix_observer=prefix_observer)
        cm=nullcontext() if protocol is None else observe_window(owner,'observe',records,boundary=boundary,limit=limit,protocol=protocol)
        with observe_inputs(owner,inputs),cm:
            yield data
    view.validate(lease,owner=owner,bank=bank)
    if bank.fingerprint()!=before:raise ValueError('native read changed authoritative bank')
    if protocol is not None and (len(protocol.records)!=len(windows) or len(protocol.decisions)!=len(windows)):
        raise ValueError('not exactly one original Window.finish per capture')
    data.update(windows=tuple(windows),inputs=tuple(inputs),records=() if protocol is None else tuple(protocol.records),
                decisions=() if protocol is None else tuple(protocol.decisions))
