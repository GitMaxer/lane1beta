"""Experimental in-call structural count repair over verified current HKB views.

No persistent store, no caller-supplied prior certificate, no old witness or
row authority. Every step independently binds exact requested current direct
view and replays all current closed slots (including empty), then independent
actual sorted optimum/witness audit. Prior only certified structural counts
and summaries; current result uses exclusively current observation IDs.
"""
from dataclasses import dataclass,replace
from typing import Any
from .extraction import GraphRequest,GraphView,ExtractionBudget,verify_current_view
from .hkb_direct import HKBReadBinding,_binding_current
from .large_cardinality_admission import _request_match
from .large_cardinality_topology import large_cardinality_witness,MAX_LOCAL_ROWS
from .cardinality_topology import (CardinalityResult,CardinalityAudit,cardinality_compatibility_witness,_audit,ENTRY)
from .grouped_fact_masks import _Meter,_Budget,_Refuse,_pin
from .proposition_diversity import CONTRACT

MAX_STEPS=16
MODES=('full_large','full_legacy','count_rebuild','count_delta')

@dataclass(frozen=True)
class CardinalityRevisionInput:
    world:Any
    request:GraphRequest
    view:GraphView
    verification_budget:ExtractionBudget
    total_budget:int

@dataclass(frozen=True)
class CardinalityRevisionResult:
    mode:str
    status:str
    reason:str
    owner:str
    generation:str
    scope:str
    scope_version:str
    result:CardinalityResult|None
    request_work:int
    budget:int
    verification_work:int=0
    preparation_work:int=0
    solver_work:int=0
    audit_work:int=0
    previous_certified:bool=False
    unchanged_groups:int=0
    changed_groups:int=0
    winner_reused:bool=False
    @property
    def work(self):return self.request_work+self.verification_work+self.preparation_work+self.solver_work+self.audit_work
    @property
    def ok(self):return self.status=='verified' and self.result is not None and self.result.independently_optimal
    @property
    def witness(self):return self.result.witness if self.ok else ()
    @property
    def cardinality(self):return self.result.cardinality if self.ok else None

@dataclass
class _Summary:
    props:dict
    singles:dict
    bundles:dict
    slots:dict
    slot_best:dict


def _groups(world,view,owner,m):
    _pin(world,owner,view.generation,view.context,view.scope_version,m)
    groups={};roles={}
    for e in view.edges:
        m.pay(6);role=roles.get(e.predicate)
        if role is None:m.pay(4);role=world.schema.get(e.predicate);roles[e.predicate]=role
        m.need(role is not None and role.functional==e.functional and e.context==view.context and e.version==view.generation and e.scope_version==view.scope_version and e.polarity==1 and e.status=='observation','current_edge_pin')
        m.pay(5);k=(e.source,(e.subject,e.predicate,e.object),e.functional,role.domain,role.target)
        groups.setdefault(k,[]).append(e.id)
    m.pay(1+2*len(groups));counts={k:len(ids) for k,ids in groups.items()}
    return groups,counts


def _add(table,k,delta,m):
    m.pay(3);new=table.get(k,0)+delta;m.need(new>=0,'negative_summary_count')
    if new:table[k]=new
    else:table.pop(k,None)


def _change(s,k,delta,touched,m):
    m.pay(4);src,prop,functional,_,_=k;a,p,b=prop
    _add(s.props,prop,delta,m)
    if a!=b:_add(s.bundles,(src,a,b),delta,m)
    if functional:
        m.pay(3);slot=(src,a,p);values=s.slots.setdefault(slot,{})
        _add(values,prop,delta,m);touched.setdefault(slot,None)
    else:_add(s.singles,(src,a),delta,m)


def _settle(s,touched,m):
    # Recompute only affected functional slot maxima, same lex tie as legacy.
    for slot in touched:
        m.pay(4);values=s.slots[slot];old=s.slot_best.get(slot);oldc=old[1] if old else 0
        prop=None;best=0
        for k,c in values.items():
            m.pay(3)
            if c>best or (c==best and (prop is None or k<prop)):prop,best=k,c
        _add(s.singles,slot[:2],best-oldc,m)
        if best:s.slot_best[slot]=(prop,best)
        else:s.slot_best.pop(slot,None);s.slots.pop(slot,None)


def _rebuild(counts,m):
    m.pay(5);s=_Summary({},{},{},{},{});touched={}
    for k,c in counts.items():m.pay(1);_change(s,k,c,touched,m)
    _settle(s,touched,m);return s


def _repair(s,old,counts,m):
    touched={};unchanged=changed=0
    # Old/new keys contain every classifier-relevant normalized field,
    # including source, functional flag and role domain/target. Counts only.
    for k,c in old.items():
        m.pay(3);new=counts.get(k,0)
        if new==c:unchanged+=1
        else:changed+=1;_change(s,k,new-c,touched,m)
    for k,c in counts.items():
        m.pay(2)
        if k not in old:changed+=1;_change(s,k,c,touched,m)
    _settle(s,touched,m);return unchanged,changed


def _winner(s,m):
    best=0;key=None
    def consider(k,count):
        nonlocal best,key
        m.pay(3)
        if count>best or (count==best and count>0 and (key is None or k<key)):best,key=count,k
    for p,c in s.props.items():m.pay(1);consider((0,p),c)
    for (src,a),c in s.singles.items():m.pay(1);consider((1,src,a),c)
    out={};inc={};arcs=[]
    for (src,a,b),c in s.bundles.items():
        m.pay(3);v=s.singles.get((src,b))
        if v is not None:
            consider((2,src,a,b),c+v);m.pay(4);arcs.append((src,a,b));out.setdefault((src,a),{})[b]=None;inc.setdefault((src,b),{})[a]=None
    for src,a,b in arcs:
        m.pay(4)
        if a>=b:continue
        left=out.get((src,b),());right=inc.get((src,a),())
        if len(left)>len(right):left,right=right,left
        for c in left:
            m.pay(2)
            if c>a and c in right:consider((3,src,a,b,c),s.bundles[src,a,b]+s.bundles[src,b,c]+s.bundles[src,c,a])
    return key,best


def _witness(groups,s,key,best,m):
    ids=[]
    if key is not None:
        kind=key[0]
        for (src,prop,functional,_,_),values in groups.items():
            m.pay(4);a,p,b=prop;take=False
            def single(subject):
                if a!=subject:return False
                if not functional:return True
                m.pay(2);return s.slot_best[(src,a,p)][0]==prop
            if kind==0:take=prop==key[1]
            elif src==key[1]:
                if kind==1:take=single(key[2])
                elif kind==2:take=(a==key[2] and b==key[3]) or single(key[3])
                else:
                    _,_,u,v,w=key;take=(a,b) in ((u,v),(v,w),(w,u))
            if take:m.pay(len(values));ids.extend(values)
    m.pay(4+best*(3+max(1,best.bit_length())));m.need(len(ids)==best,'count_witness_mismatch')
    return tuple(sorted(ids))


def _new_count_read(world,view,vb,owner,cap,mode,prior):
    verified=prep=solve=audit=None;entry=0;unchanged=changed=0;reused=False;candidate=None
    gen=view.generation;scope=view.context;sv=view.scope_version
    def finish(status,reason,witness=(),count=None,upper=None):
        return CardinalityResult(owner,gen,scope,sv,mode,status,reason,witness,count,upper,verified,audit,
            entry+(prep.work if prep else 0),solve.work if solve else 0,cap)
    if cap<ENTRY:return finish('budget_exhausted','entry_budget'),None,0,0,False
    entry=ENTRY;verified=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,cap-entry)),owner=owner)
    if not verified.ok or not view.complete:return finish('refused','current_view:'+verified.reason),None,0,0,False
    remaining=cap-entry-verified.work_units;prep=_Meter(remaining,0)
    try:groups,counts=_groups(world,view,owner,prep)
    except _Budget:return finish('budget_exhausted','group_preparation_budget'),None,0,0,False
    except _Refuse as e:return finish('refused',str(e)),None,0,0,False
    remaining-=prep.work;solve=_Meter(remaining,0)
    try:
        if prior is not None and mode=='count_delta':
            old,s,oldwinner=prior
            # If one side has no groups there cannot be any reusable group
            # state; rebuild directly rather than walking a deleted inventory.
            # Both empty is the trivial exact unchanged normalized shape.
            solve.pay(2)
            if not old and not counts:winner=oldwinner;reused=True
            elif not old or not counts:
                changed=len(old)+len(counts);s=_rebuild(counts,solve);winner=_winner(s,solve)
            else:
                unchanged,changed=_repair(s,old,counts,solve)
                if changed==0:solve.pay(2);winner=oldwinner;reused=True
                else:winner=_winner(s,solve)
        else:s=_rebuild(counts,solve);winner=_winner(s,solve);changed=len(counts)
        key,best=winner;witness=_witness(groups,s,key,best,solve)
    except _Budget:return finish('budget_exhausted','count_topology_budget'),None,unchanged,changed,reused
    except _Refuse as e:return finish('refused',str(e)),None,unchanged,changed,reused
    remaining-=solve.work;am=_Meter(remaining,0)
    try:audit=_audit(world,view,owner,witness,best,am,False,True)
    except _Budget:audit=CardinalityAudit('budget_exhausted','audit_budget',am.work);return finish(audit.status,audit.reason),None,unchanged,changed,reused
    except _Refuse as e:audit=CardinalityAudit('refused',str(e),am.work);return finish(audit.status,audit.reason),None,unchanged,changed,reused
    result=finish('verified','current_cardinality_compatibility',witness,best,audit.exact_upper)
    # Only after independent exact current audit, and only local immutable
    # group keys/counts + summary/winner descriptor, not actual row IDs/view.
    if result.independently_optimal and mode=='count_delta':candidate=(counts,s,winner)
    return result,candidate,unchanged,changed,reused


def cardinality_revision_chain(steps:tuple,*,binding:HKBReadBinding,owner:str,max_local_rows:int,mode='count_delta',compatibility_contract=CONTRACT):
    """In-call bounded sequence over externally supplied actual revised views.

    Per-step budget excludes externally produced extraction cost; caller must
    include that cost in end-to-end comparisons. No previous result/certificate
    accepted. Same exact direct query shape, changed generation/scope pins
    externally supplied and independently reverified. All slot replay current.
    """
    if (type(steps) is not tuple or not 1<=len(steps)<=MAX_STEPS or type(owner) is not str or not owner or
            type(max_local_rows) is not int or not 1<=max_local_rows<=MAX_LOCAL_ROWS or mode not in MODES or compatibility_contract!=CONTRACT):raise ValueError('bounded direct revision chain')
    out=[];prior=None;anchor=None
    for step in steps:
        if type(step) is not CardinalityRevisionInput or type(step.total_budget) is not int or step.total_budget<0:raise ValueError('revision input')
        q=step.request;view=step.view;world=step.world;vb=step.verification_budget;cap=step.total_budget;request_work=0
        gen=getattr(q,'generation','');scope=getattr(q,'context','');sv=getattr(q,'expected_scope_version','');had=prior is not None
        def finish(status,reason,result=None,u=0,c=0,reused=False,charged=None):
            accounting=charged if charged is not None else result
            debit=(accounting.verification_work,accounting.preparation_work,accounting.solver_work,accounting.audit_work) if accounting is not None else (0,0,0,0)
            return CardinalityRevisionResult(mode,status,reason,owner,gen,scope,sv,result,request_work,cap,*debit,had,u,c,reused)
        if (type(binding) is not HKBReadBinding or not _binding_current(binding) or type(world) is not binding.map_type):out.append(finish('refused','actual_binding'));prior=None;continue
        if (type(q) is not GraphRequest or type(vb) is not ExtractionBudget or q.owner!=owner or not q.subjects or q.cue or len(q.subjects)>8 or len(q.roles)>16 or
                type(sv) is not str or not sv or world.version!=gen or world.scope_versions.get(scope)!=sv):out.append(finish('refused','current_direct_request'));prior=None;continue
        match,reason,fee=_request_match(view,q,sv,cap);request_work=fee
        if not match:out.append(finish('refused',reason));prior=None;continue
        if not view.complete or type(view.edges) is not tuple or len(view.edges)>max_local_rows:
            out.append(finish('refused','incomplete_or_local_row_cap'));prior=None;continue
        sig=(q.owner,q.context,q.roles,q.subjects,q.depth,q.domain_dispatch);fee=8+len(q.roles)+len(q.subjects)
        if fee>cap-request_work:out.append(finish('budget_exhausted','revision_shape_budget'));prior=None;continue
        request_work+=fee
        if anchor is not None and sig!=anchor:out.append(finish('refused','foreign_revision_query'));prior=None;continue
        anchor=sig;remaining=cap-request_work
        if mode=='full_large':r=large_cardinality_witness(world,view,vb,owner=owner,total_budget=remaining,max_local_rows=max_local_rows,compatibility_contract=compatibility_contract);candidate=None;u=c=0;reused=False
        elif mode=='full_legacy':r=cardinality_compatibility_witness(world,view,vb,owner=owner,total_budget=remaining,compatibility_contract=compatibility_contract);candidate=None;u=c=0;reused=False
        else:r,candidate,u,c,reused=_new_count_read(world,view,vb,owner,remaining,mode,prior)
        if r.independently_optimal and _binding_current(binding) and world.version==gen and world.scope_versions.get(scope)==sv:
            out.append(finish('verified',r.reason,r,u,c,reused));prior=candidate
        else:
            # Preserve incurred ledger separately, suppress all failed/stale
            # result/view/audit authority (including a late snapshot change).
            reason='final_snapshot_changed' if r.independently_optimal else r.reason
            out.append(finish('refused_or_unresolved',reason,None,u,c,reused,charged=r));prior=None
        if out[-1].work>cap:raise AssertionError('revision work exceeds cap')
    return tuple(out)
