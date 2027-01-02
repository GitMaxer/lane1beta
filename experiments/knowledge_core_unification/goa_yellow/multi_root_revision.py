"""Bounded external one-row revision impact and selective fresh qualification.

Only actual complete current HKB Maps and a caller-declared single observed
row insertion/removal/relabel. A full bounded external transition census is
paid once, not once per root. Every previous root's demand mask is captured
from an independently verified complete rooted closure, incl empty slots.
No old proof has authority after revision; unchanged candidates are rebound
and independently current-verified, affected roots cold-rederived. No writes.
"""
from dataclasses import dataclass,replace
from .proofs import MAX_WORK,Receipt
from .hkb_direct import HKBReadBinding,_binding_current
from .law_catalog import CatalogPin,CatalogBudget
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
from .multi_root_regular import (MultiRootRegularResult,MultiRootVerification,
    verify_multi_root_regular,certified_multi_root_regular_read,_bits,_queries)
from .regular_why_not import _Meter

@dataclass(frozen=True)
class ExternalRowChange:
    before:object|None
    after:object|None

@dataclass(frozen=True)
class ChangeAudit:
    ok:bool
    reason:str
    work:int
    slots:tuple[tuple[str,str,str],...]=()

@dataclass(frozen=True)
class MultiRootImpact:
    status:str
    reason:str
    possibly_changed:tuple[int,...]
    unchanged_logical:tuple[int,...]
    invalidated_fit:tuple[int,...]
    work:int
    prior_verification_work:int
    audit_work:int
    complete:bool
    generation_current_authority:bool=False
    predicted_gain:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class MultiRootRevision:
    status:str
    reason:str
    impact:MultiRootImpact|None
    unaffected:MultiRootRegularResult|None
    affected:MultiRootRegularResult|None
    work:int
    prior_work:int
    audit_work:int
    rebind_work:int
    current_verification_work:int
    affected_work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False


def audit_external_row_change(binding,old,new,change,*,total_work_units):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded transition audit required')
    m=_Meter(total_work_units)
    try:
        m.charge()
        if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(old) is not binding.map_type or type(new) is not binding.map_type or type(change) is not ExternalRowChange or old is new or old.version==new.version:raise _Refuse('actual_distinct_external_HKB_transition_required')
        fact_type=binding.read_fn.__globals__.get('Fact');role_type=binding.read_fn.__globals__.get('Role')
        before,after=change.before,change.after
        if before is None and after is None or any(x is not None and type(x) is not fact_type for x in (before,after)) or before is not None and after is not None and (before.key!=after.key or before==after):raise _Refuse('explicit_single_actual_row_change_required')
        key=(before if before is not None else after).key
        if old.records.get(key)!=before or new.records.get(key)!=after or len(new.records)!=len(old.records)+int(after is not None)-int(before is not None) or len(old.entities)!=len(new.entities) or len(old.roles)!=len(new.roles):raise _Refuse('incorrect_single_row_change_shape')
        m.charge(len(old.entities)+2*len(old.roles))
        if any(type(r) is not role_type for r in (*old.roles,*new.roles)) or old.entities!=new.entities or old.roles!=new.roles:raise _Refuse('schema_or_entity_changed')
        # Full exact canonical contents and index consistency. Scan once for
        # batch; actual public U16 Map has no authenticated delta log. Charge
        # both Map records and index membership, no global graph persisted.
        for world in (old,new):
            m.charge(len(world.records)+len(world.index));count=0
            for slot,rows in world.index.items():
                if type(rows) is not tuple:raise _Refuse('noncanonical_index')
                m.charge(len(rows));previous=None
                for row in rows:
                    if type(row) is not fact_type or (row.scope,row.subject,row.role)!=slot or world.records.get(row.key) is not row or previous is not None and row.key<=previous:raise _Refuse('noncanonical_actual_row_or_index')
                    previous=row.key;count+=1
            if count!=len(world.records):raise _Refuse('incomplete_actual_index')
            for k,f in world.records.items():
                if type(f) is not fact_type or k!=f.key:raise _Refuse('noncanonical_actual_record')
        m.charge(len(old.records))
        if any(k!=key and new.records.get(k)!=f for k,f in old.records.items()):raise _Refuse('other_content_changed')
        slots=tuple(sorted({(f.scope,f.subject,f.role) for f in (before,after) if f is not None}))
        m.charge(len(slots));return ChangeAudit(True,'exact_single_external_observed_row_canonical_transition',m.work,slots)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return ChangeAudit(False,str(ex),m.work)


def multi_root_revision_impact(binding,old,new,oldpin,newpin,queries,laws,prior,change,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """Independent old complete demand, exact actual transition and fit gate.

    Removal: outside prior demand cannot remove a grounded path; addition:
    first newly enabled divergence would require a prior demanded slot. A
    relabel is both, including source-only receipt-changing modifications.
    Changed demanded root is only possibly logically changed, not a gain.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded revision work required')
    m=_Meter(total_work_units);vw=aw=0
    def out(status,reason,p=(),u=(),f=(),complete=False):return MultiRootImpact(status,reason,p,u,f,m.work+vw+aw,vw,aw,complete)
    try:
        m.charge();_queries(queries)
        if type(oldpin) is not CatalogPin or type(newpin) is not CatalogPin or oldpin.owner!=newpin.owner or oldpin.context!=newpin.context or oldpin.catalog_digest!=newpin.catalog_digest or oldpin.law_count!=newpin.law_count or oldpin.source_sha256!=newpin.source_sha256 or type(prior) is not MultiRootRegularResult:raise _Refuse('same_owner_scope_catalog_required')
        a=audit_external_row_change(binding,old,new,change,total_work_units=total_work_units-m.work);aw=a.work;m.cap=total_work_units-aw
        if not a.ok:return out('refused',a.reason)
        if newpin.generation!=new.version or newpin.scope_version!=new.scope_versions.get(newpin.context,''):raise _Refuse('stale_new_pin')
        v=verify_multi_root_regular(binding,old,laws,prior,pin=oldpin,queries=queries,budget=replace(budget,max_work_units=min(total_work_units-m.work-aw,budget.max_work_units)),catalog_budget=catalog_budget,capture_demand_masks=True);vw=v.work;m.cap=total_work_units-aw-vw
        if not v.ok or v.demand_masks is None:return out('refused','old_complete_current_demand_unverified:'+v.reason)
        by={p.key for p in prior.productions};m.charge(len(by)+len(laws));fits=set()
        for law in laws:
            if law.key in by:m.charge(len(law.fit_versions));fits.update(s for s,_ in law.fit_versions if new.scope_versions.get(s)!=_)
        m.charge(len(fits)+len(queries))
        if fits:return out('fit_invalidated','current_relevant_fit_changed',f=tuple(range(len(queries))),complete=True)
        changed={(a,b) for s,a,b in a.slots if s==newpin.context};m.charge(len(changed)+len(v.demand_masks));bits=0
        for a,b,mask in v.demand_masks:
            if (a,b) in changed:bits|=mask
        p=tuple(_bits(bits));u=tuple(_bits(((1<<len(queries))-1)^bits));m.charge(len(p)+len(u));return out('qualified_actual_revision_bound','exact_old_demand_and_single_external_change',p,u,complete=True)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return out('refused',str(ex))


def _project_rebind(prior,newpin,indices,m):
    """Structural candidate only, remap roots and current receipt tokens;
    independent current verifier must check every demanded slot/transition.
    """
    m.charge(len(indices));old_to_new={k:i for i,k in enumerate(indices)};select=sum(1<<k for k in indices)
    def mask(old):
        m.charge();out=0
        for k in _bits(old&select):m.charge();out|=1<<old_to_new[k]
        return out
    def rs(values):m.charge(len(values));return tuple(Receipt(r.id,r.source,newpin.generation,newpin.scope_version) for r in values)
    def hop(h):m.charge();return replace(h,receipts=rs(h.receipts))
    def hops(hs):m.charge(len(hs));return tuple(hop(h) for h in hs)
    def guard(g):return None if g is None else hop(g)
    links=[];accepts=[];ai={};states=set();inc=0
    for g in prior.link_groups:
        b=mask(g.roots)
        if not b:continue
        l=g.link;m.charge();links.append(replace(g,roots=b,link=replace(l,hops=hops(l.hops),guard=guard(l.guard))));states.add(l.state);inc+=b.bit_count()
    for i,g in enumerate(prior.acceptance_groups):
        b=mask(g.roots)
        if not b:continue
        v=g.value;m.charge();ai[i]=len(accepts);accepts.append(replace(g,roots=b,value=replace(v,hops=hops(v.hops),guard=guard(v.guard),observed_receipts=rs(v.observed_receipts))))
    roots=[]
    for i in indices:
        r=prior.roots[i];m.charge(1+len(r.values));roots.append(replace(r,values=tuple(replace(v,acceptance=ai[v.acceptance]) for v in r.values)))
    return replace(prior,pin=newpin,queries=tuple(r.query for r in roots),roots=tuple(roots),link_groups=tuple(links),acceptance_groups=tuple(accepts),product_states=len(states),root_state_incidence=inc,reason='structural_candidate_requiring_fresh_current_verification')


def requalify_multi_root_revision(binding,old,new,oldpin,newpin,queries,laws,prior,change,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """All required fresh verification work charged; atomic full result only.

    Unaffected group and affected group are separately current complete
    certificates, not an asserted byte-identical combined proof. No fallback
    if current conflict or fit invalidation. All-old evidence inadmissible.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded revision work required')
    x=multi_root_revision_impact(binding,old,new,oldpin,newpin,queries,laws,prior,change,total_work_units=total_work_units,budget=budget,catalog_budget=catalog_budget)
    m=_Meter(total_work_units-x.work);vw=aw=0;unaffected=affected=None
    def out(status,reason,complete=False):return MultiRootRevision(status,reason,x,unaffected if complete else None,affected if complete else None,x.work+m.work+vw+aw,x.prior_verification_work,x.audit_work,m.work,vw,aw,complete)
    if not x.complete or x.invalidated_fit:return out('refused',x.reason)
    try:
        if x.unchanged_logical:
            candidate=_project_rebind(prior,newpin,x.unchanged_logical,m)
            v=verify_multi_root_regular(binding,new,laws,candidate,pin=newpin,queries=candidate.queries,budget=replace(budget,max_work_units=min(m.cap-m.work,budget.max_work_units)),catalog_budget=catalog_budget)
            vw=v.work;m.cap-=vw
            if not v.ok:return out('refused','current_unaffected_reverification:'+v.reason)
            unaffected=candidate
        if x.possibly_changed:
            m.charge(len(x.possibly_changed));qs=tuple(queries[i] for i in x.possibly_changed)
            a=certified_multi_root_regular_read(binding,new,newpin,qs,laws,method='packed',total_work_units=m.cap-m.work,budget=budget,catalog_budget=catalog_budget)
            aw=a.work;m.cap-=aw
            if not a.complete:return out('refused','current_affected_requalification:'+a.reason)
            affected=a.result
        return out('complete_current_selective_revision','independently_current_reverified_and_cold_rederived',True)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return out('refused',str(ex))
