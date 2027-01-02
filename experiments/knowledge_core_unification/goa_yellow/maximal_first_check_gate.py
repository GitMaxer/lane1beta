"""Exact first-check feasibility guard for bounded maximal topology audit.

Pause mandatory production after first candidate. No extra candidate grouping.
If remaining before selector < exact mask compilation+first mask check,
compiled path cannot check any candidate at that stage. Choose lazy when
remaining after selector cannot fit compile+check, else compile directly.
This is a feasibility guarantee only, not global optimal routing.
"""
from dataclasses import dataclass,replace
try:
    from .maximal_topology import (_Ledger,_canonical,_candidates,_materialize,_maximal,_audit_rows,
                                   MaximalTopologyResult,ENTRY,MAX_OUTPUT,MAX_VERTICES,CONTRACT)
    from .maximal_lazy_audit import _maximal_lazy,compilation_charge,compiled_check_charge
    from .proposition_diversity import _P,_actual_entries
    from .grouped_fact_masks import _Budget,_Refuse,_pin
except ImportError:
    from maximal_topology import (_Ledger,_canonical,_candidates,_materialize,_maximal,_audit_rows,
                                  MaximalTopologyResult,ENTRY,MAX_OUTPUT,MAX_VERTICES,CONTRACT)
    from maximal_lazy_audit import _maximal_lazy,compilation_charge,compiled_check_charge
    from proposition_diversity import _P,_actual_entries
    from grouped_fact_masks import _Budget,_Refuse,_pin

@dataclass(frozen=True)
class GuardedMaximalResult:
    enumeration: MaximalTopologyResult
    route: str
    gate_reason: str
    remaining_before: int|None
    remaining_after: int|None
    compilation_charge: int|None
    first_check_charge: int|None
    selector_work: int
    @property
    def work(self):return self.enumeration.work
    @property
    def witnesses(self):return self.enumeration.witnesses
    @property
    def complete(self):return self.enumeration.complete
    @property
    def locally_verified(self):return self.enumeration.locally_verified
    @property
    def status(self):return self.enumeration.status


def guarded_maximal_compatibility_witnesses(world,view,verification_budget,*,owner:str,total_budget:int,output_limit:int=MAX_OUTPUT,compatibility_contract=CONTRACT)->GuardedMaximalResult:
    if compatibility_contract!=CONTRACT:raise ValueError('unsupported compatibility contract')
    from .extraction import verify_current_view
    return _guarded_witnesses(world,view,verification_budget,owner,total_budget,output_limit,verify_current_view)


def _guarded_witnesses(world,view,vb,owner,total_budget,limit,verify_current_view):
    if type(total_budget) is not int or total_budget<0 or type(limit) is not int or not 1<=limit<=MAX_OUTPUT:raise ValueError('budget or output limit')
    verified=None;ledger=None;entry=0;produced=audited=0;pc=ac=False;ready=False
    route='none';reason='gate_not_reached';r0=r1=I=C=None;selector_work=0
    masks=[];witnesses=[];accepted=set();gen=getattr(view,'generation','');scope=getattr(view,'context','');sv=getattr(view,'scope_version','')
    def finish(status,why,refuse=False):
        if ledger is not None and ready and not refuse:
            ledger.budget+=8
            try:_pin(world,owner,gen,scope,sv,ledger.channel('final_pin'))
            except _Refuse as e:status='refused';why=str(e);refuse=True
        charges=(('entry',entry),)+tuple(sorted(ledger.charges.items())) if ledger is not None else (('entry',entry),)
        r=MaximalTopologyResult(owner,gen,scope,sv,'hash_topology',status,why,() if refuse else tuple(witnesses),pc and not refuse,ac and not refuse,
                               ready and not refuse,produced,audited,verified,charges,total_budget,limit)
        return GuardedMaximalResult(r,route,reason,r0,r1,I,C,selector_work)
    if total_budget<ENTRY:return finish('budget_exhausted','entry_budget')
    entry=ENTRY;verified=verify_current_view(world,view,replace(vb,max_work_units=min(vb.max_work_units,total_budget-entry)),owner=owner)
    if not verified.ok or not view.complete or len(view.edges)>MAX_VERTICES:return finish('refused','current_view:'+verified.reason,True)
    remaining=total_budget-entry-verified.work_units
    if remaining<8:return finish('budget_exhausted','final_pin_reserve')
    ledger=_Ledger(remaining-8,len(view.edges));prep=ledger.channel('preparation');auditprep=ledger.channel('audit_preparation')
    try:
        _pin(world,owner,gen,scope,sv,prep);entries=[];role_cache={}
        for e in view.edges:
            prep.pay(6);role=role_cache.get(e.predicate)
            if role is None:prep.pay(4);role=world.schema.get(e.predicate);role_cache[e.predicate]=role
            prep.need(role is not None and role.functional==e.functional and e.context==scope and e.version==gen and e.scope_version==sv and e.polarity==1 and e.status=='observation','current_edge_pin')
            entries.append(_P(e.id,e.source,(e.subject,e.predicate,e.object),e.functional,role.domain,role.target))
        es,ids=_canonical(entries,prep)
        _pin(world,owner,gen,scope,sv,auditprep);actual,_=_actual_entries(world,view,auditprep);actual,aids=_canonical(actual,auditprep)
        auditprep.pay(2+len(ids));auditprep.need(ids==aids,'current_id_alignment')
        _pin(world,owner,gen,scope,sv,auditprep);ready=True
    except _Budget:return finish('budget_exhausted','preparation_or_audit_budget')
    except _Refuse as e:return finish('refused',str(e),True)
    prod=ledger.channel('production');local=ledger.channel('local_audit');out=ledger.channel('output');select=ledger.channel('selector')
    try:
        generator=_candidates(es,prod,True);first=next(generator)
        prod.pay(2,1);produced=1
        r0=ledger.budget-ledger.used
        # Exact paid formula from visible authenticated functional flags and
        # already produced first candidate size. No second group inventory.
        select.pay(17+len(actual),1);nf=sum(e.functional for e in actual);k=first.bit_count()
        I=compilation_charge(len(actual),nf,ledger.words);C=compiled_check_charge(k,ledger.words);selector_work=select.work
        r1=ledger.budget-ledger.used;rows=None
        if r1<I+C:
            route='lazy';reason='proved_compiled_first_check_infeasible' if r0<I+C else 'selector_overhead_boundary'
        else:
            route='compiled';reason='compiled_first_check_affordable'
            before=auditprep.work;rows=_audit_rows(actual,auditprep)
            if auditprep.work-before!=I:raise AssertionError('compilation charge mismatch')
        def check(mask,m):
            return _maximal_lazy(mask,actual,m) if rows is None else _maximal(mask,rows,m)
        before=local.work;yes=check(first,local)
        if rows is not None and local.work-before!=C:raise AssertionError('first check charge mismatch')
        if yes:_materialize(first,ids,masks,witnesses,accepted,out)
        for mask in generator:
            prod.pay(2,1);produced+=1
            if mask in accepted:continue
            if not check(mask,local):continue
            if len(masks)>=limit:return finish('output_limit','next_distinct_maximal_exceeds_limit')
            _materialize(mask,ids,masks,witnesses,accepted,out)
        pc=True
    except _Budget:
        selector_work=select.work
        return finish('budget_exhausted','production_gate_or_local_audit_budget')
    except _Refuse as e:return finish('refused',str(e),True)
    auditgen=ledger.channel('audit_traversal');seen=set()
    try:
        for mask in _candidates(actual,auditgen,False):
            auditgen.pay(2,1);audited+=1
            if mask in seen:continue
            if not check(mask,auditgen):continue
            auditgen.pay(2,1);auditgen.need(mask in accepted,'independent_candidate_omission');seen.add(mask)
        auditgen.pay(2+len(seen)+len(accepted));auditgen.need(seen==accepted,'independent_candidate_extra')
        _pin(world,owner,gen,scope,sv,auditgen);ac=True
        return finish('complete','independent_exhaustive_candidate_set')
    except _Budget:return finish('audit_budget_exhausted','exhaustive_audit_budget')
    except _Refuse as e:return finish('refused',str(e),True)
