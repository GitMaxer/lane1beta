"""Explicit current local repair hypothesis/sensitivity, not source authority.

Caller may require observed typed values or all observations of a named
source group in explicitly listed current slots. There is no global scan by
source label. Functional conflicts retain one observed logical value with
all same-value actual rows; nonfunctional requirements are retention tests,
not exclusive selection. Empty/contradictory/unobserved hypotheses are
separate from conditional invariants. No HKB write/native authority.
"""
from dataclasses import dataclass,asdict,replace
from hashlib import sha256
from math import prod
import json
from .proofs import Query,Receipt,MAX_WORK
from .law_catalog import CatalogBudget
from .repair_reasoning import (RepairBudget,Choice,SlotEvidence,RepairAnalysis,_Repair,_Stop,_Refuse,
                               verify_repair_analysis,certified_repair_analysis)

MAX_TERMS=128

@dataclass(frozen=True,order=True)
class SlotRef:
    subject:str
    predicate:str

@dataclass(frozen=True)
class SourceRequirement:
    source:str
    slots:tuple[SlotRef,...]

@dataclass(frozen=True)
class PerspectiveHypothesis:
    pin:object
    choices:tuple[Choice,...]=()
    sources:tuple[SourceRequirement,...]=()

@dataclass(frozen=True)
class ConstraintEvidence:
    kind:str
    subject:str
    predicate:str
    requested_value:str|None
    source:str|None
    matches:tuple[tuple[str,tuple[Receipt,...]],...]
    status:str

@dataclass(frozen=True)
class HypothesisResolution:
    status:str
    reason:str
    fixed:tuple[Choice,...]
    explicit:tuple[tuple[str,str],...]
    slots:tuple[SlotEvidence,...]
    evidence:tuple[ConstraintEvidence,...]
    issues:tuple[str,...]
    admissible:bool

@dataclass(frozen=True)
class PerspectiveResult:
    status:str
    reason:str
    query:Query
    pin:object
    hypothesis:PerspectiveHypothesis
    resolution:HypothesisResolution|None
    analysis:RepairAnalysis|None
    work:int
    complete:bool
    admissible:bool
    unconditioned_evaluated:bool=False
    source_authority:bool=False
    hkb_support:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def certificate(self):return sha256(json.dumps(asdict(self),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

@dataclass(frozen=True)
class PerspectiveVerification:
    ok:bool
    reason:str
    work:int

@dataclass(frozen=True)
class CertifiedPerspective:
    status:str
    reason:str
    result:PerspectiveResult|None
    read_work:int
    verification_work:int
    work:int
    complete:bool
    admissible:bool
    source_authority:bool=False
    hkb_support:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class FilterControl:
    status:str
    reason:str
    resolution:HypothesisResolution|None
    unconditioned:RepairAnalysis|None
    invariant:tuple[str,...]
    alternatives:tuple[str,...]
    compatible_cases:int
    work:int
    complete:bool
    admissible:bool
    source_authority:bool=False
    hkb_support:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

def _name(x):return type(x) is str and 0<len(x)<=1024

class _Perspective(_Repair):
    def resolve_hypothesis(self,h):
        if type(h) is not PerspectiveHypothesis or h.pin!=self.pin or type(h.choices) is not tuple or type(h.sources) is not tuple or not (h.choices or h.sources):raise _Refuse('explicit_current_hypothesis_required')
        if len(h.choices)+len(h.sources)>MAX_TERMS:raise _Stop('hypothesis_term_limit')
        terms=[];keys=set()
        for c in h.choices:
            self.state()
            if type(c) is not Choice or not all(_name(x) for x in (c.subject,c.predicate,c.object)):raise _Refuse('typed_hypothesis_shape')
            role=self.world.schema.get(c.predicate)
            if role is None or self.world.entities.get(c.subject)!=role.domain or self.world.entities.get(c.object)!=role.target:raise _Refuse('typed_hypothesis_type')
            key=c.subject,c.predicate;keys.add(key);terms.append(('typed',key,c.object,None))
        for s in h.sources:
            self.state()
            if type(s) is not SourceRequirement or not _name(s.source) or type(s.slots) is not tuple or not s.slots:raise _Refuse('explicit_source_slots_required')
            if len(s.slots)>MAX_TERMS-len(terms):raise _Stop('hypothesis_term_limit')
            for k in s.slots:
                self.state()
                if type(k) is not SlotRef or not _name(k.subject) or not _name(k.predicate):raise _Refuse('source_slot_shape')
                role=self.world.schema.get(k.predicate)
                if role is None or self.world.entities.get(k.subject)!=role.domain:raise _Refuse('source_slot_type')
                key=k.subject,k.predicate;keys.add(key);terms.append(('source',key,None,s.source))
        if len(keys)>self.b.max_slots:raise _Stop('explicit_slot_limit')
        self.charge(len(keys)*(1+len(keys).bit_length()));explicit=tuple(sorted(keys))
        # Close every explicitly scoped actual slot even if an earlier term is
        # contradictory; insufficient budget yields no vacuous conclusion.
        for key in explicit:self.slot(key)
        evidence=[];issues=[];required={};fixed=[]
        for kind,key,value,src in terms:
            self.state();s=self.slots[key];matches=[]
            if kind=='typed':
                self.charge(len(s.groups));matches=[(v,rs) for v,rs in s.groups if v==value]
                status='matched' if matches else 'unobserved_value'
            else:
                for v,rs in s.groups:
                    self.charge(1+len(rs));group=tuple(r for r in rs if r.source==src)
                    if group:matches.append((v,group))
                status='unobserved_source' if not matches else 'contradictory_source' if s.functional and len(matches)>1 else 'matched'
            if status=='matched' and s.functional:
                v=matches[0][0]
                if key in required and required[key]!=v:status='incompatible_requirements'
                else:required[key]=v
            if status!='matched':issues.append(status)
            self.charge(len(matches)+sum(len(rs) for _,rs in matches));evidence.append(ConstraintEvidence(kind,*key,value,src,tuple(matches),status))
        for k,v in sorted(required.items()):
            self.charge()
            if self.slots[k].conflict:fixed.append(Choice(*k,v))
        if 'contradictory_source' in issues:status='contradictory_source';reason='source_group_observes_multiple_functional_values_in_explicit_slot'
        elif 'incompatible_requirements' in issues:status='empty_hypothesis';reason='incompatible_current_functional_slot_requirements'
        elif 'unobserved_source' in issues:status='unobserved_source';reason='no_current_source_row_in_explicit_slot'
        elif 'unobserved_value' in issues:status='unobserved_value';reason='required_value_not_currently_observed'
        else:status='admissible';reason='explicit_current_observed_requirements_only'
        return HypothesisResolution(status,reason,tuple(fixed) if not issues else (),explicit,tuple(self.slots[k] for k in explicit),tuple(evidence),tuple(issues),not issues)
    def run_perspective(self,h):
        resolution=None;analysis=None;complete=False;admissible=False
        try:
            self.preflight();resolution=self.resolve_hypothesis(h)
            if not resolution.admissible:
                status=resolution.status;reason=resolution.reason;complete=True
            else:
                admissible=True;fixed={(c.subject,c.predicate):c.object for c in resolution.fixed};self.enumerate(dict(fixed))
                self.charge(len(self.conflicts));total=prod(len(vs) for k,vs in self.conflicts.items() if k not in fixed);covered=0;union=set();inter=None;bad=False;weighted=[]
                for c in self.cases:
                    self.state(len(self.conflicts)+len(c.choices)+len(c.values)+1);keys={(x.subject,x.predicate) for x in c.choices};mult=prod(len(vs) for k,vs in self.conflicts.items() if k not in keys);covered+=mult;weighted.append(replace(c,multiplicity=mult));vals={v for v,_ in c.values}
                    for v in vals:
                        if v not in union and len(union)>=self.b.max_values:raise _Stop('union_value_limit')
                        union.add(v)
                    inter=vals.copy() if inter is None else inter&vals;bad|=c.status=='derived_conflict'
                if covered!=total or not weighted:raise _Refuse('conditioned_repair_coverage_mismatch')
                invariant=tuple(sorted(inter or ())) if not bad else ();alternatives=tuple(sorted(union-set(invariant)))
                self.charge(len(self.slots)*(1+len(self.slots).bit_length())+len(self.nodes)+len(weighted)+len(union)*(1+len(union).bit_length()))
                status='repair_conflict_hypothesis' if bad else 'invariant_conditional' if invariant else 'alternatives' if alternatives else 'unknown';reason='complete_repairs_under_explicit_hypothesis_only'
                analysis=RepairAnalysis(status,reason,self.q,self.pin,self.selection,tuple(self.slots[k] for k in sorted(self.slots)),tuple(self.nodes),tuple(weighted),invariant,alternatives,total,covered,self.work,self.rows,self.states,self.attempts,self.cross_hits,self.cache_entries,self.cache_items,True,self.shared,self.indexed,resolution.fixed,resolution.explicit);complete=True
        except _Stop as e:status='hypothesis';reason=str(e);analysis=None;complete=False;admissible=False
        except (_Refuse,ValueError,TypeError,KeyError,AttributeError,RecursionError) as e:status='refused';reason=str(e);analysis=None;complete=False;admissible=False
        return PerspectiveResult(status,reason,self.q,self.pin,h,resolution if complete else None,analysis,self.work,complete,admissible)

def analyze_perspective(binding,world,pin,query,laws,hypothesis,*,budget=RepairBudget(),catalog_budget=CatalogBudget(),shared=True,indexed=True):
    if type(shared) is not bool or type(indexed) is not bool or indexed and not shared:raise ValueError('invalid cache mode')
    return _Perspective(binding,world,pin,query,laws,budget,catalog_budget,shared,indexed).run_perspective(hypothesis)

def verify_perspective(binding,world,laws,result,*,pin,query,hypothesis,budget=RepairBudget(),catalog_budget=CatalogBudget()):
    """Independent current hypothesis resolution and complete partition proof."""
    e=_Perspective(binding,world,pin,query,laws,budget,catalog_budget,False,False)
    try:
        if type(result) is not PerspectiveResult or not result.complete or result.pin!=pin or result.query!=query or result.hypothesis!=hypothesis or result.unconditioned_evaluated or result.source_authority or result.hkb_support or result.execution_permitted or result.write_permitted:raise _Refuse('invalid_perspective_result')
        e.preflight();res=e.resolve_hypothesis(hypothesis)
        if res!=result.resolution or res.admissible!=result.admissible:raise _Refuse('current_hypothesis_resolution_mismatch')
        if not res.admissible:
            if result.analysis is not None or result.status!=res.status:raise _Refuse('vacuous_or_empty_invariance')
            return PerspectiveVerification(True,'current_no_admissible_hypothesis',e.work)
        if result.analysis is None or result.status!=result.analysis.status:raise _Refuse('missing_conditioned_analysis')
        v=verify_repair_analysis(binding,world,laws,result.analysis,pin=pin,query=query,budget=replace(budget,max_work_units=budget.max_work_units-e.work),catalog_budget=catalog_budget,completeness_mode='partition',_expected_fixed=res.fixed,_expected_explicit=res.explicit);e.charge(v.work)
        if not v.ok:raise _Refuse(v.reason)
        return PerspectiveVerification(True,'current_exact_hypothesis_and_conditioned_partition',e.work)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as e2:return PerspectiveVerification(False,str(e2),e.work)

def certified_perspective(binding,world,pin,query,laws,hypothesis,*,total_work_units,budget=RepairBudget(),catalog_budget=CatalogBudget(),shared=True,indexed=True):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('invalid total work cap')
    r=analyze_perspective(binding,world,pin,query,laws,hypothesis,budget=replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget=catalog_budget,shared=shared,indexed=indexed)
    if not r.complete:return CertifiedPerspective(r.status,r.reason,None,r.work,0,r.work,False,False)
    v=verify_perspective(binding,world,laws,r,pin=pin,query=query,hypothesis=hypothesis,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget)
    if not v.ok:return CertifiedPerspective('hypothesis',v.reason,None,r.work,v.work,r.work+v.work,False,False)
    return CertifiedPerspective(r.status,v.reason,r,r.work,v.work,r.work+v.work,True,r.admissible)

def certified_filter_control(binding,world,pin,query,laws,hypothesis,*,total_work_units,budget=RepairBudget(),catalog_budget=CatalogBudget()):
    """Strong actual independently certified full enumeration then filter.

    This is sensitivity control, not a cheap conditioned engine. A cylinder
    without an explicitly constrained conflict key remains compatible: that
    key was irrelevant to its query result. External explicit slots were
    still independently read and resolved before full analysis.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('invalid total work cap')
    e=_Perspective(binding,world,pin,query,laws,replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget,False,False)
    try:
        e.preflight();res=e.resolve_hypothesis(hypothesis)
        if not res.admissible:return FilterControl(res.status,res.reason,res,None,(),(),0,e.work,True,False)
        full=certified_repair_analysis(binding,world,pin,query,laws,total_work_units=total_work_units-e.work,budget=budget,catalog_budget=catalog_budget,shared=True,indexed=True,completeness_mode='partition')
        # Full phase is metered under remaining *total* cap; filtering is
        # charged separately without pretending it fits the read phase cap.
        used=e.work+full.work
        if not full.complete:return FilterControl('hypothesis',full.reason,res,None,(),(),0,used,False,False)
        m=full.result;fixed={(c.subject,c.predicate):c.object for c in res.fixed};union=set();inter=None;bad=False;count=0
        def charge(n):
            nonlocal used
            if used+n>total_work_units:raise _Stop('filter_work_limit')
            used+=n
        for c in m.cases:
            charge(1+len(c.choices)+len(fixed));chosen={(x.subject,x.predicate):x.object for x in c.choices}
            if any(k in chosen and chosen[k]!=v for k,v in fixed.items()):continue
            count+=1;vals={v for v,_ in c.values};charge(len(vals));union.update(vals);inter=vals.copy() if inter is None else inter&vals;bad|=c.status=='derived_conflict'
        if not count:raise _Refuse('no_compatible_full_repair_cylinder')
        charge(len(union)*(1+len(union).bit_length()));inv=tuple(sorted(inter or ())) if not bad else ();alt=tuple(sorted(union-set(inv)));status='repair_conflict_hypothesis' if bad else 'invariant_conditional' if inv else 'alternatives' if alt else 'unknown'
        return FilterControl(status,'independently_certified_unconditioned_repairs_filtered_by_exact_hypothesis',res,m,inv,alt,count,used,True,True)
    except _Stop as ex:return FilterControl('hypothesis',str(ex),None,None,(),(),0,used if 'used' in locals() else e.work,False,False)
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return FilterControl('refused',str(ex),None,None,(),(),0,used if 'used' in locals() else e.work,False,False)
