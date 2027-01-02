"""Read-only finite panel consistency audit for actual U16 path-law discovery.

The public U16 Selection and LawRecord.path are NOT issuance credentials.
A caller can supply a Law, an unauthenticated Selection-shaped claim and
explicit complete fit-scope manifests. Independently validate the current
scope content digest (without iterating global Map.facts), panel eligibility,
source census and the original learner's exact all-traces-supported unbound
law check. Ranking shape is checked, numeric score/learner origin is not.
No learning, rule writes, global law authority, external source authenticity
or empirical support permission is asserted.
"""
from dataclasses import dataclass,asdict
from hashlib import sha256
from itertools import product
from math import isfinite
import json
from .proofs import MAX_WORK
from .hkb_direct import HKBReadBinding,_binding_current

@dataclass(frozen=True)
class FitPanel:
    scope:str
    names:tuple[str,...] # actual externally specified chart vocabulary
    fact_ids:tuple[str,...] # externally supplied complete scope census

@dataclass(frozen=True)
class FitManifest:
    training:FitPanel
    validation:FitPanel
    candidates:tuple[str,...]
    head:str
    guard:tuple[str,str]
    min_rows:int=8

@dataclass(frozen=True)
class FitBudget:
    max_work_units:int=100000
    max_scope_rows:int=32768
    max_names:int=8192
    max_candidates:int=32
    max_examples:int=16384
    max_slot_rows:int=4096
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):raise ValueError('invalid caps')
        if self.max_work_units>MAX_WORK or self.max_scope_rows>65536 or self.max_names>32768 or self.max_candidates>64 or self.max_examples>32768 or self.max_slot_rows>16384:raise ValueError('hard cap')

@dataclass(frozen=True)
class FitMetadata:
    status:str
    reason:str
    law_digest:str
    fit_versions:tuple[tuple[str,str],...]
    source_groups:tuple[str,...]
    current_fit:bool
    learner_origin_verified:bool=False
    empirical_law_authority:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class FitAudit:
    status:str
    reason:str
    law_digest:str
    generation:str
    fit_versions:tuple[tuple[str,str],...]
    current_fit:bool
    scope_census_verified:bool
    panel_eligibility_verified:bool
    finite_support_verified:bool
    ranking_shape_verified:bool
    training_examples:int
    validation_examples:int
    checked_training:int
    checked_validation:int
    trace_count:int
    scope_rows:int
    rows_exposed:int
    lookups:int
    source_groups:tuple[str,...]
    panel_digest:str
    evidence_digest:str
    work:int
    # Deliberately immutable false: this adapter is not a learner-attestation
    # gate or proof that a declared rule was ever issued by any external owner.
    learner_origin_verified:bool=False
    ranking_scores_verified:bool=False
    empirical_law_authority:bool=False
    hkb_current_query_support:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

class _Limit(Exception):pass
class _Refuse(Exception):pass

def _digest(obj):
    # Independent reproduction of pinned HKB core canonical digest.
    return sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def _name(x):return type(x) is str and 0<len(x)<=1024 and bool(x.strip())

def check_fit_metadata(binding,world,law,*,expected_scopes=None):
    """Cheap current *declared* fit freshness; no authority or source proof."""
    try:
        if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(world) is not binding.map_type or type(law) is not binding.law_type:
            return FitMetadata('refused','actual_pinned_HKB_required','',(),(),False)
        pins=law.fit_versions;groups=law.sources
        if type(pins) is not tuple or len(pins)>2 or type(groups) is not tuple or len(groups)>65536 or any(not _name(x) for x in groups) or not _name(law.key) or not _name(law.head) or any(not _name(p) for p in law.path) or (law.guard is not None and any(not _name(x) for x in law.guard)) or any(type(p) is not tuple or len(p)!=2 or not all(_name(x) for x in p) for p in pins):
            return FitMetadata('refused','fit_metadata_shape','',(),(),False)
        digest=_digest(asdict(law))
        if not pins:return FitMetadata('unbound','no_declared_fit_versions',digest,pins,groups,False)
        if len(pins)!=2 or len({s for s,_ in pins})!=2:return FitMetadata('noncanonical_fit','expected_two_distinct_fit_scopes',digest,pins,groups,False)
        if expected_scopes is not None and tuple(s for s,_ in pins)!=expected_scopes:return FitMetadata('scope_mismatch','declared_fit_scope_identity_mismatch',digest,pins,groups,False)
        if any(world.scope_versions.get(s)!=v for s,v in pins):return FitMetadata('stale','declared_fit_version_mismatch',digest,pins,groups,False)
        if not groups or groups!=tuple(sorted(set(groups))):return FitMetadata('noncanonical_sources','expected_sorted_distinct_source_inventory',digest,pins,groups,False)
        return FitMetadata('current_declared_fit','metadata_only_learner_origin_unverified',digest,pins,groups,True)
    except (TypeError,ValueError,KeyError,AttributeError):return FitMetadata('refused','invalid_fit_metadata','',(),(),False)

class _Audit:
    def __init__(self,binding,world,law,manifest,budget,selection):
        self.binding,self.w,self.law,self.f,self.b,self.selection=binding,world,law,manifest,budget,selection
        self.work=self.scope_rows=self.rows=self.lookups=self.train=self.valid=self.ct=self.cv=self.traces=0
        self.current=self.census=self.eligible=self.support=self.ranking=False;self.groups=();self.panel_digest=self.evidence_digest='';self.law_digest='';self.evidence=[];self.index={};self.slot_cache={}
    def pay(self,n=1):
        if self.work+n>self.b.max_work_units:raise _Limit('fit_audit_work_limit')
        self.work+=n
    def digest(self,obj):
        raw=json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
        self.pay(1+(len(raw)+63)//64);return sha256(raw).hexdigest()
    def finish(self,status,reason):
        return FitAudit(status,reason,self.law_digest,getattr(self.w,'version',''),getattr(self.law,'fit_versions',()),self.current,self.census,self.eligible,self.support,self.ranking,self.train,self.valid,self.ct,self.cv,self.traces,self.scope_rows,self.rows,self.lookups,self.groups,self.panel_digest,self.evidence_digest,self.work)
    def scope(self,panel,roles):
        if type(panel) is not FitPanel or not _name(panel.scope) or type(panel.fact_ids) is not tuple or type(panel.names) is not tuple:raise _Refuse('invalid_panel_manifest')
        if len(panel.fact_ids)>self.b.max_scope_rows-self.scope_rows or len(panel.names)>self.b.max_names:raise _Limit('fit_panel_shape_limit')
        self.pay(len(panel.names)+len(panel.fact_ids))
        if not panel.names or tuple(sorted(set(panel.names)))!=panel.names or any(not _name(x) or x not in self.w.entities for x in panel.names):raise _Refuse('invalid_chart_vocabulary')
        if not panel.fact_ids or tuple(sorted(set(panel.fact_ids)))!=panel.fact_ids:raise _Refuse('noncanonical_scope_census')
        facts=[];groups=set();gl=self.binding.read_fn.__globals__;fact_type=gl['Fact']
        for key in panel.fact_ids:
            self.pay(8)
            row=self.w.records.get(key)
            if type(row) is not fact_type or row.key!=key or row.scope!=panel.scope or row.origin!='observation':raise _Refuse('scope_record_identity_mismatch')
            role=self.w.schema.get(row.role)
            if role is None or self.w.entities.get(row.subject)!=role.domain or self.w.entities.get(row.obj)!=role.target:raise _Refuse('scope_record_type')
            facts.append(vars(row).copy());groups.add(row.source);self.index.setdefault((panel.scope,row.subject,row.role),[]).append(row)
        self.scope_rows+=len(facts)
        # Exact scope hash algorithm of current pinned U16 Map.__post_init__.
        # All actual scoped facts ordered canonically by key, all role schema.
        # A missing/extra row cannot match authoritative current content digest.
        stamp=self.digest([roles,facts])
        if stamp!=self.w.scope_versions.get(panel.scope):raise _Refuse('incomplete_or_foreign_scope_census')
        return groups
    def slot(self,scope,subject,predicate):
        key=scope,subject,predicate;self.pay()
        if key in self.slot_cache:return self.slot_cache[key]
        self.pay(2);actual=self.w.lookup(*key);self.lookups+=1
        if type(actual) is not tuple or len(actual)>self.b.max_slot_rows:raise _Limit('fit_slot_row_limit')
        self.pay(len(actual));self.rows+=len(actual)
        expected=tuple(self.index.get(key,()))
        if actual!=expected:raise _Refuse('actual_slot_vs_verified_scope_mismatch')
        self.slot_cache[key]=actual
        return actual
    def verify_chart(self,panel,roles,*,training):
        names=set(panel.names);self.pay(len(names))
        for p in roles:
            role=self.w.schema.get(p);self.pay()
            if role is None or not role.functional:raise _Refuse('candidate_chart_not_functional')
            count=0
            for subject in panel.names:
                rows=self.slot(panel.scope,subject,p);self.pay(len(rows));values={r.obj for r in rows}
                if len(values)>1:raise _Refuse('candidate_chart_conflict')
                if values:
                    if next(iter(values)) not in names:raise _Refuse('incomplete_chart_vocabulary')
                    count+=1
            if training and not count:raise _Refuse('missing_training_operator')
    def examples(self,panel,training):
        gp,gv=self.f.guard;out=[];names=set(panel.names);self.pay(len(names))
        for subject in panel.names:
            flags=self.slot(panel.scope,subject,gp);self.pay(len(flags))
            if {r.obj for r in flags}!={gv}:continue
            heads=self.slot(panel.scope,subject,self.f.head);self.pay(len(heads));objects={r.obj for r in heads}
            if len(objects)!=1:continue
            obj=next(iter(objects))
            if training and obj not in names:raise _Refuse('training_target_outside_chart')
            self.pay()
            if len(out)>=self.b.max_examples:raise _Limit('fit_example_limit')
            out.append((subject,obj))
        return out
    def check_example(self,scope,subject,target):
        """Independent exact version of author's unbound Law inspect gate.

        The learner calls inspect on temporary Law with empty sources/fit
        before binding both source panels. Every native trace must be
        supported, not merely aggregate existence of one supported trace.
        Native inspect's default branch-state cap is 256.
        """
        self.w.check(self.law,subject);self.pay(1+len(self.law.path))
        gp,gv=self.f.guard;guard=self.slot(scope,subject,gp)
        self.pay(len(guard))
        if not guard or {r.obj for r in guard}!={gv}:raise _Refuse('fit_guard_not_grounded')
        if len(guard)>256:raise _Refuse('native_inspect_fit_budget')
        states=[(subject,(r,)) for r in guard]
        for pred in self.law.path:
            nxt=[]
            for obj,body in states:
                self.pay();rs=self.slot(scope,obj,pred);self.pay(len(rs))
                if self.w.schema[pred].functional and len({r.obj for r in rs})>1:raise _Refuse('fit_observed_path_conflict')
                for r in rs:
                    self.pay(1+len(body))
                    if len(nxt)>=256:raise _Refuse('native_inspect_fit_budget')
                    nxt.append((r.obj,(*body,r)))
            states=nxt
            if not states:raise _Refuse('fit_missing_path')
        heads=self.slot(scope,subject,self.law.head);self.pay(len(heads))
        if {r.obj for r in heads}!={target}:raise _Refuse('fit_head_not_grounded')
        traces=[]
        for obj,body in states:
            self.pay(1+len(body)+len(heads));groups={r.source for r in body}
            if obj!=target:raise _Refuse('fit_path_disagrees_with_observed_head')
            independent=tuple(r.key for r in heads if r.source not in groups)
            if not independent:raise _Refuse('fit_source_dependent_trace')
            traces.append((tuple(r.key for r in body),independent));self.traces+=1
        self.pay(len(traces));self.evidence.append((scope,subject,target,tuple(traces)))
    def run(self):
        try:
            if type(self.f) is not FitManifest:return self.finish('refused','fit_manifest_required')
            if type(self.f.training) is not FitPanel or type(self.f.validation) is not FitPanel:return self.finish('refused','fit_panel_manifest_required')
            if not _name(self.f.head) or type(self.f.guard) is not tuple or len(self.f.guard)!=2 or not all(_name(x) for x in self.f.guard) or type(self.f.min_rows) is not int or not 1<=self.f.min_rows<=self.b.max_examples:return self.finish('refused','invalid_discovery_contract')
            if type(self.binding) is not HKBReadBinding or type(self.law) is not self.binding.law_type or len(self.law.sources)>self.b.max_scope_rows:raise _Refuse('invalid_or_bounded_law_metadata')
            self.pay(4+len(self.law.sources)+len(self.law.fit_versions))
            md=check_fit_metadata(self.binding,self.w,self.law,expected_scopes=(self.f.training.scope,self.f.validation.scope));self.law_digest=md.law_digest;self.current=md.current_fit
            if not self.current:return self.finish(md.status,md.reason)
            roles=self.f.candidates
            if type(roles) is not tuple or not roles or len(roles)>self.b.max_candidates or any(not _name(x) for x in roles) or roles!=tuple(sorted(set(roles))) or self.f.head in roles or self.f.guard[0] in roles:raise _Refuse('invalid_candidate_roles')
            if self.law.head!=self.f.head or self.law.guard!=self.f.guard or len(self.law.path)!=2 or any(p not in roles for p in self.law.path) or self.law.key!=f'{self.f.head}/{self.f.guard[0]}/{self.f.guard[1]}':raise _Refuse('law_not_matching_discovery_claim')
            if self.f.training.scope==self.f.validation.scope:raise _Refuse('overlapping_scope_panels')
            schema=[vars(r).copy() for r in self.w.roles];self.pay(4*len(schema))
            a=self.scope(self.f.training,schema);b=self.scope(self.f.validation,schema);self.census=True
            self.pay(len(self.f.training.names)+len(self.f.validation.names)+len(a)+len(b))
            if set(self.f.training.names)&set(self.f.validation.names) or a&b:raise _Refuse('overlapping_entity_or_source_panels')
            self.groups=tuple(sorted(a|b))
            if self.groups!=self.law.sources:raise _Refuse('declared_source_inventory_mismatch')
            self.verify_chart(self.f.training,roles,training=True);self.verify_chart(self.f.validation,roles,training=False)
            train=self.examples(self.f.training,True);check=self.examples(self.f.validation,False);self.train=len(train);self.valid=len(check)
            if self.train+self.valid>self.b.max_examples:raise _Limit('fit_example_limit')
            if min(self.train,self.valid)<self.f.min_rows:raise _Refuse('insufficient_fit_examples')
            # Original discover checks every candidate pair's composability
            # on its first training subject, before ranking.
            head=self.w.schema[self.law.head];guard=self.w.schema[self.f.guard[0]]
            self.pay(3)
            if not guard.functional or guard.domain!=head.domain or guard.target!=self.w.entities.get(self.f.guard[1]):raise _Refuse('ill_typed_discovery_guard')
            for p,q in product(roles,repeat=2):
                self.pay(2);r,s=self.w.schema[p],self.w.schema[q]
                if r.domain!=head.domain or r.target!=s.domain or s.target!=head.target:raise _Refuse('ill_typed_candidate_pair')
            self.eligible=True
            self.panel_digest=self.digest((asdict(self.f),self.w.scope_versions[self.f.training.scope],self.w.scope_versions[self.f.validation.scope]))
            if self.selection is not None:
                # Selection is caller metadata, not trusted origin. Numeric
                # score values/order are checked for consistency, not verified
                # against original chart/learner computation.
                c=self.selection
                if getattr(c,'status',None)!='selected' or getattr(c,'law',None)!=self.law or type(getattr(c,'support',None)) is not int or type(getattr(c,'checked',None)) is not int or getattr(c,'support',None)!=self.train or getattr(c,'checked',None)!=self.valid:raise _Refuse('selection_count_or_law_mismatch')
                ranking=getattr(c,'ranking',None)
                if type(ranking) is not tuple or len(ranking)!=len(roles)**2:raise _Refuse('selection_ranking_shape')
                self.pay(len(ranking)*(1+len(ranking).bit_length()));pairs=[]
                for item in ranking:
                    if type(item) is not tuple or len(item)!=2 or type(item[0]) not in (int,float) or not isfinite(item[0]) or abs(item[0])>1.0+1e-8 or type(item[1]) is not tuple or len(item[1])!=2:raise _Refuse('invalid_ranking_entry')
                    pairs.append(item[1])
                if set(pairs)!=set(product(roles,repeat=2)) or ranking!=tuple(sorted(ranking,reverse=True)) or ranking[0][1]!=self.law.path or (len(ranking)>1 and ranking[0][0]-ranking[1][0]<1e-8):raise _Refuse('inconsistent_ranking_shape')
                self.ranking=True
            for s,t in train:self.check_example(self.f.training.scope,s,t);self.ct+=1
            for s,t in check:self.check_example(self.f.validation.scope,s,t);self.cv+=1
            self.evidence_digest=self.digest(tuple(self.evidence));self.support=True
            return self.finish('finite_panel_consistent','current_content_pinned_finite_support_only_no_learner_authority')
        except _Limit as e:return self.finish('incomplete',str(e))
        except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as e:return self.finish('refused',str(e))

def audit_path_fit(binding,world,law,manifest,*,selection=None,budget=FitBudget()):
    return _Audit(binding,world,law,manifest,budget,selection).run()
