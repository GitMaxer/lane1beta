"""Opt-in detached current HKB one-action advisory for exact authored grammar.

No HKB write, observation, source authority, provider execution, training,
native hook, or arbitrary aggregate feature admission. The fixture menu is
availability advertisement, not evidence. All current features are rebuilt
within this bounded call from actual complete independently checked HKB
demand and guarded original policy bytes. Exact narrow contract only.
"""
from dataclasses import dataclass,replace,asdict
from hashlib import sha256
try:
    from .hkb_direct import HKBReadBinding,_binding_current,PINNED_CORE_SHA256
    from .law_catalog import CatalogPin,CatalogBudget,caller_catalog_pin
    from .proofs import Query
    from .logical_orchestration import LogicalTask,FlatCertificate
    from .samecall_logical_reuse import orchestrate_reused
    from .extraction import GraphView,SlotEvidence,EdgeRef
    from .fixture_voi_action_menu import FixtureSlotOffer,check_fixture_menu_authority,MAX_OFFERS,MAX_NAME
    from .frozen_voi_shadow import ShadowSuggestion
    from .frozen_voi_shadow_guard import POLICY_BYTES,POLICY_SHA
    from .frozen_voi_zero_filter_shadow_guard_portable import suggest_filtered_guarded
except ImportError:
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import HKBReadBinding,_binding_current,PINNED_CORE_SHA256
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import CatalogPin,CatalogBudget,caller_catalog_pin
    from experiments.knowledge_core_unification.goa_yellow.proofs import Query
    from experiments.knowledge_core_unification.goa_yellow.logical_orchestration import LogicalTask,FlatCertificate
    from experiments.knowledge_core_unification.goa_yellow.samecall_logical_reuse import orchestrate_reused
    from experiments.knowledge_core_unification.goa_yellow.extraction import GraphView,SlotEvidence,EdgeRef
    from fixture_voi_action_menu import FixtureSlotOffer,check_fixture_menu_authority,MAX_OFFERS,MAX_NAME
    from frozen_voi_shadow import ShadowSuggestion
    from frozen_voi_shadow_guard import POLICY_BYTES,POLICY_SHA
    from frozen_voi_zero_filter_shadow_guard_portable import suggest_filtered_guarded
QUERY_GRANT=2048
FEATURE_GRANT=512
MAX_ADVISORY_WORK=32768
MAX_SOURCES=64
MAX_SLOTS=4
MAX_MENU_WORK=1+MAX_SLOTS*(1+4)
POLICY_HASH_WORK=1+(POLICY_BYTES+63)//64 # explicit 64-byte logical accounting, not CPU

@dataclass(frozen=True)
class AdvisoryCost:
    policy_validation:int=0
    admission:int=0
    catalog:int=0
    logical:int=0
    question_menu:int=0
    independent_demand:int=0
    cheap_features:int=0
    rich_features:int=0
    bound_features:int=0
    selection:int=0
    output:int=0
    @property
    def work(self):return sum(vars(self).values())

@dataclass(frozen=True)
class VisibleFeature:
    role:str
    reach:int
    completion:float
    cheapest:int
    pair:int
    guard:int
    guaranteed:int
    terminal:int
    guard_paths:int
    guard_total:int
    upper:int

@dataclass(frozen=True)
class TypedVOIAdvisory:
    status:str
    reason:str
    owner:str|None
    generation:str|None
    context:str|None
    scope_version:str|None
    considered:int
    baseline_index:int|None
    suggested_index:int|None
    switched:bool
    offer:FixtureSlotOffer|None
    features:tuple[VisibleFeature,...]
    cost:AdvisoryCost
    budget:int
    producer_issue_work:int
    fixture_availability_advertised:bool=False
    actual_current_demand_checked:bool=False
    conditional_upper_only:bool=True
    external_action_performed:bool=False
    future_observation_verified:bool=False
    source_authority:bool=False
    hkb_write_permitted:bool=False
    execution_permitted:bool=False
    native_authority:bool=False
    production_admitted:bool=False
    @property
    def work(self):return self.cost.work
    @property
    def accounted_adapter_plus_fixture_issue_work(self):return self.work+self.producer_issue_work

class _Stop(Exception):pass
class _Refuse(Exception):pass
class _Ledger:
    def __init__(self,cap):
        self.cap=cap;self.c=vars(AdvisoryCost()).copy();self.feature_reserved=0;self.output_reserved=0
    @property
    def work(self):return sum(self.c.values())
    @property
    def left(self):return self.cap-self.work
    def pay(self,k,n=1):
        if type(n) is not int or n<0 or k not in self.c:raise _Refuse('invalid_work_receipt')
        if k=='rich_features':
            if self.c['cheap_features']+self.c['bound_features']+self.c['rich_features']+self.feature_reserved+n>FEATURE_GRANT:raise _Stop('feature_contract_budget')
            if n>self.left-self.feature_reserved-self.output_reserved:raise _Stop('advisory_feature_reserve')
        if n>self.left:raise _Stop('advisory_work_budget:'+k)
        self.c[k]+=n
    def freeze(self):return AdvisoryCost(**self.c)

def _name(x):return type(x) is str and 0<len(x)<=MAX_NAME
def _label(x):return type(x) is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)
def _exact_pin(p):
    return type(p) is CatalogPin and _name(p.owner) and _name(p.context) and all(_label(x) for x in (p.generation,p.scope_version,p.catalog_digest,p.source_sha256)) and p.source_sha256==PINNED_CORE_SHA256 and type(p.law_count) is int and p.law_count==2

def _grammar(b,w,p,laws,queries,m):
    m.pay('admission',5)
    if type(b) is not HKBReadBinding or not _binding_current(b) or type(w) is not b.map_type or not _exact_pin(p):raise _Refuse('actual_current_catalog_binding_required')
    if w.version!=p.generation or w.scope_versions.get(p.context)!=p.scope_version:raise _Refuse('stale_current_scope')
    if type(queries) is not tuple or len(queries)!=3 or type(laws) is not tuple or len(laws)!=2:raise _Refuse('exact_three_query_two_law_fixture_shape_required')
    role_type=b.read_fn.__globals__.get('Role')
    m.pay('admission',8)
    rs={k:w.schema.get(k) for k in ('a','b','h','mode')}
    if any(type(x) is not role_type or x.functional is not True or not _name(x.domain) or not _name(x.target) or x.name!=k for k,x in rs.items()):raise _Refuse('functional_authored_roles_required')
    node=rs['h'].domain;flag=rs['mode'].target
    if node==flag or any(rs[k].domain!=node or rs[k].target!=node for k in ('a','b','h')) or rs['mode'].domain!=node or any(w.entities.get(v)!=flag for v in ('day','night')):raise _Refuse('authored_typed_role_domain_required')
    keys=set();guards=set();fits=None;fit_sources=None
    for l in laws:
        m.pay('admission',5)
        if type(l) is not b.law_type or not _name(l.key) or l.key in keys or type(l.head) is not str or l.head!='h' or type(l.path) is not tuple or len(l.path)!=2 or not all(type(x) is str for x in l.path) or type(l.guard) is not tuple or len(l.guard)!=2 or not all(type(x) is str for x in l.guard) or l.guard[0]!='mode' or l.guard[1] not in ('day','night') or l.guard[1] in guards:raise _Refuse('exact_author_guarded_flat_grammar_required')
        if l.path!=(('a','b') if l.guard[1]=='day' else ('b','a')):raise _Refuse('unseen_authored_path')
        keys.add(l.key);guards.add(l.guard[1])
        if type(l.sources) is not tuple or len(l.sources)!=10 or type(l.fit_versions) is not tuple or len(l.fit_versions)!=2:raise _Refuse('bounded_exact_fit_inventory_required')
        m.pay('admission',len(l.sources)+4)
        if not all(_name(x) for x in l.sources) or len(set(l.sources))!=10 or tuple(sorted(l.sources))!=l.sources:raise _Refuse('invalid_fit_source_inventory')
        if fit_sources is None:fit_sources=l.sources
        elif fit_sources!=l.sources:raise _Refuse('inconsistent_fit_source_inventory')
        fs=[]
        for x in l.fit_versions:
            if type(x) is not tuple or len(x)!=2 or not _name(x[0]) or not _label(x[1]) or x[0]==p.context or w.scope_versions.get(x[0])!=x[1]:raise _Refuse('stale_or_foreign_fit_scope')
            fs.append(x)
        if fs[0][0]==fs[1][0]:raise _Refuse('duplicate_fit_scope')
        f=tuple(sorted(fs))
        if fits is None:fits=f
        elif fits!=f:raise _Refuse('inconsistent_fit_scopes')
    if guards!={'day','night'}:raise _Refuse('exact_two_guard_alternatives_required')
    subjects=set()
    for q in queries:
        m.pay('admission',3)
        if type(q) is not Query or not _name(q.subject) or type(q.predicate) is not str or q.predicate!='h' or q.object is not None or q.subject in subjects or w.entities.get(q.subject)!=node:raise _Refuse('exact_distinct_open_typed_queries_required')
        subjects.add(q.subject)
    return rs

def _slot(b,w,scope,s,p,m,k):
    """Bounded actual current one-row typed functional slot; no global scan."""
    m.pay(k,4)
    role=w.schema.get(p)
    if role is None or role.functional is not True or w.entities.get(s)!=role.domain:raise _Refuse('typed_current_slot_required')
    rows=w.lookup(scope,s,p)
    if type(rows) is not tuple or len(rows)>1:raise _Refuse('unseen_current_slot_multiplicity')
    if rows:
        f=rows[0];m.pay(k,5)
        if type(f) is not b.read_fn.__globals__.get('Fact') or type(f.origin) is not str or f.origin!='observation' or not all(_name(x) for x in (f.key,f.obj,f.source,f.scope,f.subject,f.role)) or (f.scope,f.subject,f.role)!=(scope,s,p) or w.entities.get(f.obj)!=role.target or w.records.get(f.key) is not f:raise _Refuse('invalid_current_slot_record')
        if p=='mode' and f.obj not in ('day','night'):raise _Refuse('unseen_current_guard_value')
    return rows

def _read_current(b,w,p,laws,q,m):
    cap=min(QUERY_GRANT,m.left)
    proof_cap=cap-MAX_MENU_WORK
    if proof_cap<=0:raise _Stop('current_query_menu_reserve')
    try:fresh,pc=caller_catalog_pin(b,w,laws,owner=p.owner,context=p.context,budget=replace(CatalogBudget(),max_work_units=proof_cap))
    except ValueError as e:m.pay('catalog',proof_cap);raise _Stop('caller_catalog_pin:'+str(e))
    m.pay('catalog',pc)
    if fresh!=p:raise _Refuse('caller_catalog_digest_mismatch')
    remain=proof_cap-pc
    r=orchestrate_reused(b,w,LogicalTask(fresh,laws,q),budget=remain)
    m.pay('logical',r.work)
    if not r.primary_qualified:raise _Stop('current_query_unqualified:'+r.reason)
    if r.operator!='flat' or type(r.primary) is not FlatCertificate or r.status not in ('unknown','conditional_derived') or not r.primary.independent_set_checked or not r.primary.verification.ok or not r.primary.verification.independently_closed or not r.primary.extraction.complete or r.primary.selection.pin!=fresh or not r.primary.selection.complete or len(r.primary.selection.declarations)!=2 or type(r.values) is not tuple or len(r.values)>1 or any(type(v) is not tuple or len(v)!=2 or not _name(v[0]) or v[1]!='conditional' for v in r.values):raise _Refuse('unseen_current_conditional_proof_shape')
    return r,pc+r.work

def _demand_check(b,w,p,laws,q,r,m):
    """Independent literal guard/body demand replay; exact current receipt."""
    sig={}
    def read_slot(s,role):
        rows=_slot(b,w,p.context,s,role,m,'independent_demand')
        m.pay('independent_demand',1+len(rows))
        sig[s,role]=(True,'observed' if rows else 'missing',tuple((f.key,f.obj,f.scope,f.source) for f in rows))
        return tuple(f.obj for f in rows)
    d=read_slot(q.subject,'h')
    if d:raise _Refuse('observed_head_outside_fixture_contract')
    derived=set()
    for law in laws:
        m.pay('independent_demand',2+len(law.path))
        g=read_slot(q.subject,'mode')
        if law.guard[1] not in g:continue
        frontier=(q.subject,)
        for role in law.path:
            m.pay('independent_demand',len(frontier))
            frontier=tuple(sorted({v for s in frontier for v in read_slot(s,role)}))
            if not frontier:break
        derived.update(frontier)
    if len(derived)>1 or tuple(sorted(derived))!=tuple(x[0] for x in r.values):raise _Refuse('literal_current_endpoint_mismatch')
    v=r.primary.extraction.view
    m.pay('independent_demand',5)
    if type(v) is not GraphView or (v.owner,v.generation,v.context,v.scope_version)!=(p.owner,p.generation,p.context,p.scope_version) or type(v.slots) is not tuple or type(v.edges) is not tuple or type(v.complete) is not bool or len(v.slots)>MAX_SLOTS or len(v.edges)>MAX_SLOTS:raise _Refuse('bounded_current_view_required')
    by={}
    for e in v.edges:
        m.pay('independent_demand',2)
        if type(e) is not EdgeRef or not all(_name(x) for x in (e.id,e.object,e.context,e.source,e.subject,e.predicate)) or e.id in by or e.version!=p.generation or e.scope_version!=p.scope_version or e.context!=p.context or type(e.polarity) is not int or e.polarity!=1 or type(e.status) is not str or e.status!='observation' or e.functional is not True:raise _Refuse('view_edge_current_mismatch')
        by[e.id]=e
    ss={};used=set()
    for s in v.slots:
        m.pay('independent_demand',2)
        if type(s) is not SlotEvidence or not _name(s.subject) or not _name(s.predicate) or type(s.edge_ids) is not tuple or len(s.edge_ids)>1 or s.status not in ('observed','missing') or s.functional is not True or (s.subject,s.predicate) in ss:raise _Refuse('view_slot_current_mismatch')
        ee=[]
        for i in s.edge_ids:
            m.pay('independent_demand')
            if not _name(i) or i not in by or i in used:raise _Refuse('omitted_or_reused_current_edge')
            used.add(i)
            e=by[i]
            if (e.subject,e.predicate)!=(s.subject,s.predicate):raise _Refuse('cross_slot_edge')
            ee.append((e.id,e.object,e.context,e.source))
        ss[s.subject,s.predicate]=(s.functional,s.status,tuple(sorted(ee)))
    if used!=set(by) or sig!=ss or set(sig)!=set(r.primary.verification.required_slots):raise _Refuse('independent_current_demand_receipt_mismatch')
    return sig

def _question_menu(b,w,p,r,m):
    m.pay('question_menu')
    qs=[]
    for slot in r.primary.extraction.view.slots:
        m.pay('question_menu')
        if slot.status!='missing':continue
        m.pay('question_menu',4)
        if slot.edge_ids or w.lookup(p.context,slot.subject,slot.predicate)!=():raise _Refuse('not_current_missing_slot')
        role=w.schema.get(slot.predicate)
        if role is None or w.entities.get(slot.subject)!=role.domain:raise _Refuse('typed_missing_slot_mismatch')
        if slot.predicate in ('a','b','mode'):qs.append((slot.subject,slot.predicate,role.target))
    return tuple(qs)

def _path_current(b,w,scope,sub,law,m):
    # Author roles all functional, one exact observed row per slot.
    front=(sub,)
    for role in law.path:
        m.pay('rich_features',len(front));n=[]
        for s in front:
            rs=_slot(b,w,scope,s,role,m,'rich_features')
            if not rs:return False
            n.extend(f.obj for f in rs)
        front=tuple(sorted(set(n)));m.pay('rich_features',len(n)+len(front))
    return bool(front)

def _rich(b,w,p,queries,laws,menus,values,key,m):
    sub,role,typ=key;guaranteed=terminal=possible=guards=0
    for i,q in enumerate(queries):
        m.pay('rich_features')
        if key not in menus[i] or values[i]:continue
        if role=='mode' and sub==q.subject:
            by={l.guard[1]:l for l in laws};m.pay('rich_features',len(laws)+2)
            n=sum(_path_current(b,w,p.context,q.subject,by[g],m) for g in ('day','night'))
            possible+=n;guards+=2;guaranteed+=int(n==2)
        elif role in ('a','b'):
            rows=_slot(b,w,p.context,q.subject,'mode',m,'rich_features')
            if not rows:continue
            for l in laws:
                m.pay('rich_features')
                if l.guard[1]!=rows[0].obj:continue
                cur=q.subject
                for j,pred in enumerate(l.path):
                    m.pay('rich_features')
                    if (cur,pred)==(sub,role):
                        if j==len(l.path)-1:terminal+=1;guaranteed+=1
                        break
                    rs=_slot(b,w,p.context,cur,pred,m,'rich_features')
                    if not rs:break
                    cur=rs[0].obj
    m.pay('rich_features',5)
    return guaranteed,terminal,possible,guards

def advise_current_fixture_voi(binding,world,*,pin,laws,queries,menu_authority,policy_bytes,budget,mode):
    """Explicit detached advisory, never observation or action execution.

    Exact supported fixture mode and current HKB binding/catalog required.
    Provider-issued availability menu must exactly cover current authorized
    missing-demand keys, otherwise no partial or out-of-distribution advice.
    Budget covers actual adapter work; external issuer work reported
    separately, future provider quote not spent. All result features derived
    in this call, caller cannot supply them.
    """
    if type(budget) is not int or not 0<=budget<=MAX_ADVISORY_WORK:raise ValueError('bounded advisory budget')
    m=_Ledger(budget);provider_work=0;labels=(None,None,None,None)
    def finish(status,reason,*,menu=None,features=(),baseline=None,suggested=None,switched=False,qualified=False):
        offer=menu.offers[suggested] if qualified and suggested is not None else None
        return TypedVOIAdvisory(status,reason,*labels,len(features) if qualified else 0,baseline if qualified else None,suggested if qualified else None,switched if qualified else False,offer,features if qualified else (),m.freeze(),budget,provider_work,qualified,qualified)
    try:
        m.pay('admission')
        if type(mode) is not str or mode not in ('filtered_static','filtered_frozen'):raise _Refuse('explicit_detached_advisory_mode_required')
        if type(policy_bytes) is not bytes or len(policy_bytes)!=POLICY_BYTES:raise _Refuse('exact_frozen_policy_length_required')
        m.pay('policy_validation',POLICY_HASH_WORK)
        if sha256(policy_bytes).hexdigest()!=POLICY_SHA:raise _Refuse('exact_frozen_policy_hash_required')
        _grammar(binding,world,pin,laws,queries,m);labels=(pin.owner,pin.generation,pin.context,pin.scope_version)
        # Exact bounded local producer advertisement; no provider Map read.
        m.pay('admission',6+MAX_OFFERS*4)
        menu=check_fixture_menu_authority(menu_authority,binding,world,owner=pin.owner,generation=pin.generation,context=pin.context,scope_version=pin.scope_version)
        if menu is None:raise _Refuse('current_external_fixture_menu_required')
        provider_work=menu_authority.issue_work
        menus=[];values=[];costs=[];sigs=[]
        for q in queries:
            r,cost=_read_current(binding,world,pin,laws,q,m)
            sig=_demand_check(binding,world,pin,laws,q,r,m)
            before=m.c['question_menu'];qm=_question_menu(binding,world,pin,r,m)
            fee=m.c['question_menu']-before
            if cost+fee>QUERY_GRANT:raise _Stop('per_query_menu_budget')
            costs.append(cost+fee);menus.append(qm);values.append(tuple(v for v,_ in r.values));sigs.append(sig)
        m.pay('admission',1+sum(len(qm) for qm in menus)+MAX_OFFERS)
        candidates=tuple(sorted({k for qm in menus for k in qm}))
        if len(candidates)>MAX_OFFERS:raise _Refuse('unseen_action_menu_width')
        offered=tuple((x.subject,x.predicate,x.target_type) for x in menu.offers)
        if offered!=candidates:raise _Refuse('provider_menu_not_exact_current_available_demand')
        n=len(candidates)
        cheap_fee=1+sum(len(qm) for qm in menus)+sum(3+len(queries)+n for _ in candidates)
        bound_fee=2+sum(len(sig)+len(laws)+2 for sig in sigs)+sum(6+len(queries) for _ in candidates)
        selection_fee=(6+4*n) if mode=='filtered_frozen' else 1+n
        # Reserve exact fixed fees; rich variable work must also fit 512.
        if cheap_fee+bound_fee+selection_fee>FEATURE_GRANT:raise _Stop('feature_contract_budget')
        m.pay('cheap_features',cheap_fee);m.pay('bound_features',bound_fee)
        m.feature_reserved=selection_fee;m.output_reserved=8+n+6+MAX_OFFERS*4+2*POLICY_HASH_WORK
        if m.left<m.feature_reserved+m.output_reserved:raise _Stop('advisory_feature_reserve')
        rich_start=m.c['rich_features'];out=[]
        for key in candidates:
            qids=[i for i,qm in enumerate(menus) if key in qm and not values[i]]
            allids=[i for i,qm in enumerate(menus) if key in qm]
            sk=key[:2];independent=sum(not values[i] and sk in sig and sig[sk][1]=='missing' for i,sig in enumerate(sigs))
            if independent!=len(qids):raise _Refuse('independent_missing_demand_reach_mismatch')
            miss=min((len(menus[i]) for i in qids),default=100)
            opposite='b' if key[1]=='a' else 'a' if key[1]=='b' else ''
            pair=int(bool(opposite) and any(k[1]==opposite and k!=key for k in candidates))
            g,t,possible,guards=_rich(binding,world,pin,queries,laws,menus,values,key,m)
            upper=min(len(qids),possible) if key[1]=='mode' else len(qids)
            if not 0<=g<=upper<=len(qids)<=3:raise _Refuse('conditional_reach_bound_inconsistent')
            out.append(VisibleFeature(key[1],len(qids),1/miss if miss<100 else 0.0,min((costs[i] for i in allids),default=QUERY_GRANT),pair,int(key[1]=='mode'),g,t,possible,guards,upper))
        if cheap_fee+bound_fee+(m.c['rich_features']-rich_start)+selection_fee>FEATURE_GRANT:raise _Stop('feature_contract_budget')
        m.pay('selection',selection_fee)
        m.pay('policy_validation',2*POLICY_HASH_WORK) # guarded second hash and bounded JSON decode chunks
        advice=suggest_filtered_guarded(tuple(asdict(f) for f in out),policy_bytes,learn=mode=='filtered_frozen')
        if type(advice) is not ShadowSuggestion or type(advice.inference_work) is not int or advice.inference_work!=selection_fee or advice.authoritative_current_view is not False or advice.hkb_write_permitted is not False or advice.execution_permitted is not False or advice.production_admitted is not False or type(advice.status) is not str or advice.status not in ('shadow_abstain','shadow_suggestion') or type(advice.switched) is not bool or not _name(advice.reason):raise _Refuse('shadow_advisory_contract_mismatch')
        positive=tuple(i for i,f in enumerate(out) if f.upper>0)
        expected_base=min(positive,key=lambda i:(-out[i].guaranteed,-out[i].reach,-out[i].completion,i)) if positive else None
        if expected_base is None:
            if advice.baseline_index is not None or advice.suggested_index is not None or advice.switched or advice.status!='shadow_abstain':raise _Refuse('shadow_empty_filter_mismatch')
        else:
            if type(advice.baseline_index) is not int or advice.baseline_index!=expected_base or type(advice.suggested_index) is not int or advice.suggested_index not in positive or advice.switched!=(advice.suggested_index!=advice.baseline_index) or (mode=='filtered_static' and advice.switched):raise _Refuse('shadow_filtered_baseline_mismatch')
            if advice.switched and advice.status!='shadow_suggestion':raise _Refuse('shadow_switch_status_mismatch')
        m.pay('output',8+len(out)+6+MAX_OFFERS*4)
        if not _binding_current(binding) or world.version!=pin.generation or world.scope_versions.get(pin.context)!=pin.scope_version or check_fixture_menu_authority(menu_authority,binding,world,owner=pin.owner,generation=pin.generation,context=pin.context,scope_version=pin.scope_version) is not menu:raise _Refuse('final_current_fixture_pin_changed')
        if advice.suggested_index is not None:
            i=advice.suggested_index
            if type(i) is not int or not 0<=i<n or out[i].upper<=0:raise _Refuse('advisory_not_current_positive_upper_candidate')
        status='qualified_no_action' if advice.suggested_index is None else 'qualified_frozen_advisory' if advice.switched else 'qualified_static_advisory'
        return finish(status,advice.reason,menu=menu,features=tuple(out),baseline=advice.baseline_index,suggested=advice.suggested_index,switched=advice.switched,qualified=True)
    except _Stop as e:return finish('deferred',str(e))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as e:return finish('refused',str(e))
