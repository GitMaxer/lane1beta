"""Opt-in detached read-only G94 diagnostic boundary checker.

Requires exact externally loaded Orange sources (harness verifies source pins),
existing legitimate caller plans against existing actual KnowledgeBody, and
caller serialization. It is not a producer/authenticator, HKB read binding,
navigation vector maker, physical clock, native handoff or GOA fact authority.
An extra explicitly bounded direct Frame audit is metered separately from G94.
"""
from dataclasses import dataclass
from hashlib import sha256
import math
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import Query,decode,encode
from experiments.knowledge_core_unification.goa_orange.cross_space import Receipt,RegionSpec
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import FacetRequest
from experiments.knowledge_core_unification.goa_orange_integration.geometry_advisory import verify_geometry_advisory
from experiments.knowledge_core_unification.goa_orange_integration.current_geometry_batch import (
    CompactMixedPlan,PhaseRankPlan,PhasePairPlan,MultiScopePhasePlan)
MAX_WIRE=8<<20
MAX_AUDIT=64
@dataclass(frozen=True)
class Review:
    status:str
    reason:str
    wire_sha:str|None=None
    declarations:int=0
    proofs:int=0
    plans:int=0
    current_result_statuses:tuple=()
    roles:tuple=()
    proof_digests:tuple=()
    distinct_cue_digests:int=0
    zero_query_cues:int=0
    reissue_actual_calls:int|None=0
    reissue_actual_bytes:int|None=0
    audit_actual_calls:int=0
    audit_actual_bytes:int=0
    source_authenticated:bool=False
    hkb_fact_authority:bool=False
    native_source_association:bool=False
    owner_issued_candidate_mapping:bool=False
    native_c_fingerprint:None=None
    native_zap_pin:None=None
    native_role_lease:None=None
    physical_clock_incarnation:None=None
    physical_resonance_tick:None=None
    execution_permitted:bool=False
    production_admitted:bool=False

def _sha(raw):return sha256(raw).hexdigest()
def _jsonable(x):return decode(encode(x),limit=MAX_WIRE)
def _exact(ok,msg):
    if not ok:raise ValueError(msg)
def _bounded_tuple(x):
    _exact(type(x)is tuple and len(x)<=MAX_AUDIT*8,'bounded declared references')
    return x

def _declared_refs(p):
    # Independent declaration traversal. No geometry, vectors or inference.
    if type(p)is CompactMixedPlan:
        for x in _bounded_tuple(p.candidates):yield p.spec,x
        for group in (p.positive,*_bounded_tuple(p.exclusions)):
            for c in _bounded_tuple(group.comparisons):
                yield p.spec,c.near;yield p.spec,c.far
            for b in _bounded_tuple(group.balls):
                yield p.spec,b.center
                if b.radius_from is not None:yield p.spec,b.radius_from
    elif type(p)is PhaseRankPlan:
        yield p.spec,p.query
        for x in _bounded_tuple(p.candidates):yield p.spec,x
    elif type(p)is PhasePairPlan:yield p.spec,p.request
    elif type(p)is MultiScopePhasePlan:
        for x in _bounded_tuple(p.atoms):yield x.spec,x.request
    else:raise ValueError('explicit known Orange plan type required')

def _inventory(plans,cap):
    # Exact canonical packet keys and declarations in order; cap prefix before
    # actual source I/O. Existing stock bounded plan preflight remains separate.
    _exact(type(plans)is tuple and 1<=len(plans)<=8,'bounded explicit Orange plans required')
    docs=[];indices={};plan_refs=[];packets={};total_refs=0
    for plan in plans:
        _exact(type(plan) in (CompactMixedPlan,PhaseRankPlan,PhasePairPlan,MultiScopePhasePlan),'known Orange plan')
        refs=[]
        for spec,r in _declared_refs(plan):
            total_refs+=1;_exact(total_refs<=MAX_AUDIT*8 and type(spec)is RegionSpec and type(r)is FacetRequest,'bounded exact typed references')
            q=Query.parse(r.packet);wire=q.wire();qd=_sha(wire)
            _exact(len(q.orientations)==1 and not q.uncertain,'explicit exact role, no uncertain query')
            o=q.orientations[0]
            _exact((q.scope,q.context,q.time)==(spec.scope,spec.context,spec.time),'declared current scope mismatch')
            role=(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role)
            if qd in packets:_exact(packets[qd][0]==wire,'query digest collision')
            else:
                _exact(len(packets)<cap,'independent audit read cap')
                packets[qd]=(wire,q,role)
            row=dict(chart=spec.key,labels=spec.labels,query=qd,scope=q.scope,context=q.context,time=q.time,
                predicate=o.predicate,from_role=o.from_role,to_role=o.to_role,identity=o.identity,expected_anchor=r.anchor,expected_identity=r.identity,
                external_hkb_cue64_sha=_sha(encode(q.cue64)),cue_kind='external_hkb64_not_native_c',provenance=q.provenance)
            key=encode(row)
            if key not in indices:
                _exact(len(docs)<MAX_AUDIT*8,'bounded declaration inventory')
                indices[key]=len(docs);docs.append(row)
            if indices[key] not in refs:refs.append(indices[key])
        plan_refs.append(tuple(refs))
    return _jsonable(docs),_jsonable(plan_refs),packets

def _result_refs(x):
    kind=x['kind']
    if kind=='compact_mixed':return (*x['anchors'],*(r['source'] for r in x['rows']))
    if kind=='phase_rank':return (x['query_source'],*(r['source'] for r in x['rows']))
    if kind=='phase_pair':return (x.get('source'),)
    if kind=='multi_scope_phase':return (*x['reads'],*(a['source'] for a in x['atoms']))
    raise ValueError('unknown reissued diagnostic kind')

def review_current_g94(body,*,expected_body,namespace,plans,wire,max_reissue_reads,max_audit_reads):
    """Compare actual G94 reissue against separate bounded direct Frame audit.

    `expected_body` same-object fence is diagnostic only (not external current
    owner/cut authority); caller serializes access. No cached Frame or Map,
    no retained reference after call. Refusal publishes no partial metadata.
    """
    rc=rb=ac=ab=0
    def denied(reason):return Review('refused',reason,reissue_actual_calls=rc,reissue_actual_bytes=rb,audit_actual_calls=ac,audit_actual_bytes=ab)
    if type(body)is not KnowledgeBody or body is not expected_body or body._owner.namespace!=namespace:return denied('foreign_or_wrong_exact_owner')
    if type(wire)is not bytes or not 1<=len(wire)<=MAX_WIRE:return denied('invalid_wire_length')
    if type(max_reissue_reads)is not int or not 0<=max_reissue_reads<=MAX_AUDIT or type(max_audit_reads)is not int or not 0<=max_audit_reads<=MAX_AUDIT:return denied('invalid_explicit_caps')
    owner=body._owner;journal=len(body._journal)
    def guard():_exact(body._owner is owner and owner.namespace==namespace and len(body._journal)==journal,'current owner/source changed')
    try:
        # Keep audit cap separate and before *any* source I/O.
        declarations,plan_refs,packets=_inventory(plans,max_audit_reads)
        guard()
        rc=rb=None
        now=verify_geometry_advisory(body,namespace=namespace,plans=plans,wire=wire,max_reads=max_reissue_reads)
        # Exact stock verifier only returns matched result. If wire stale or
        # altered, its unsuccessful reissue cost is unavailable here (None). Never
        # turn missing receipts into claim of zero work.
        if now is None:return denied('current_reissue_mismatch')
        rc=now.batch.actual_calls;rb=now.batch.actual_source_bytes;guard()
        if now.status!='current_explicit_batch':return denied('stock_preflight_refused')
        doc=decode(now.wire,limit=MAX_WIRE)
        _exact(doc['version']=='goa.geometry-advisory.v1' and doc['namespace']==namespace and doc['status']==now.status,'wrong reissued wire schema')
        _exact(doc['declared_queries']==declarations and doc['declared_plan_refs']==plan_refs,'canonical typed query declaration mismatch')
        _exact(not now.source_authenticated and not now.execution_permitted and doc['source_authenticated'] is False and doc['execution_permitted'] is False,'unexpected source/execution authority')
        n=doc['native']
        _exact(n['status']=='not_admitted_cross_source_native_boundary' and all(n[k] is None for k in ('native_c_fingerprint','native_zap_pin','native_role_lease','physical_resonance_tick')) and n['source_association_verified'] is False and n['old_skill_current_positive'] is False,'unexpected native authority')
        _exact(rc<=max_reissue_reads and rc==doc['actual_source_calls'] and rb==doc['actual_source_bytes'],'reissue count mismatch')
        proofs=doc['source_proofs'];results=doc['results'];_exact(len(results)==len(plans) and len(proofs)<=now.batch.logical_calls,'wrong proof/result inventory')
        # Independent actual direct read of *declared* canonical inventory
        # (may include unread candidates; not all become result proofs).
        frame_map={}
        for qd,(packet,q,role) in packets.items():
            guard();f=body.read(packet);ac+=1;raw=f.wire();ab+=len(packet)+len(raw);guard()
            _exact(f.query_sha==qd and Receipt(packet,f).roles==role,'independent Frame query/role mismatch')
            fh=_sha(raw)
            frame_map.setdefault(fh,[]).append((qd,role,f))
        seen=set();roles=[]
        for i,x in enumerate(proofs):
            choices=frame_map.get(x['frame'],[])
            role=tuple(x['role'])
            hits=[(qd,f) for qd,r,f in choices if r==role and (x['query_sha'] is None or x['query_sha']==qd) and f.status==x['status'] and _jsonable(f.pins)==x['pins']]
            _exact(len(hits)==1,'source proof did not independently match exact Frame/role/pins')
            for pin in x['pins']:_exact(len(pin)==5 and type(pin[1])is int and all(type(pin[j])is str for j in (0,2,3,4)),'invalid five-part source pin')
            roles.append(role)
        for i,x in enumerate(results):
            _exact(x['declared_query_refs']==plan_refs[i],'plan-to-query order mismatch')
            declared_roles={packets[declarations[j]['query']][2] for j in plan_refs[i]}
            for ref in _result_refs(x):
                if ref is None:continue
                _exact(type(ref)is int and 0<=ref<len(proofs) and roles[ref] in declared_roles,'proof ref outside declared plan role')
                seen.add(ref)
            if x['kind']=='phase_rank':
                for row in x['rows']:
                    lo,hi,score=(row.get(k) for k in ('lower','upper','exact_score'))
                    _exact((lo is None and hi is None) or (type(lo) in (float,int) and type(hi) in (float,int) and math.isfinite(lo) and math.isfinite(hi) and lo<=hi),'bad current score interval')
                    if score is not None:_exact(lo is not None and hi is not None and lo-1e-8<=score<=hi+1e-8,'exact score outside reported interval')
            elif x['kind']=='compact_mixed':
                _exact(all(z['state'] is None or type(z['state'])is int and z['state'] in (-1,0,1) for z in x['rows']),'unrecognized tri-state membership')
        _exact(seen==set(range(len(proofs))),'unreferenced or missing source proof')
        guard()
        return Review('separate_current_geometry_diagnostic','no_cross_authority_binding',_sha(now.wire),len(declarations),len(proofs),len(results),tuple(x['status'] for x in results),tuple(roles),tuple(x['frame'] for x in proofs),len({x['external_hkb_cue64_sha'] for x in declarations}),sum(not any(q.cue64) for _,q,_ in packets.values()),rc,rb,ac,ab)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError) as e:
        return denied(str(e))
