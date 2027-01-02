"""Strict exact current causal-utility experiment proof (controlled authored HKB).

Explicit observed trial record, randomized assignment packet and current
action descriptor; causal randomization is experiment design, not inferred
from HKB source agreement. No action execution or target observation.
"""
from dataclasses import dataclass,field,replace
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode,LABELS
from .cross_space import RegionSpec,extract
from .exact_scope import exact_region_equal,exact_region_sha
from .task_utility_orientation import fit_utility,calibrate_utility,choose_action

RECORD=('trial_record','trial','observation')
ASSIGN=('assigned_action','trial','action')
CATALOG=('action_descriptor','catalog','action')
STATE=('task_state','query','state')
SCALE=np.array([.1,.1,.2,.2,.1,.1,.1,.1,.1,.1])

@dataclass(frozen=True)
class TrialRef:
    record:bytes
    assignment:bytes
    caller_group:int

@dataclass(frozen=True)
class ChoiceRef:
    state:bytes
    candidates:tuple[bytes,...]

@dataclass(frozen=True)
class UtilityProof:
    namespace:str
    support:tuple
    fit:tuple
    cal:tuple
    kind:str
    model_sha:str
    selected_kind:str
    cal_loss:float
    cal_gain:float
    proof_sha:str
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class UtilityResult:
    status:str
    proof:UtilityProof|None=None
    candidate_action:str|None=None
    action_ids:tuple=()
    utility_predictions:tuple=()
    source_roles:tuple=()
    source_pins:tuple=()
    decision_sha:str|None=None
    hkb_calls:int=0
    receipt_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

def _packet(raw,s,role):
    if type(raw)is not bytes:raise ValueError('exact packet')
    p=Query.parse(raw)
    if (p.scope,p.context,p.time)!=(s.scope,s.context,s.time)or len(p.orientations)!=1 or p.uncertain:raise ValueError('typed current context')
    o=p.orientations[0]
    if (o.predicate,o.from_role,o.to_role)!=role or o.confidence<=0:raise ValueError('typed current role')
    return p.wire(),o.identity

def _scope(specs,fit,cal):
    if type(specs)is not tuple or len(specs)!=3 or any(type(s)is not RegionSpec for s in specs)or len({s.key for s in specs})!=3:raise ValueError('complete explicit experiment')
    r,a,c=specs
    if (r.scope,r.context,r.time)!=(a.scope,a.context,a.time)or r.scope!=c.scope or r.time!=c.time or r.labels!=tuple(LABELS[:5])or a.labels!=tuple(LABELS[:1])or c.labels!=a.labels:raise ValueError('explicit experiment facet schema')
    if type(fit)is not tuple or type(cal)is not tuple or not fit or not cal or any(type(v)is not TrialRef or type(v.caller_group)is not int for v in(*fit,*cal)):raise ValueError('explicit FIT/CAL trial inventory')
    fg,cg={v.caller_group for v in fit},{v.caller_group for v in cal}
    if len(fg)<3 or len(cg)<2 or fg&cg:raise ValueError('independent groups')
    rp=[];ap=[];ids=[]
    for v in (*fit,*cal):
        p,i=_packet(v.record,r,RECORD);q,j=_packet(v.assignment,a,ASSIGN)
        if i!=j:raise ValueError('exact trial identity')
        rp.append(p);ap.append(q);ids.append(i)
    cp=tuple(_packet(v,c,CATALOG)[0]for v in c.packets)
    if len(set(ids))!=len(ids)or len(set(cp))!=len(cp)or len(cp)<2:raise ValueError('unique trial/catalog descriptors')
    for s,pp in ((r,rp),(a,ap),(c,cp)):
        if not set(pp)<=set(Query.parse(p).wire()for p in s.packets):raise ValueError('explicit packet scope')
    return replace(r,packets=tuple(sorted(rp))),replace(a,packets=tuple(sorted(ap))),replace(c,packets=tuple(sorted(cp)))

def _points(region):
    return {e.packet:(p,e)for p in region.points for e in p.evidence}

def _numeric(r,fit,cal):
    records,assignments,catalog=map(_points,r);actions={};rows=[];groups={};trial_ids=set();catalog_groups=set()
    for p,e in catalog.values():
        if p.identity in actions:raise ValueError('ambiguous catalog identity')
        actions[p.identity]=np.asarray(p.coordinate)/.2
        catalog_groups.update(pin[2]for pin in e.frame.pins)
    if len(actions)<2 or len({tuple(v)for v in actions.values()})!=len(actions):raise ValueError('ambiguous action descriptor')
    for t in (*fit,*cal):
        p,e=records[Query.parse(t.record).wire()];a,ae=assignments[Query.parse(t.assignment).wire()]
        if p.identity in trial_ids:raise ValueError('duplicate trial record')
        trial_ids.add(p.identity)
        g={pin[2]for pin in e.frame.pins};ag={pin[2]for pin in ae.frame.pins}
        if not g or g!=ag:raise ValueError('assignment/report source group mismatch')
        for k in g:
            if groups.setdefault(k,t.caller_group)!=t.caller_group:raise ValueError('actual group alias')
        row=np.asarray(p.coordinate)/SCALE
        if a.identity not in actions or np.max(abs(np.asarray(a.coordinate)/.2-actions[a.identity]))>1e-12 or np.max(abs(row[2:4]-actions[a.identity]))>1e-12:raise ValueError('observed assigned action descriptor mismatch')
        rows.append(row)
    if catalog_groups&set(groups):raise ValueError('catalog is not independent trial evidence')
    x=np.asarray(rows);g=np.asarray([t.caller_group for t in(*fit,*cal)]);n=len(fit)
    return x[:n],g[:n],x[n:],g[n:],actions,set(groups)|catalog_groups,trial_ids

def _fit_current(body,specs,fit,cal,kind):
    scope=_scope(specs,fit,cal);a=extract(body,scope);r=tuple(a.region(s.key)for s in scope);cost=dict(hkb_calls=a.hkb_calls,receipt_bytes=a.receipt_bytes)
    try:
        x,g,c,cg,actions,pins,ids=_numeric(r,fit,cal);
        def fit(k):
            mm=fit_utility(x[:,:2],x[:,2:4],x[:,4:6],x[:,8],g,k);ll,gg=calibrate_utility(mm,c[:,:2],c[:,2:4],c[:,4:6],c[:,8],cg);return mm,ll,gg
        if kind=='cal_selected':
            rot=fit('rotor');direct=fit('direct_context');m,loss,gain=rot if rot[1]<=.95*direct[1]else direct
        else:m,loss,gain=fit(kind)
    except (ValueError,TypeError,KeyError,np.linalg.LinAlgError):return r,None,None,None,None,None,None,cost
    return r,m,loss,gain,actions,pins,ids,cost

def _digest(namespace,r,m,loss,gain,policy,fit,cal):
    return sha256(encode(dict(version='goa.controlled-task-utility.v1',namespace=namespace,support=tuple(exact_region_sha(v)for v in r),model=m.digest,policy=policy,fit=tuple((sha256(v.record).hexdigest(),sha256(v.assignment).hexdigest(),v.caller_group)for v in fit),cal=tuple((sha256(v.record).hexdigest(),sha256(v.assignment).hexdigest(),v.caller_group)for v in cal),cal_loss=loss,cal_gain=gain))).hexdigest()

def acquire_utility(body,specs,fit,cal,kind='rotor'):
    if type(body)is not KnowledgeBody or kind not in ('rotor','direct_const','direct_context','cal_selected'):return UtilityResult('invalid_policy')
    journal=len(body._journal)
    try:r,m,loss,gain,actions,pins,ids,cost=_fit_current(body,specs,fit,cal,kind)
    except (ValueError,TypeError,AttributeError):return UtilityResult('invalid_scope')
    if len(body._journal)!=journal:return UtilityResult('owner_changed',**cost)
    if m is None:return UtilityResult('invalid_or_unobserved_assignment_support',**cost)
    if gain<.05:return UtilityResult('independent_cal_refused',**cost)
    p=UtilityProof(body._owner.namespace,r,fit,cal,kind,m.digest,m.kind,loss,gain,_digest(body._owner.namespace,r,m,loss,gain,kind,fit,cal))
    return UtilityResult('numeric_utility_model_only',p,**cost)

def choose_utility_current(body,proof,query):
    if type(body)is not KnowledgeBody or type(proof)is not UtilityProof or body._owner.namespace!=proof.namespace or type(query)is not ChoiceRef or type(query.candidates)is not tuple or len(query.candidates)<2 or len(set(query.candidates))!=len(query.candidates)or proof.kind not in ('rotor','direct_const','direct_context','cal_selected'):return UtilityResult('invalid_owner_proof')
    journal=len(body._journal)
    try:
        specs=tuple(r.spec for r in proof.support)
        if _scope(specs,proof.fit,proof.cal)!=specs:raise ValueError('exact scope')
        qspec=RegionSpec(specs[0].key+'-state',specs[0].scope,specs[0].context,specs[0].time,tuple(LABELS[:2]),(query.state,));p,origin=_packet(query.state,qspec,STATE)
        if origin in {_packet(v.record,specs[0],RECORD)[1]for v in(*proof.fit,*proof.cal)}:raise ValueError('query trial overlaps observed FIT/CAL')
        cp=tuple(_packet(v,specs[2],CATALOG)[0]for v in query.candidates)
        if not set(cp)<=set(specs[2].packets):raise ValueError('outside declared explicit catalog')
        r,m,loss,gain,actions,pins,ids,cost=_fit_current(body,specs,proof.fit,proof.cal,proof.kind)
    except (ValueError,TypeError,AttributeError):return UtilityResult('invalid_query_or_scope')
    if any(not exact_region_equal(a,b)for a,b in zip(proof.support,r,strict=True)):return UtilityResult('stale_local_support',**cost)
    if m is None or gain<.05 or (m.digest,m.kind,loss,gain,_digest(proof.namespace,r,m,loss,gain,proof.kind,proof.fit,proof.cal))!=(proof.model_sha,proof.selected_kind,proof.cal_loss,proof.cal_gain,proof.proof_sha):return UtilityResult('forged_or_changed_model',**cost)
    qa=extract(body,(qspec,));qr=qa.region(qspec.key);cost=dict(hkb_calls=cost['hkb_calls']+qa.hkb_calls,receipt_bytes=cost['receipt_bytes']+qa.receipt_bytes)
    pp=_points(qr).get(p);catalog=_points(r[2])
    if pp is None:return UtilityResult('state_not_observed',**cost)
    state,ev=pp
    if state.identity in ids or pins&{p[2]for p in ev.frame.pins}:return UtilityResult('state_not_independent',**cost)
    try:
        ac=tuple(catalog[k][0]for k in cp);aid=tuple(v.identity for v in ac)
        if len(set(aid))!=len(aid):raise ValueError('duplicate actual actions')
        av=np.asarray([actions[v]for v in aid]);x=np.asarray(state.coordinate)/.1;idx,score=choose_action(m,x[:2].reshape(1,2),x[2:4].reshape(1,2),av)
    except (ValueError,KeyError):return UtilityResult('candidate_not_observed',**cost)
    if len(body._journal)!=journal:return UtilityResult('owner_changed',**cost)
    value=tuple(map(float,score[0]));qroles=tuple(sorted(set(state.roles)|{role for v in ac for role in v.roles}));qpins=tuple(sorted(set(state.pins)|{pin for v in ac for pin in v.pins}));choice=aid[int(idx[0])];ordered=sorted(value);tie=ordered[-1]-ordered[-2]<=1e-10
    if tie:choice=None
    digest=sha256(encode(dict(version='goa.controlled-task-choice.v1',proof=proof.proof_sha,state=exact_region_sha(qr),actions=aid,utility=value,choice=choice,pins=qpins,roles=qroles))).hexdigest()
    return UtilityResult('numeric_tie_refused'if tie else'numeric_choice_only',candidate_action=choice,action_ids=aid,utility_predictions=value,source_roles=qroles,source_pins=qpins,decision_sha=digest,**cost)
