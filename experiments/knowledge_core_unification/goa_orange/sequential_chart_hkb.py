"""Strict actual HKB conditional second-read proof; no hidden target query."""
from dataclasses import dataclass,field,replace
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode
from .cross_space import RegionSpec,extract
from .exact_scope import exact_region_equal,exact_region_sha
from .multichart_hkb import MultiAnchor,MultiQuery,_matched,_groups
from .sequential_chart import fit_sequential,calibrate_sequential
from .benchmark_wisdm_interspace import weights

@dataclass(frozen=True)
class SequentialProof:
    namespace:str
    support:tuple
    fit:tuple
    cal:tuple
    method:str
    fraction:float
    model_sha:str
    gate:object
    first_qualified:bool
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class SequentialRow:
    status:str
    prediction:tuple=()
    second_requested:bool=False
    source_roles:tuple=()
    source_pins:tuple=()
    decision_sha:str|None=None
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class SequentialResult:
    status:str
    proof:SequentialProof|None=None
    rows:tuple=()
    support_calls:int=0
    first_calls:int=0
    second_calls:int=0
    receipt_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

def _packet(q,s):
    p=Query.parse(q)
    if (p.scope,p.context,p.time)!=(s.scope,s.context,s.time)or len(p.orientations)!=1 or p.uncertain or p.orientations[0].confidence<=0:raise ValueError('exact typed current query')
    o=p.orientations[0];return p.wire(),(o.predicate,o.from_role,o.to_role)

def _scope(specs,fit,cal):
    if type(specs)is not tuple or len(specs)!=3 or any(type(s)is not RegionSpec for s in specs)or len({s.key for s in specs})!=3 or len({(s.scope,s.time,s.labels)for s in specs})!=1:raise ValueError('explicit compatible charts')
    if type(fit)is not tuple or type(cal)is not tuple or not fit or not cal or any(type(v)is not MultiAnchor or type(v.caller_group)is not int for v in (*fit,*cal)):raise ValueError('support inventory')
    inv=(*fit,*cal);fg,cg={v.caller_group for v in fit},{v.caller_group for v in cal}
    if len({v.anchor for v in inv})!=len(inv)or fg&cg or len(fg)<4 or len(cg)<2:raise ValueError('independent source groups')
    roles=set();out=[]
    for s,k in zip(specs,('source_a','source_b','target'),strict=True):
        pp=[]
        for v in inv:
            p,role=_packet(getattr(v,k),s);pp.append(p);roles.add(role)
        if len(set(pp))!=len(pp)or not set(pp)<=set(Query.parse(p).wire()for p in s.packets):raise ValueError('exact scope')
        out.append(replace(s,packets=tuple(sorted(pp))))
    if len(roles)!=1:raise ValueError('role mismatch')
    return tuple(out)

def _fit_current(body,specs,fit,cal,method,fraction):
    scope=_scope(specs,fit,cal);a=extract(body,scope);r=tuple(a.region(s.key)for s in scope);cost=dict(support_calls=a.hkb_calls,receipt_bytes=a.receipt_bytes)
    inv=(*fit,*cal);ps=tuple(_matched(z,inv,k)for z,k in zip(r,('source_a','source_b','target'),strict=True))
    if any(v is None for v in ps)or any(len({v.identity for v in p})!=1 for p in zip(*ps,strict=True)):return r,None,None,False,cost
    g=np.asarray(_groups(tuple(zip(*ps,strict=True)),inv));n=len(fit)
    if set(g[:n])&set(g[n:])or len(set(g[:n]))<4 or len(set(g[n:]))<2:return r,None,None,False,cost
    A,B,Y=(np.asarray([p.coordinate for p in v])for v in ps)
    try:m=fit_sequential(A[:n],B[:n],Y[:n],g[:n]);gate=calibrate_sequential(m,A[n:],B[n:],Y[n:],g[n:],method,fraction)
    except (ValueError,np.linalg.LinAlgError):return r,None,None,False,cost
    w=weights(g[n:]);mean=weights(g[:n])@Y[:n];base=np.mean(((Y[n:]-mean)/m.target_scale)**2,axis=1);err=np.mean(((m.first.predict(A[n:])-Y[n:])/m.target_scale)**2,axis=1)
    first_good=bool(float(w@err)<=.95*max(float(w@base),1e-12))
    if gate.active:
        pick=gate.select(m,A[n:]);z=m.both(A[n:][pick],B[n:][pick]);weak=np.mean(((z-Y[n:][pick])/m.target_scale)**2,axis=1)
        if float(w[pick]@weak)>.95*max(float(w[pick]@base[pick]),1e-12):gate=replace(gate,active=False)
    return r,m,gate,first_good,cost

def acquire_sequential(body,specs,fit,cal,*,method='gain',fraction=.5):
    if type(body)is not KnowledgeBody or method not in ('gain','norm')or fraction not in (.5,.25,.75):return SequentialResult('invalid_policy')
    journal=len(body._journal)
    try:r,m,g,first,cost=_fit_current(body,specs,fit,cal,method,fraction)
    except (ValueError,TypeError,AttributeError,np.linalg.LinAlgError):return SequentialResult('invalid_or_unqualified_support')
    if len(body._journal)!=journal:return SequentialResult('owner_changed',**cost)
    if m is None:return SequentialResult('invalid_or_unqualified_support',**cost)
    p=SequentialProof(body._owner.namespace,r,fit,cal,method,fraction,m.digest,g,first)
    return SequentialResult('numeric_model_only',p,**cost)

def serve_sequential_current(body,proof,queries,*,max_second_reads=None):
    if type(body)is not KnowledgeBody or type(proof)is not SequentialProof or body._owner.namespace!=proof.namespace or type(queries)is not tuple or not queries or any(type(q)is not MultiQuery for q in queries)or len({q.anchor for q in queries})!=len(queries)or proof.method not in ('gain','norm')or proof.fraction not in (.5,.25,.75):return SequentialResult('invalid_owner_proof')
    if max_second_reads is not None and (type(max_second_reads)is not int or max_second_reads<0):return SequentialResult('invalid_second_read_cap')
    journal=len(body._journal)
    try:
        specs=tuple(r.spec for r in proof.support)
        if _scope(specs,proof.fit,proof.cal)!=specs or {q.anchor for q in queries}&{v.anchor for v in (*proof.fit,*proof.cal)}:raise ValueError('scope or query overlap')
        role=_packet(specs[0].packets[0],specs[0])[1]
        Akeys=[]
        for q in queries:
            p,ar=_packet(q.source_a,specs[0])
            if ar!=role:raise ValueError('wrong first query role')
            Akeys.append(p)
        if len(set(Akeys))!=len(Akeys):raise ValueError('duplicate first query')
        r,m,gate,first,cost=_fit_current(body,specs,proof.fit,proof.cal,proof.method,proof.fraction)
    except (ValueError,TypeError,AttributeError,np.linalg.LinAlgError):return SequentialResult('invalid_scope_or_query')
    if any(not exact_region_equal(a,b)for a,b in zip(proof.support,r,strict=True)):return SequentialResult('stale_support',**cost)
    if m is None or m.digest!=proof.model_sha or gate!=proof.gate or first!=proof.first_qualified:return SequentialResult('forged_or_changed_model',**cost)
    return _serve_requalified(body,proof,queries,max_second_reads,journal,specs,role,Akeys,r,m,first,cost,
        lambda A: (gate.select(m,A),m.score(A,gate.method)))

def _serve_requalified(body,proof,queries,max_second_reads,journal,specs,role,Akeys,r,m,first,cost,score_selection):
    """Private common serving path; callers must first requalify exact support."""
    # First actual source extraction only. For unselected rows even B packet
    # bytes are not parsed; no dependency or role authority is claimed for B.
    a=extract(body,(replace(specs[0],packets=tuple(Akeys)),));ar=a.region(specs[0].key);cost.update(first_calls=a.hkb_calls,receipt_bytes=cost['receipt_bytes']+a.receipt_bytes)
    sg={pin[2]for rr in r for pp in rr.points for pin in pp.pins};support=tuple(exact_region_sha(rr)for rr in r);aps={p.anchor:p for p in ar.points};rows=[];selected=[];p_by={};bkeys=[]
    for q,pkey in zip(queries,Akeys,strict=True):
        p=aps.get(q.anchor)
        if p is None or pkey not in {e.packet for e in p.evidence}or sg&{v[2]for v in p.pins}:rows.append(SequentialRow('first_not_observed_or_independent'));continue
        p_by[q.anchor]=p
        eligible,score=score_selection(np.asarray([p.coordinate]))
        if eligible[0]:
            selected.append((len(rows),q,float(score[0])));rows.append(None)
        else:
            rows.append(_row(proof,support,(p,),m.first.predict(p.coordinate),False)if first else SequentialRow('single_cal_refused'))
    # Hard cap is applied to source-only scores BEFORE parsing second
    # packets, so rejected/budget-excluded rows do not depend on B.
    if max_second_reads is not None:
        selected=sorted(selected,key=lambda v:(-v[2],v[1].anchor))
        for i,q,_ in selected[max_second_reads:]:
            p=p_by[q.anchor];rows[i]=_row(proof,support,(p,),m.first.predict(p.coordinate),False)if first else SequentialRow('single_cal_refused')
        selected=selected[:max_second_reads]
    valid=[]
    for i,q,_ in selected:
        try:
            bp,rr=_packet(q.source_b,specs[1])
            if rr!=role:raise ValueError('wrong second role')
        except (ValueError,TypeError,AttributeError):rows[i]=SequentialRow('invalid_selected_second',second_requested=True);continue
        valid.append((i,q,bp));bkeys.append(bp)
    selected=valid
    if len(set(bkeys))!=len(bkeys):return SequentialResult('duplicate_selected_second',**cost)
    if selected:
        b=extract(body,(replace(specs[1],packets=tuple(bkeys)),));br=b.region(specs[1].key);cost.update(second_calls=b.hkb_calls,receipt_bytes=cost['receipt_bytes']+b.receipt_bytes);bps={p.anchor:p for p in br.points}
        for i,q,k in selected:
            x=p_by[q.anchor];v=bps.get(q.anchor)
            if v is None or k not in {e.packet for e in v.evidence}or v.identity!=x.identity or sg&{p[2]for p in v.pins}:rows[i]=SequentialRow('selected_second_not_observed_or_independent',second_requested=True)
            else:rows[i]=_row(proof,support,(x,v),m.both(np.asarray(x.coordinate),np.asarray(v.coordinate)),True)
    if len(body._journal)!=journal:return SequentialResult('owner_changed',**cost)
    return SequentialResult('numeric_forecasts_only',rows=tuple(rows),**cost)

def _row(proof,support,p,y,second):
    roles=tuple(sorted({v for x in p for v in x.roles}));pins=tuple(sorted({v for x in p for v in x.pins}));pred=tuple(map(float,y))
    digest=sha256(encode(dict(version='goa.sequential-source.v1',namespace=proof.namespace,model=proof.model_sha,support=support,query=tuple((x.anchor,tuple((e.key,sha256(e.frame.wire()).hexdigest())for e in x.evidence))for x in p),roles=roles,pins=pins,prediction=pred))).hexdigest()
    return SequentialRow('numeric_forecast_only',pred,second,roles,pins,digest)
