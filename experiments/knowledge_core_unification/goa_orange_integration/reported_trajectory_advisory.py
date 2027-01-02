"""Versioned external source-current ordered metric trajectory diagnostic.

Independent actual endpoint rereads retain full per-group evidence and
recompute exact rational displacement, not graph/semantic composition.
"""
from dataclasses import dataclass,field,asdict
from hashlib import sha256
from fractions import Fraction
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode,decode
from ..goa_orange.current_report_trajectory import current_report_trajectories,_capture_current_report_trajectories,_paths
from ..goa_orange.current_report_relation_atlas import _scope,read_report_endpoint,ReportEndpointRequest
from ..goa_orange.current_report_availability import VALID

VERSION='goa.reported-trajectory-advisory.v1'
CAPTURED_VERSION='goa.captured-reported-trajectory-advisory.v1'
_COUNTS=('hkb_calls','event_checks','raw_source_reads','frame_bytes','raw_source_bytes')

def _require(ok,message):
    if not ok:raise ValueError(message)
def _sha(v):return sha256(encode(v)).hexdigest()
def _is_sha(v):return type(v)is str and len(v)==64 and all(c in '0123456789abcdef'for c in v)
def _counts(r):return {k:getattr(r,k)for k in _COUNTS}
def _sum_counts(rs):return {k:sum(r[k]for r in rs)for k in _COUNTS}
def _manifest(r):
    q=Query.parse(r.packet);o=q.orientations[0];wire=q.wire()
    return dict(context=r.context,event=r.event,target_identity=r.target_identity,labels=r.labels,query=wire.hex(),
        query_sha=sha256(wire).hexdigest(),scope=q.scope,time=q.time,predicate=o.predicate,from_role=o.from_role,to_role=o.to_role,
        input_identity=o.identity,provenance=q.provenance,external_hkb_cue64_sha=_sha(q.cue64),cue_kind='external_hkb64_not_native_c')
def _request_manifest(d):return {k:d[k]for k in ('context','event','target_identity','labels','query')}
def _clean_edge(r):
    d=asdict(r);d.pop('elapsed_ms');return d
def _clean_path(r):
    d=asdict(r)
    for z in (*d['independent_edges'],d['direct_endpoints']):z.pop('elapsed_ms')
    return d

def _pins(z):
    _require(type(z)in (tuple,list),'invalid trajectory pin table')
    out=tuple(tuple(v)for v in z)
    _require(all(len(p)==5 and type(p[0])is str and type(p[1])is int and p[1]>=0 and type(p[2])is str and _is_sha(p[3])and _is_sha(p[4])for p in out)and len(set(out))==len(out),'invalid trajectory pin')
    return out

def _finite(v,d):
    _require(type(v)in (tuple,list)and len(v)==d and all(type(x)in (int,float)and np.isfinite(x)and abs(x)<=1e12 for x in v),'invalid trajectory coordinates')
    return tuple(map(float,v))

def _tuple(v):return tuple(v)
def _exact_equal(a,b):return encode(a)==encode(b) # preserve signed zeros

def _audit_endpoint(row,decl,namespace):
    _require(row['context']==decl['context'],'trajectory endpoint context mismatch')
    cost=row['cost'];_require(set(cost)==set(_COUNTS)and all(type(v)is int and v>=0 for v in cost.values()),'invalid endpoint accounting')
    rec=row['receipt'];vals=row['values'];status=row['status'];failure=row['refused_frame']
    if rec is None:
        _require(status not in VALID and not vals,'unqualified endpoint claims group values')
        if cost['hkb_calls']:
            _require(type(failure)is dict and failure['query_sha']==decl['query_sha']and _is_sha(failure['frame_sha'])and type(failure['status'])is str,'missing actual refused Frame diagnostic')
            fp=_pins(failure['pins']);text=failure.get('frame_wire',row.get('captured_frame_wire'))
            _require(type(text)is str and len(text)<=2<<20,'bounded refused Frame wire')
            wire=bytes.fromhex(text);frame=decode(wire,1<<20)
            _require(wire.hex()==text and encode(frame)==wire and sha256(wire).hexdigest()==failure['frame_sha']and
                frame['query_sha']==failure['query_sha']and frame['status']==failure['status']and _pins(frame['pins'])==fp and
                failure['frame_bytes']==len(bytes.fromhex(decl['query']))+len(wire),'refused Frame diagnostic binding mismatch')
        else:_require(failure is None,'unread endpoint claims Frame')
        return {},{}
    _require(status in VALID and failure is None and rec['context']==decl['context']and rec['event']==decl['event']and
        rec['query_sha']==decl['query_sha']and _is_sha(rec['frame_sha'])and rec['source_authenticated']is False,'invalid current endpoint receipt')
    if status=='endpoint_unavailable':
        _require(cost['hkb_calls']==1 and cost['event_checks']==cost['raw_source_reads']==cost['raw_source_bytes']==0,'unavailable endpoint source count mismatch')
        _require(rec['source_status']=='unknown'and not rec['groups']and not rec['all_pins']and not vals and rec['reported_binding_sha']==''and rec['reported_value_disagreement']is False,'unavailable endpoint claims evidence')
        expected=_sha(dict(version='goa.report-endpoint-unavailable.v1',namespace=namespace,context=decl['context'],event=decl['event'],
            query=rec['query_sha'],frame=rec['frame_sha'],source_status='unknown',target_identity=decl['target_identity'],labels=decl['labels']))
        _require(rec['binding_sha']==expected,'unavailable endpoint binding mismatch');return {},{}
    _require(rec['source_status']in ('observed','insufficient_evidence')and _is_sha(rec['reported_binding_sha'])and type(rec['reported_value_disagreement'])is bool,
        'invalid observed endpoint receipt')
    _require(cost['hkb_calls']==1 and cost['event_checks']==1 and cost['raw_source_reads']==len(rec['all_pins']),'observed endpoint raw source count mismatch')
    groups={};all_pins=[];admitted={};coords={}
    for g in rec['groups']:
        group=g['group'];pins=_pins(g['pins'])
        _require(type(group)is str and group not in groups and pins and all(v[2]==group for v in pins),'invalid endpoint witness group')
        groups[group]=g;all_pins.extend(pins)
        if g['status']=='admitted_report':
            _require(_is_sha(g['raw_value_sha'])and _is_sha(g['coordinate_sha'])and _is_sha(g['binding_sha']),'invalid admitted raw report binding')
            admitted[group]=g
        else:_require(g['status']in ('unsupported_spatial_source','missing_requested_facet','within_group_value_conflict')and
            g['raw_value_sha']is None and g['coordinate_sha']is None and g['binding_sha']is None,'excluded report claims numeric evidence')
    _require(tuple(groups)==tuple(sorted(groups))and tuple(sorted(all_pins))==tuple(sorted(_pins(rec['all_pins'])))and len(set(all_pins))==len(all_pins),'endpoint exact source union mismatch')
    d=2*len(decl['labels'])
    for group,values,binding in vals:
        _require(group in admitted and group not in coords,'foreign or repeated endpoint group coordinate')
        g=admitted[group];v=_finite(values,d);coords[group]=v
        xsha=sha256(np.asarray(v,dtype='<f8').tobytes()).hexdigest()
        expected=_sha(dict(version='goa.report-endpoint-group.v1',namespace=namespace,query=rec['query_sha'],event=decl['event'],identity=decl['target_identity'],
            group=group,pins=g['pins'],labels=decl['labels'],raw_value=g['raw_value_sha'],coordinate=xsha))
        _require(xsha==g['coordinate_sha']and binding==g['binding_sha']==expected,'endpoint coordinate/source group binding mismatch')
    _require(tuple(coords)==tuple(admitted)and (status=='reported_endpoint_only')==bool(coords),'endpoint admitted coordinate inventory mismatch')
    expected=_sha(dict(version='goa.report-endpoint.v1',namespace=namespace,context=decl['context'],event=decl['event'],query=rec['query_sha'],
        frame=rec['frame_sha'],source_status=rec['source_status'],reported_binding=rec['reported_binding_sha'],groups=rec['groups'],pins=rec['all_pins'],
        reported_value_disagreement=rec['reported_value_disagreement']))
    _require(rec['binding_sha']==expected,'endpoint receipt binding mismatch')
    return coords,{g:_pins(z['pins'])for g,z in admitted.items()}

def _pair_exact(a,b,groups,coords,d):
    return tuple(sum((Fraction(coords[b][g][j])-Fraction(coords[a][g][j])for g in groups),Fraction(0))/len(groups)for j in range(d))
def _round(z,a,b):return tuple(map(float,z))if a<b else tuple(-float(-v)for v in z)
def _edge(a,b,entries,coords,pins,minimum,d):
    rr=entries[a],entries[b];cost=_sum_counts(tuple(r['cost']for r in rr));base=dict(status='',displacement=(),actual_groups=(),source_pins=(),
        endpoint_bindings=(),aggregate_status=(),reported_value_disagreement=(),decision_sha=None,**cost,source_authenticated=False,execution_permitted=False)
    issue=next((r['status']for r in rr if r['status']not in VALID),None)
    if issue is not None:return dict(base,status=issue),None
    x,y=(r['receipt']for r in rr);bindings=(x['binding_sha'],y['binding_sha']);statuses=(x['source_status'],y['source_status']);disagree=(x['reported_value_disagreement'],y['reported_value_disagreement'])
    base.update(endpoint_bindings=bindings,aggregate_status=statuses,reported_value_disagreement=disagree)
    if not coords[a]or not coords[b]:return dict(base,status='insufficient_complete_endpoints'),None
    groups=tuple(sorted(set(coords[a])&set(coords[b])))
    if len(groups)<minimum:return dict(base,status='insufficient_shared_actual_groups',actual_groups=groups),None
    z=_pair_exact(a,b,groups,coords,d);rounded=_round(z,a,b);p=tuple((g,pins[a][g],pins[b][g])for g in groups)
    decision=_sha(dict(version='goa.current-reported-relation.v1',left=a,right=b,bindings=bindings,groups=groups,pins=p,
        displacement=rounded,source_status=statuses,disagreement=disagree))
    return dict(base,status='reported_numeric_candidate_only',displacement=rounded,actual_groups=groups,source_pins=p,decision_sha=decision),z

def _expected_path(path,decl,entries,coords,pins,namespace,minimum,d):
    reqsha=_sha(dict(version='goa.explicit-reported-trajectory-request.v1',namespace=namespace,minimum=minimum,ordered_endpoints=tuple(_request_manifest(decl[c])for c in path)))
    edges=tuple(_edge(a,b,entries,coords,pins,minimum,d)for a,b in zip(path[:-1],path[1:],strict=True))
    direct,exact_direct=_edge(path[0],path[-1],entries,coords,pins,minimum,d)
    naive=();independent=None
    if all(z is not None for _,z in edges):
        naive=tuple(float(sum((Fraction(r['displacement'][j])for r,_ in edges),Fraction(0)))for j in range(d))
        independent=tuple(sum((z[j]for _,z in edges),Fraction(0))for j in range(d))
    rr=tuple(entries[c]for c in path)
    base=dict(status='',path=path,common_groups=(),common_source_pins=(),endpoint_bindings=(),
        endpoint_statuses=tuple((c,r['status'],r['receipt']['binding_sha']if r['receipt']else None)for c,r in zip(path,rr,strict=True)),
        source_status=(),reported_disagreement=(),same_group_steps=(),displacement=(),independent_edges=tuple(r for r,_ in edges),
        naive_step_sum=naive,independent_exact_sum=tuple(map(float,independent))if independent is not None else(),rounded_common_step_sum=(),
        independent_exact_equal_to_common=None,direct_exact_equal_to_common=None,direct_endpoints=direct,explicit_request_sha=reqsha,decision_sha=None,
        source_authenticated=False,execution_permitted=False)
    if any(r['status']not in VALID for r in rr):return dict(base,status='path_endpoint_refused')
    bindings=tuple(r['receipt']['binding_sha']for r in rr);statuses=tuple(r['receipt']['source_status']for r in rr)
    disagree=tuple(r['receipt']['reported_value_disagreement']for r in rr)
    common=tuple(sorted(set.intersection(*(set(coords[c])for c in path))))
    p=tuple((g,tuple((c,pins[c][g])for c in path))for g in common)
    base.update(common_groups=common,common_source_pins=p,endpoint_bindings=bindings,source_status=statuses,reported_disagreement=disagree)
    if len(common)<minimum:return dict(base,status='insufficient_common_actual_groups')
    exact=tuple(_pair_exact(a,b,common,coords,d)for a,b in zip(path[:-1],path[1:],strict=True))
    total=tuple(sum((z[j]for z in exact),Fraction(0))for j in range(d));end=_pair_exact(path[0],path[-1],common,coords,d)
    _require(total==end,'independent exact common group telescope mismatch')
    steps=tuple(_round(z,a,b)for z,a,b in zip(exact,path[:-1],path[1:],strict=True));delta=_round(total,path[0],path[-1])
    rounded=tuple(float(sum((Fraction(z[j])for z in steps),Fraction(0)))for j in range(d))
    decision=_sha(dict(version='goa.explicit-reported-trajectory.v1',request=reqsha,path=path,bindings=bindings,source_status=statuses,disagreement=disagree,
        common_groups=common,pins=p,same_group_steps=steps,displacement=delta))
    return dict(base,status='reported_common_group_trajectory_only',same_group_steps=steps,displacement=delta,rounded_common_step_sum=rounded,
        independent_exact_equal_to_common=independent==total if independent is not None else None,direct_exact_equal_to_common=exact_direct==total if exact_direct is not None else None,
        decision_sha=decision)

def _verify_captured_endpoint_frame(row,decl):
    text=row.get('captured_frame_wire');cost=row['cost'];rec=row['receipt'];failure=row['refused_frame']
    if not cost['hkb_calls']:
        _require(text is None and rec is None and failure is None,'unread captured endpoint claims Frame')
        return
    _require(cost['hkb_calls']==1 and type(text)is str and len(text)<=2<<20,'bounded captured actual Frame wire')
    wire=bytes.fromhex(text);frame=decode(wire,1<<20)
    _require(text==wire.hex()and encode(frame)==wire and frame['query_sha']==decl['query_sha']and
        cost['frame_bytes']==len(bytes.fromhex(decl['query']))+len(wire),'captured actual Frame canonical query/bytes mismatch')
    frame_sha=sha256(wire).hexdigest();pins=_pins(frame['pins'])
    if rec is not None:
        _require(failure is None and rec['frame_sha']==frame_sha and rec['query_sha']==frame['query_sha']and
            rec['source_status']==frame['status']and _pins(rec['all_pins'])==pins,'captured actual Frame differs from endpoint receipt')
    else:
        _require(failure is not None and failure['frame_sha']==frame_sha and failure['query_sha']==frame['query_sha']and
            failure['status']==frame['status']and _pins(failure['pins'])==pins,'captured refused Frame differs from endpoint diagnostic')

def verify_trajectory_document(doc,namespace,requests,paths,min_groups,mode,max_reads):
    return _verify_trajectory_document(doc,namespace,requests,paths,min_groups,mode,max_reads,captured=False)

def verify_captured_trajectory_document(doc,namespace,requests,paths,min_groups,mode,max_reads):
    """Same independent arithmetic and source receipt checks, one actual
    endpoint source acquisition (not independent second HKB acquisition)."""
    return _verify_trajectory_document(doc,namespace,requests,paths,min_groups,mode,max_reads,captured=True)

def _verify_trajectory_document(doc,namespace,requests,paths,min_groups,mode,max_reads,captured):
    """Independent structural/source-receipt and rational arithmetic audit.

    This is detached ordinary validation, not a malicious-Python sandbox.
    Actual source reads are separately reissued by the issuer.
    """
    _require(doc['version']==(CAPTURED_VERSION if captured else VERSION)and doc['namespace']==namespace and doc['mode']==mode and doc['min_groups']==min_groups and doc['max_reads']==max_reads and
        doc['source_authenticated']is False and doc['factual_composition_verified']is False and doc['target_candidate_authorized']is False and doc['execution_permitted']is False,
        'trajectory advisory contract mismatch')
    if captured:
        _require(doc['source_acquisition']=='single_captured_stock_read'and doc['independent_source_reread']is False,
            'captured trajectory source acquisition claim mismatch')
    declared=tuple(_manifest(r)for r in requests)
    _require(_exact_equal(doc['declared_endpoints'],declared)and _exact_equal(doc['paths'],paths),'trajectory explicit typed ordered request mismatch')
    by={r.context:r for r in requests};keys=_paths(paths,by);decl={z['context']:z for z in declared}
    batch=doc['batch_counts'];audit=doc['independent_endpoint_counts'];extra=doc['refused_frame_counts'];total=doc['total_counts']
    for z in (batch,audit,extra,total):_require(set(z)==set(_COUNTS)and all(type(v)is int and v>=0 for v in z.values()),'invalid trajectory source counts')
    _require(total==_sum_counts((batch,audit,extra))and total['hkb_calls']<=max_reads,'trajectory actual aggregate source counts mismatch')
    if captured:
        capcounts=doc['captured_endpoint_counts'];_require(set(capcounts)==set(_COUNTS)and all(type(v)is int and v>=0 for v in capcounts.values())and
            not any(audit.values())and not any(extra.values()),'captured trajectory duplicated source acquisition claim')
    if doc['status']!='reported_trajectory_batch_only':
        _require(not doc['endpoints']and not doc['trajectories']and not audit['hkb_calls']and not extra['hkb_calls']and
            (not captured or not any(capcounts.values())),'refused trajectory batch claims endpoint evidence')
        return False
    rows=doc['endpoints'];_require(tuple(r['context']for r in rows)==keys,'trajectory endpoint current inventory mismatch')
    entries={r['context']:r for r in rows};coords={};pins={}
    for c in keys:
        coords[c],pins[c]=_audit_endpoint(entries[c],decl[c],namespace)
        if captured:_verify_captured_endpoint_frame(entries[c],decl[c])
    if captured:
        _require(capcounts==_sum_counts(tuple(r['cost']for r in rows))==batch,'captured endpoint actual source counts mismatch')
    else:_require(audit==_sum_counts(tuple(r['cost']for r in rows))and batch==audit,'independent actual endpoint read accounting differs from CSA42')
    fallback=tuple(r['refused_frame']for r in rows if r['refused_frame']is not None)
    if not captured:_require(extra==dict(hkb_calls=len(fallback),event_checks=0,raw_source_reads=0,frame_bytes=sum(v['frame_bytes']for v in fallback),raw_source_bytes=0),'refused Frame extra source accounting mismatch')
    d=2*len(requests[0].labels)
    expected=tuple(_expected_path(p,decl,entries,coords,pins,namespace,min_groups,d)for p in paths)
    _require(_exact_equal(doc['trajectories'],expected),'independent trajectory exact source/telescope mismatch')
    return all(z['status']=='reported_common_group_trajectory_only'for z in expected)

@dataclass(frozen=True)
class ReportedTrajectoryAdvisory:
    status:str
    wire:bytes
    actual_source_calls:int
    actual_source_bytes:int
    external_geometry_only:bool=field(default=True,init=False)
    source_authenticated:bool=field(default=False,init=False)
    factual_composition_verified:bool=field(default=False,init=False)
    target_candidate_authorized:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def issue_reported_trajectory_advisory(body,*,namespace,requests,paths,min_groups=2,mode='integer_cached',max_reads=192):
    _require(type(body)is KnowledgeBody and type(namespace)is str and type(max_reads)is int and 1<=max_reads<=192,
        'explicit trajectory owner and bounded actual HKB quota')
    _require(type(requests)is tuple and 1<=len(requests)<=64 and all(type(r)is ReportEndpointRequest and type(r.packet)is bytes for r in requests)and
        sum(len(r.packet)for r in requests)<=16<<20,'bounded typed endpoint declarations')
    _scope(requests);by={r.context:r for r in requests};keys=_paths(paths,by)
    _require(type(min_groups)is int and body._minimum<=min_groups<=64 and mode in ('integer_cached','integer','direct'),'explicit trajectory read policy')
    owner=body._owner;epoch=len(body._journal)
    def guard():_require(body._owner is owner and len(body._journal)==epoch,'external source changed during reported trajectory')
    zero={k:0 for k in _COUNTS}
    # Reserve worst-case 3 HKB calls per endpoint: stock trajectory, audit
    # actual endpoint, and explicit refusal Frame read only if necessary.
    if 3*len(keys)>max_reads:
        status='trajectory_advisory_read_budget_refused';batch=zero;audit=zero;extra=zero;rows=();trajectories=()
    else:
        z=current_report_trajectories(body,namespace,requests,paths,min_groups=min_groups,mode=mode);guard()
        status=z.status;batch=_counts(z);rows=[];extra=dict(zero)
        if status=='reported_trajectory_batch_only':
            for c in keys:
                r=read_report_endpoint(body,namespace,by[c],allow_unavailable=True);guard();failure=None
                if r.receipt is None and r.hkb_calls:
                    q=Query.parse(by[c].packet);wire=q.wire();f=body.read(wire);guard();fw=f.wire();guard()
                    failure=dict(query_sha=f.query_sha,frame_sha=sha256(fw).hexdigest(),status=f.status,pins=f.pins,frame_wire=fw.hex(),
                        frame_bytes=len(wire)+len(fw))
                    extra['hkb_calls']+=1;extra['frame_bytes']+=failure['frame_bytes']
                rows.append(dict(context=c,status=r.status,receipt=None if r.receipt is None else asdict(r.receipt),values=r.values,cost=_counts(r),refused_frame=failure))
        audit=_sum_counts(tuple(r['cost']for r in rows));trajectories=tuple(_clean_path(v)for v in z.results)
    total=_sum_counts((batch,audit,extra));doc=dict(version=VERSION,namespace=namespace,status=status,min_groups=min_groups,mode=mode,max_reads=max_reads,
        declared_endpoints=tuple(_manifest(r)for r in requests),paths=paths,endpoints=tuple(rows),trajectories=trajectories,
        batch_counts=batch,independent_endpoint_counts=audit,refused_frame_counts=extra,total_counts=total,
        native=dict(status='not_admitted_cross_source_native_boundary',native_c_fingerprint=None,native_zap_pin=None,native_role_lease=None,
            physical_resonance_tick=None,source_association_verified=False,old_skill_current_positive=False),
        source_authenticated=False,factual_composition_verified=False,target_candidate_authorized=False,execution_permitted=False)
    # Normalize through the same bounded canonical JSON encoding used on
    # cold verification; no nondeterministic elapsed times are serialized.
    verify_trajectory_document(doc,namespace,requests,paths,min_groups,mode,max_reads);guard()
    wire=encode(doc);_require(len(wire)<=8<<20,'bounded reported trajectory advisory wire')
    return ReportedTrajectoryAdvisory(status,wire,total['hkb_calls'],total['frame_bytes']+total['raw_source_bytes'])

def verify_reported_trajectory_advisory(body,*,wire,**kwargs):
    _require(type(wire)is bytes and 1<=len(wire)<=8<<20,'bounded reported trajectory advisory wire')
    now=issue_reported_trajectory_advisory(body,**kwargs);return now if now.wire==wire else None


def issue_captured_reported_trajectory_advisory(body,*,namespace,requests,paths,min_groups=2,mode='integer_cached',max_reads=64):
    """Opt-in one actual source acquisition, independent numeric/audit check.

    No callers supply captured data; the exact stock capture is consumed
    within the same owner/journal fence. Existing N56 reread stays unchanged.
    """
    _require(type(body)is KnowledgeBody and type(namespace)is str and type(max_reads)is int and 1<=max_reads<=64,
        'explicit captured trajectory owner and bounded HKB quota')
    _require(type(requests)is tuple and 1<=len(requests)<=64 and all(type(r)is ReportEndpointRequest and type(r.packet)is bytes for r in requests)and
        sum(len(r.packet)for r in requests)<=16<<20,'bounded typed endpoint declarations')
    _scope(requests);by={r.context:r for r in requests};keys=_paths(paths,by)
    _require(type(min_groups)is int and body._minimum<=min_groups<=64 and mode in ('integer_cached','integer','direct'),'explicit captured trajectory policy')
    owner=body._owner;epoch=len(body._journal)
    def guard():_require(body._owner is owner and len(body._journal)==epoch,'external source changed during captured trajectory')
    zero={k:0 for k in _COUNTS};rows=[]
    if len(keys)>max_reads:
        status='trajectory_advisory_read_budget_refused';batch=zero;trajectories=()
    else:
        capture=_capture_current_report_trajectories(body,namespace,requests,paths,min_groups=min_groups,mode=mode);guard()
        z=capture.batch;status=z.status;batch=_counts(z)
        if status=='reported_trajectory_batch_only':
            _require(tuple(c for c,r in capture.endpoints)==keys,'captured actual trajectory endpoint inventory mismatch')
            for c,got in capture.endpoints:
                r=got.read;fw=got.frame_wire;failure=None
                if r.receipt is None and fw is not None:
                    f=decode(fw,1<<20)
                    failure=dict(query_sha=f['query_sha'],frame_sha=sha256(fw).hexdigest(),status=f['status'],pins=f['pins'],
                        frame_bytes=r.frame_bytes)
                rows.append(dict(context=c,status=r.status,receipt=None if r.receipt is None else asdict(r.receipt),values=r.values,cost=_counts(r),
                    refused_frame=failure,captured_frame_wire=None if fw is None else fw.hex()))
        trajectories=tuple(_clean_path(v)for v in z.results)
    capcounts=_sum_counts(tuple(r['cost']for r in rows))
    doc=dict(version=CAPTURED_VERSION,namespace=namespace,status=status,min_groups=min_groups,mode=mode,max_reads=max_reads,
        declared_endpoints=tuple(_manifest(r)for r in requests),paths=paths,endpoints=tuple(rows),trajectories=trajectories,
        batch_counts=batch,captured_endpoint_counts=capcounts,independent_endpoint_counts=zero,refused_frame_counts=zero,total_counts=batch,
        source_acquisition='single_captured_stock_read',independent_source_reread=False,
        native=dict(status='not_admitted_cross_source_native_boundary',native_c_fingerprint=None,native_zap_pin=None,native_role_lease=None,
            physical_resonance_tick=None,source_association_verified=False,old_skill_current_positive=False),
        source_authenticated=False,factual_composition_verified=False,target_candidate_authorized=False,execution_permitted=False)
    verify_captured_trajectory_document(doc,namespace,requests,paths,min_groups,mode,max_reads);guard()
    wire=encode(doc);_require(len(wire)<=8<<20,'bounded captured reported trajectory advisory wire')
    return ReportedTrajectoryAdvisory(status,wire,batch['hkb_calls'],batch['frame_bytes']+batch['raw_source_bytes'])


def verify_captured_reported_trajectory_advisory(body,*,wire,**kwargs):
    _require(type(wire)is bytes and 1<=len(wire)<=8<<20,'bounded captured reported trajectory advisory wire')
    now=issue_captured_reported_trajectory_advisory(body,**kwargs);return now if now.wire==wire else None
