"""Exact bounded current-epoch HKB composition geometry sharing; detached."""
from dataclasses import asdict,replace
import hashlib,json
from collections import Counter
from ..hkb.contract import encode
from ..purple_hkb_proof_dag_jan01.paths import Session,Step,Chain,Batch,Branch,Failure,Outcome
from . import composed_palette as cp
from .source_calibration import read as calibrated_read

MAX_ROUTE_PROBES=32;MAX_ROUTE_PATHS=16;MAX_ROUTE_EDGES=64
class RouteBudget(ValueError):pass

def _route(batch,chain,expected,probe_table,flat_postings):
 """Reconstruct exact single-route DAG from complete epoch-bound shared probes."""
 request=hashlib.sha256(encode([(asdict(chain),),MAX_ROUTE_PROBES,MAX_ROUTE_PATHS,MAX_ROUTE_EDGES,batch.epoch,batch.namespace])).hexdigest()
 unique={};edges={};used=0;alive=[Branch((chain.start,),())];failures=[];ambiguous=False
 try:
  for i,step in enumerate(chain.steps):
   nexts=[]
   for b in alive:
    key=step.key(b.endpoints[-1]);p=probe_table.get(key)
    if p is None:raise ValueError('incomplete shared probe inventory')
    used+=1
    if key not in unique:
     if len(unique)>=MAX_ROUTE_PROBES:raise RouteBudget
     unique[key]=p
     for e in p.edges:
      if e.id not in edges:
       if len(edges)>=MAX_ROUTE_EDGES:raise RouteBudget
       edges[e.id]=e
    if p.status=='ambiguous':
     ambiguous=True;failures.append(Failure(b.endpoints,i,'ambiguous',p.id))
    elif p.status!='observed':failures.append(Failure(b.endpoints,i,p.status,p.id))
    for e in p.edges:
     nexts.append(Branch(b.endpoints+(e.target,),b.edges+(e.id,)))
     if len(nexts)+len(failures)>MAX_ROUTE_PATHS:raise RouteBudget
    if len(failures)>MAX_ROUTE_PATHS:raise RouteBudget
   alive=nexts
   if not alive:break
 except RouteBudget:return Batch('budget',batch.epoch,batch.namespace,request)
 status='ambiguous' if ambiguous or len(alive)>1 else 'composed_candidate' if len(alive)==1 and not failures else failures[0].status if not alive and len(failures)==1 else 'incomplete'
 outcome=Outcome(status,tuple(alive),tuple(failures),alive[0].endpoints[-1]if status=='composed_candidate'else None)
 if outcome!=expected:raise ValueError('shared route outcome disagreement')
 return Batch('complete',batch.epoch,batch.namespace,request,(outcome,),tuple(sorted(unique.values(),key=lambda z:z.key)),tuple(sorted(edges.values(),key=lambda z:z.id)),len(unique),used,flat_postings)

def compose_many(memory,theta,theta_sha,requests,*,flat_fields=False,graph_strategy='source_index',max_requests=128,max_probes=4096,max_edges=8192):
 """requests: ordered tuple of (subject,context,alias_hops,uncertain)."""
 if type(requests)is not tuple or not 1<=len(requests)<=max_requests<=128 or graph_strategy not in ('source_index','flat'):raise ValueError('bounded request/graph strategy')
 if type(max_probes)is not int or not 1<=max_probes<=4096 or type(max_edges)is not int or not 1<=max_edges<=8192:raise ValueError('bounded global budget')
 if theta.fingerprint!=theta_sha or theta.width!=memory.width:raise ValueError('frozen operator mismatch')
 epoch,generation=memory.pin();chains=[];indices={};field_cache={};cal_cache={};metrics=Counter()
 for i,(s,c,hops,u)in enumerate(requests):
  if type(hops)is not int or hops not in (1,2)or type(u)is not bool:raise ValueError('invalid typed composition request')
  if not u:
   steps=tuple(Step((cp.SCOPE,c,cp.TIME),cp.ALIAS if k<hops else cp.PRED,*cp.ROLES)for k in range(hops+1));indices[i]=len(chains);chains.append(Chain(s,steps))
 chains=tuple(chains)
 def failed(status):return dict(status=status,epoch=epoch,generation=generation,receipts=(),metrics=dict(metrics),source_authority=False,execution_permitted=False)
 session=Session(memory.owner)
 batch=session.query(chains,strategy=graph_strategy,max_probes=max_probes,max_paths=MAX_ROUTE_PATHS,max_edges=max_edges)if chains else None
 if batch is not None:
  metrics['source_probes_computed']=batch.probes_computed;metrics['source_probes_used']=batch.probes_used;metrics['global_dag_bytes']=len(batch.wire())
  if batch.status!='complete' or batch.epoch!=epoch:return failed('global_dag_budget_or_epoch_refusal')
  probes={p.key:p for p in batch.probes}
 else:probes={}
 def get(s,c,p):
  k=(s,c,p)
  if k not in field_cache:
   metrics['field_reads']+=1
   field_cache[k]=(cp.flat_field if flat_fields else cp.hybrid_field)(memory,s,c,p)
  else:metrics['field_cache_hits']+=1
  return field_cache[k]
 def one(i,subject,context,hops,uncertain):
  request=cp._sha([subject,context,hops,uncertain,cp.SCOPE,cp.TIME,epoch,generation]);dag=None
  def no(status):return dict(status=status,value=None,vector=None,request_sha=request,proof=None,dag=dag,epoch=epoch,generation=generation,theta_sha=theta_sha,source_authority=False,execution_permitted=False)
  if uncertain:return no('uncertain_source_query')
  idx=indices[i];chain=chains[idx]
  route=_route(batch,chain,batch.outcomes[idx],probes,batch.flat_postings if graph_strategy=='flat'else 0)
  dag=json.loads(route.wire());metrics['equivalent_route_dag_bytes']+=len(route.wire())
  if route.status!='complete':return no('dag_epoch_or_budget_refusal')
  o=route.outcomes[0]
  if o.status!='composed_candidate':return no('dag_'+o.status)
  if len(o.complete)!=1 or o.failures or o.selected!='sensor':return no('dag_not_unique')
  branch=o.complete[0]
  if len(branch.endpoints)!=hops+2 or branch.endpoints[0]!=subject or len(branch.edges)!=hops+1 or set(branch.edges)!={e.id for e in route.edges}:return no('dag_incomplete_competitor_inventory')
  table={e.id:e for e in route.edges};fields=[]
  for j,(step,eid)in enumerate(zip(chain.steps,branch.edges)):
   s=branch.endpoints[j];target=branch.endpoints[j+1];edge=table[eid]
   if edge.key!=step.key(s)or edge.target!=target or edge.mode!='observed_edge':return no('edge_role_or_identity_mismatch')
   f=get(s,context,step.predicate)
   if not cp.field_current(f,epoch,generation)or f['identity']!=target or tuple(f['events'])!=(edge.event,)or cp._tuple(f['pins'])!=cp._tuple(edge.pins):return no('edge_geometry_or_source_pin_mismatch')
   if step.predicate==cp.ALIAS and not cp.alias_positive(f):return no('alias_geometry_not_positive')
   fields.append(dict(edge=eid,source=s,target=target,predicate=step.predicate,geometry=f['geometry'],proof=f['proof'],request_sha=f['request_sha'],pins=f['pins']))
  last=get(branch.endpoints[-2],context,cp.PRED);value=cp.decode_value(last['levels'],last['relations'])
  if value is None:return no('final_geometry_not_typed')
  if flat_fields:
   k=('flat',value)
   if k not in cal_cache:
    metrics['calibration_reads']+=1;cal_cache[k]=cp.flat_calibration(memory,theta,theta_sha,value,epoch,generation)
   else:metrics['calibration_hits']+=1
   vector,pins=cal_cache[k]
   if vector is None:return no('calibration_source_stale')
  else:
   k=('hybrid',branch.endpoints[-2],context)
   if k not in cal_cache:
    metrics['calibration_reads']+=1;cal_cache[k]=calibrated_read(memory,theta,branch.endpoints[-2],context,expected_theta_sha=theta_sha)
   else:metrics['calibration_hits']+=1
   r=cal_cache[k]
   if r.status!='current_source_geometry_cue' or r.value!=value or r.current_generation!=generation or r.target_proof!=last['proof']:return no('calibration_refusal')
   vector=r.vector;pins=r.calibration_proofs
  proof=cp._sha([request,cp._sha(dag),fields,last['proof'],theta_sha,pins])
  return dict(status='composed_candidate_geometry_cue',value=value,vector=vector,request_sha=request,proof=proof,dag=dag,epoch=epoch,generation=generation,theta_sha=theta_sha,source_authority=False,execution_permitted=False,ordered_endpoints=branch.endpoints,fields=fields,calibration_proofs=pins)
 receipts=[]
 for i,request in enumerate(requests):
  if memory.pin()!=(epoch,generation):return failed('source_epoch_changed')
  receipts.append(one(i,*request))
 if memory.pin()!=(epoch,generation)or theta.fingerprint!=theta_sha:return failed('source_epoch_changed')
 if batch is not None:
  if not session.verify_current(batch,chains,strategy=graph_strategy,max_probes=max_probes,max_paths=MAX_ROUTE_PATHS,max_edges=max_edges):return failed('source_graph_changed')
  metrics['source_reverification_probes']=batch.probes_computed
 if memory.pin()!=(epoch,generation):return failed('source_epoch_changed')
 # All cache keys/decoded vectors are scoped lexically to this call only.
 return dict(status='complete_current',epoch=epoch,generation=generation,receipts=tuple(receipts),metrics=dict(metrics),source_authority=False,execution_permitted=False)
