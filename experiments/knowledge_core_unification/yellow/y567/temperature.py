"""Owner/source-disjoint calibration of candidate share temperature against
explicit instrumented transport measures, not causal or factual labels.
Existing aggregate Mesh winner archives cannot produce these rows.
"""
from fractions import Fraction as F
import math
from experiments.knowledge_core_unification.yellow.y567.edge_g import require,pin,digest,normalized,_float,Q
from experiments.knowledge_core_unification.yellow.y567.transport import body
GRID=(.25,.5,.75,1.,1.5,2.,3.,4.,8.)
def stamp(v):return dict(v,sha=digest(v))
def make_row(group,edge_ids,logits,*,score_tick,score_sha):
 body(group);require(group['physical_authority'] is False and group['causal_effect'] is False and group['kind'] in ('native_instrumented','synthetic') and pin(score_sha) and type(score_tick) is int and score_tick==group['tick']-1,'pre-current score/actual instrumented observed transport alignment')
 ids=tuple(tuple(v) for v in edge_ids);require(1<len(ids)<=16 and len(ids)==len(logits)==len(set(ids)),'explicit actual outgoing/incoming candidate set')
 lookup={tuple(r['edge']):r for r in group['rows']};require(all(v in lookup for v in ids),'missing edge transport observation; no label imputation')
 rows=[lookup[e] for e in ids];sender=tuple(rows[0]['sender']);require(all(tuple(r['sender'])==sender for r in rows),'same normalization sender or incoming target group')
 ms=[F(*r['measure']) for r in rows];require(all(v>=0 for v in ms) and sum(ms)>0,'nonzero observed transport measure, zero explicitly observed only')
 ll=[_float(v,-32,32) for v in logits]
 data=dict(kind=group['kind'],lane=group['lane'],owner_pin=group['owner_pin'],source_pin=group['source_pin'],context=group['context'],graph_sha=group['graph_sha'],group_sha=group['sha'],scope_sha=group['scope_sha'],tick=group['tick'],score_tick=score_tick,score_sha=score_sha,edges=ids,sender=sender,logits=ll,measures=[(v.numerator,v.denominator) for v in ms],physical_authority=False,causal_effect=False)
 return stamp(data)

def fit(rows,context,lane,*,groups=None,fit_owners=(),held_owners=(),fit_sources=(),held_sources=(),synthetic=False):
 rows=tuple(rows);require(type(context) is str and 0<len(context)<=128 and lane in ('feedback_signed_output_energy','mesh_selected_raw_product_energy') and type(synthetic) is bool,'explicit calibration scope')
 if len(rows)<8:return dict(status='calibration_refusal',reason='need_at_least_8_independent_actual_transport_owners',context=context,lane=lane,temperature=None,physical_authority=False)
 require(len(rows)<=8192 and groups is not None,'bounded calibration cohort and original transport receipts');original={g['sha']:g for g in groups};require(len(original)==len(groups),'unique original transport evidence');owners=[];sources=[];checked=[]
 for r in rows:
  body(r);require(r['kind']==('synthetic' if synthetic else 'native_instrumented') and r['context']==context and r['lane']==lane and r['physical_authority'] is False and r['causal_effect'] is False and r['score_tick']==r['tick']-1 and all(pin(r[k]) for k in ('owner_pin','source_pin','graph_sha','group_sha','scope_sha','score_sha')),'actual instrumented CAL label and prior score provenance')
  require(r['group_sha'] in original and digest(make_row(original[r['group_sha']],r['edges'],r['logits'],score_tick=r['score_tick'],score_sha=r['score_sha']))==digest(r),'replay CAL labels from original independently checked transport group')
  owners.append(r['owner_pin']);sources.append(r['source_pin']);ids=tuple(tuple(v) for v in r['edges']);m=[F(*v) for v in r['measures']];require(1<len(ids)<=16 and len(ids)==len(set(ids))==len(m)==len(r['logits']) and all(v>=0 for v in m) and sum(m)>0,'explicit complete actual CAL measure vector')
  checked.append((ids,r['logits'],[v/sum(m) for v in m]))
 require(len(set(owners))==len(owners) and len(set(sources))==len(sources) and not set(owners)&(set(fit_owners)|set(held_owners)) and not set(sources)&(set(fit_sources)|set(held_sources)),'owner and source disjoint CAL only')
 def loss(t):
  values=[]
  for ids,logits,targets in checked:
   w=normalized(logits,t,ids);values.append(-sum(float(a)*math.log(v/Q) for a,v in zip(targets,w) if a))
  return math.fsum(values)/len(values)
 scored=[(t,loss(t)) for t in GRID];t,v=min(scored,key=lambda a:(a[1],abs(math.log(a[0])),a[0]))
 data=dict(status='synthetic_calibration_only' if synthetic else 'observed_transport_share_calibration_only',context=context,lane=lane,temperature=t,nll=v,grid=[dict(temperature=x,nll=y) for x,y in scored],cal_owners=owners,cal_sources=sources,rows_sha=[r['sha'] for r in rows],physical_authority=False,causal_effect=False)
 return stamp(data)
def verify_temperature(receipt,rows,context,lane,**kwargs):
 body(receipt);require(digest(receipt)==digest(fit(rows,context,lane,**kwargs)),'deterministic CAL-only temperature replay');return True
