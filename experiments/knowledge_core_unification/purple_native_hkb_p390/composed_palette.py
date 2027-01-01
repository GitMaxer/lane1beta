"""Actual HKB proof DAG + every-hop geometry + frozen source calibration.
Composed candidate only, never observed fact or permission to act.
"""
from dataclasses import dataclass,asdict
import hashlib,json
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import SPATIAL_EVENT,SPATIAL_QUERY,INDEX,Query,encode
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.joint import factual
from ..hkb.relation_example import event
from ..purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from ..purple_hkb_proof_dag_jan01.paths import Session,Step,Chain
from .hkb_palette import PaletteMemory,PRED,SCOPE,TIME,ROLES,IDENTITIES,GROUPS,ACQUIRE,event_packet,decode_value
from .source_calibration import Calibration,fit,read as calibrated_read

ALIAS='record-alias'
FIXTURES=(('quartz','visible','quartz lamp'),('obsidian','visible','obsidian lamp'))
# Two separately observed ambiguous paths from teal intentionally converge
# on the opaque sensor. A third has the same high field but different source.
ALIAS_ACQUIRE=(('cobalt','visible','amber',0,''),('cobalt','infrared','amber',0,''),('indigo','visible','jade',0,''),('silver','visible','cobalt',0,''),('violet','visible','onyx',0,''),('teal','visible','amber',0,'.a'),('teal','visible','jade',0,'.b'),('teal','visible','onyx',0,'.c'))
ALIAS_REVISE=(('cobalt','visible','jade',1,''),)
LIT=INDEX['literal'];EMP=INDEX['empirical']

def _sha(obj):return hashlib.sha256(encode(obj)).hexdigest()
def _tuple(x):
 return tuple(_tuple(y) for y in x) if isinstance(x,(tuple,list))else x

def alias_packet(subject,context,target,group,revision=0,suffix=''):
 return event(f'{subject}.{context}.alias{suffix}',group,subject,ALIAS,target,partition='fit',revision=revision,scope=SCOPE,context=context,time=TIME,version=SPATIAL_EVENT,before={},after={'literal':[0.,0.,1.],'empirical':[0.,0.,1.]},before_levels={},after_levels={'literal':63,'empirical':63})
def packet(subject,context,predicate):
 return encode({'version':SPATIAL_QUERY,'scope':SCOPE,'context':context,'time':TIME,'cue64':[0.]*64,'micro':{},'levels':{},'uncertain':False,'provenance':'composed candidate source geometry','orientations':[{'predicate':predicate,'identity':subject,'from_role':ROLES[0],'to_role':ROLES[1],'confidence':1.}]})

@dataclass
class ComposedMemory(PaletteMemory):
 @classmethod
 def initial(cls,width):
  owner=KnowledgeBody('composition-fixed-protocol',list(IDENTITIES)+['cobalt','indigo','silver','violet','teal'],{PRED:ROLES,ALIAS:ROLES})
  for subject,level in (('quartz',56),('obsidian',8)):
   for group in GROUPS:owner.write(event_packet(subject,'visible',level,group))
  for subject,context,level,revision in ACQUIRE:
   for group in GROUPS:owner.write(event_packet(subject,context,level,group,revision))
  memory=HybridMemory.acquire(owner,(PRED,ALIAS),width=width,seed=18731)
  return cls(width,BodyInterface(memory,owner))
 def aliases(self,rows):
  writes=[]
  for s,c,t,revision,suffix in rows:
   for group in GROUPS:writes.append(Write(alias_packet(s,c,t,group,revision,suffix),revision-1 if revision else None))
  return self.interface.write(tuple(writes))
 def revoke_alias(self,subject,context,suffix=''):
  source=f'{subject}.{context}.alias{suffix}.{GROUPS[0]}'
  return self.interface.write((Revoke(_receipt(self.owner._active[source][0])),))
 def conflict_alias(self,subject,context,target,revision=2):
  return self.interface.write((Write(alias_packet(subject,context,target,GROUPS[0],revision),revision-1),))
 def pin(self):
  m=self.interface.gate.issued.memory
  if not(m.current() and m.content_current()):raise ValueError('HKB M not current')
  return m.epoch,m.generation

def flat_field(m,subject,context,predicate):
 raw=packet(subject,context,predicate);f=factual(m.owner,Query.parse(raw));e=f.evidence
 epoch,generation=m.pin();pairs=f.paired.rows
 return dict(status=e.status,identity=e.identity,groups=e.groups,pins=e.pins,events=e.events,epoch=epoch,generation=generation,request_sha=hashlib.sha256(raw).hexdigest(),geometry='exact_flat_field',proof=None,levels=tuple((i,l)for i,l,_ in pairs),relations=tuple((i,w)for i,_,w in pairs))
def hybrid_field(m,subject,context,predicate):
 raw=packet(subject,context,predicate);f=m.interface.read(raw);g=f.geometry;e=f.factual
 return dict(status=e['status'],identity=e['identity'],groups=e['groups'],pins=e['pins'],events=e['events'],epoch=f.epoch,generation=f.generation,request_sha=f.request_sha,geometry=g['status'],proof=g.get('proof'),levels=g.get('levels',()),relations=g.get('relations',()))
def field_current(f,epoch,generation):
 return f['status']=='observed' and len(set(f['groups']))>=2 and f['epoch']==epoch and f['generation']==generation and (f['geometry']=='exact_flat_field' or f['geometry']=='recovered' and bool(f['proof']))
def alias_positive(f):
 lev=dict(f['levels']);rel=dict(f['relations'])
 return all(lev.get(i)==63 and tuple(rel.get(i,()))==(0.,0.,1.)for i in (LIT,EMP))
def flat_calibration(m,theta,theta_sha,value,epoch,generation):
 if theta.fingerprint!=theta_sha or theta.width!=m.width:raise ValueError('frozen calibration mismatch')
 exemplars=[e for e in theta.exemplars if e.value==value]
 if not exemplars:return None,()
 for e in exemplars:
  f=flat_field(m,e.subject,e.context,PRED)
  if not field_current(f,epoch,generation) or f['identity']!='sensor' or decode_value(f['levels'],f['relations'])!=e.value or _tuple(f['pins'])!=e.source_pins:return None,()
 # The exact flat control shares the same externally pinned frozen operator.
 return dict(theta.prototypes).get(value),tuple(e.proof for e in exemplars)

def compose(m:ComposedMemory,theta:Calibration,theta_sha:str,subject:str,context:str,alias_hops:int,*,flat=False,uncertain=False):
 if type(alias_hops)is not int or alias_hops not in (1,2):raise ValueError('bounded schema requires one/two alias hops')
 if theta.fingerprint!=theta_sha or theta.width!=m.width:raise ValueError('frozen operator mismatch')
 epoch,generation=m.pin();request=_sha([subject,context,alias_hops,uncertain,SCOPE,TIME,epoch,generation]);dag=None
 def no(status):
  return dict(status=status,value=None,vector=None,request_sha=request,proof=None,dag=dag,epoch=epoch,generation=generation,theta_sha=theta_sha,source_authority=False,execution_permitted=False)
 if uncertain:return no('uncertain_source_query')
 steps=tuple(Step((SCOPE,context,TIME),ALIAS if i<alias_hops else PRED,*ROLES)for i in range(alias_hops+1));chains=(Chain(subject,steps),)
 session=Session(m.owner);strategy='flat' if flat else 'source_index'
 batch=session.query(chains,strategy=strategy,max_probes=32,max_paths=16,max_edges=64)
 dag=json.loads(batch.wire())
 if batch.status!='complete' or batch.epoch!=epoch:return no('dag_epoch_or_budget_refusal')
 o=batch.outcomes[0]
 if o.status!='composed_candidate':return no('dag_'+o.status)
 if len(o.complete)!=1 or o.failures or o.selected!='sensor':return no('dag_not_unique')
 branch=o.complete[0]
 if len(branch.endpoints)!=alias_hops+2 or branch.endpoints[0]!=subject or len(branch.edges)!=alias_hops+1 or set(branch.edges)!={e.id for e in batch.edges}:return no('dag_incomplete_competitor_inventory')
 table={e.id:e for e in batch.edges};fields=[]
 get=flat_field if flat else hybrid_field
 for i,(step,eid) in enumerate(zip(steps,branch.edges)):
  s=branch.endpoints[i];target=branch.endpoints[i+1];edge=table[eid]
  if edge.key!=step.key(s) or edge.target!=target or edge.mode!='observed_edge':return no('edge_role_or_identity_mismatch')
  f=get(m,s,context,step.predicate)
  if not field_current(f,epoch,generation) or f['identity']!=target or tuple(f['events'])!=(edge.event,) or _tuple(f['pins'])!=_tuple(edge.pins):return no('edge_geometry_or_source_pin_mismatch')
  if step.predicate==ALIAS and not alias_positive(f):return no('alias_geometry_not_positive')
  fields.append(dict(edge=eid,source=s,target=target,predicate=step.predicate,geometry=f['geometry'],proof=f['proof'],request_sha=f['request_sha'],pins=f['pins']))
 last=get(m,branch.endpoints[-2],context,PRED);value=decode_value(last['levels'],last['relations'])
 if value is None:return no('final_geometry_not_typed')
 if flat:
  vector,cal_pins=flat_calibration(m,theta,theta_sha,value,epoch,generation)
  if vector is None:return no('calibration_source_stale')
 else:
  r=calibrated_read(m,theta,branch.endpoints[-2],context,expected_theta_sha=theta_sha)
  if r.status!='current_source_geometry_cue' or r.value!=value or r.current_generation!=generation or r.target_proof!=last['proof']:return no('calibration_refusal')
  vector=r.vector;cal_pins=r.calibration_proofs
 # Revalidate complete source graph and current memory after all geometry reads.
 if m.pin()!=(epoch,generation) or not session.verify_current(batch,chains,strategy=strategy,max_probes=32,max_paths=16,max_edges=64):return no('source_epoch_changed')
 proof=_sha([request,_sha(dag),fields,last['proof'],theta_sha,cal_pins])
 return dict(status='composed_candidate_geometry_cue',value=value,vector=vector,request_sha=request,proof=proof,dag=dag,epoch=epoch,generation=generation,theta_sha=theta_sha,source_authority=False,execution_permitted=False,ordered_endpoints=branch.endpoints,fields=fields,calibration_proofs=cal_pins)
