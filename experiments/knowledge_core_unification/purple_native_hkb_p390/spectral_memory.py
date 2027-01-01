"""Actual HKB triadic spectral profile source memory and learned source-only calibration.
No answer token names or scoring class mapping in memory/operator.
"""
from dataclasses import dataclass,field,asdict
import hashlib,json,random
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import SPATIAL_EVENT,SPATIAL_QUERY,INDEX,Query,encode
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.joint import factual
from ..hkb.relation_example import event
from ..purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from .source_calibration import _vector,_tuple,_sha,_pin

PRED='spectral-profile';SCOPE='spectral-lab';TIME=9;ROLES=('agent','patient');GROUPS=('bench-a','bench-b')
SENSOR='spectrometer'
PROFILES=((8,(1.,0.,0.)),(32,(0.,1.,0.)),(56,(0.,0.,1.)))
# Source observations are declarative profile measurements; no output label.
SOURCE_FIELDS=(('quartz','reference',2,'quartz lamp'),('obsidian','reference',0,'obsidian lamp'),('cobalt','reference',1,'cobalt lamp'))
TARGETS=('alvec','brinor','cestri','dalven','erisk','farnel','grelan','hestor','ivarn','jorvik','kelmar','lurin')
CONTEXTS=('polarized','diffuse','oblique')
ATTRIBUTE=INDEX['attribute']
def enabled(classes):
 if classes==3:return (0,1,2)
 if classes==2:return (0,2)
 raise ValueError('only independently grounded binary/triadic domain')
def packet(subject,context,index,group,revision=0):
 level,weights=PROFILES[index]
 return event(f'{subject}.{context}.spectral',group,subject,PRED,SENSOR,partition='fit',revision=revision,scope=SCOPE,context=context,time=TIME,version=SPATIAL_EVENT,before={},after={'attribute':list(weights),'literal':[0.,0.,1.],'empirical':[0.,0.,1.]},before_levels={},after_levels={'attribute':level,'literal':63,'empirical':63})
def query(subject,context,uncertain=False):
 return encode({'version':SPATIAL_QUERY,'scope':SCOPE,'context':context,'time':TIME,'cue64':[0.]*64,'micro':{},'levels':{},'uncertain':uncertain,'provenance':'scoped spectral source profile','orientations':[{'predicate':PRED,'identity':subject,'from_role':ROLES[0],'to_role':ROLES[1],'confidence':1.}]})
def decode_profile(levels,relations):
 l=dict(levels).get(ATTRIBUTE);w=dict(relations).get(ATTRIBUTE)
 if w is None:return None
 key=(l,tuple(w));return key if key in PROFILES else None
@dataclass
class SpectralMemory:
 width:int
 classes:int
 interface:object
 @property
 def owner(self):return self.interface.owner
 @classmethod
 def initial(cls,width,classes=3):
  ids=[s for s,c,i,p in SOURCE_FIELDS if i in enabled(classes)]+list(TARGETS)+[SENSOR,'unseen-nonce']
  owner=KnowledgeBody(f'spectral-{classes}-protocol',ids,{PRED:ROLES})
  for s,c,i,p in SOURCE_FIELDS:
   if i in enabled(classes):
    for group in GROUPS:owner.write(packet(s,c,i,group))
  return cls(width,classes,BodyInterface(HybridMemory.acquire(owner,(PRED,),width=width,seed=21731),owner))
 def pin(self):
  m=self.interface.gate.issued.memory
  if not(m.current()and m.content_current()):raise ValueError('spectral memory not current')
  return m.epoch,m.generation
 def writes(self,rows):
  writes=[]
  for s,c,i,revision in rows:
   if i not in enabled(self.classes):raise ValueError('unqualified spectrum class')
   for group in GROUPS:writes.append(Write(packet(s,c,i,group,revision),revision-1 if revision else None))
  return self.interface.write(tuple(writes))
 def revoke(self,s,c):
  src=f'{s}.{c}.spectral.{GROUPS[0]}';return self.interface.write((Revoke(_receipt(self.owner._active[src][0])),))
 def conflict(self,s,c,i,revision=1):
  return self.interface.write((Write(packet(s,c,i,GROUPS[0],revision),revision-1),))
 def read(self,s,c,*,uncertain=False,flat=False):
  raw=query(s,c,uncertain)
  if flat:
   f=factual(self.owner,Query.parse(raw));e=f.evidence;epoch,generation=self.pin();pairs=f.paired.rows
   status=e.status;identity=e.identity;groups=e.groups;pins=e.pins;geometry='exact_flat_field';proof=None
   levels=tuple((i,l)for i,l,w in pairs);relations=tuple((i,w)for i,l,w in pairs);request_sha=hashlib.sha256(raw).hexdigest()
  else:
   frame=self.interface.read(raw);e=frame.factual;g=frame.geometry;epoch=frame.epoch;generation=frame.generation
   status=e['status'];identity=e['identity'];groups=e['groups'];pins=e['pins'];geometry=g['status'];proof=g.get('proof');levels=g.get('levels',());relations=g.get('relations',());request_sha=frame.request_sha
  valid=status=='observed'and identity==SENSOR and not uncertain and len(set(groups))>=2 and (flat or geometry=='recovered'and _sha(proof))
  profile=decode_profile(levels,relations)if valid else None
  if profile not in {PROFILES[i]for i in enabled(self.classes)}:profile=None
  return dict(status=status,identity=identity,groups=groups,pins=pins,geometry=geometry,proof=proof,profile=profile,epoch=epoch,generation=generation,request_sha=request_sha)
@dataclass(frozen=True)
class Exemplar:
 source:str
 context:str
 phrase:str
 profile:tuple
 proof:str
 pins:tuple
 request_sha:str
 fit_generation:str
 vector:tuple[float,...]
@dataclass(frozen=True)
class SpectralTheta:
 width:int
 classes:int
 exemplars:tuple[Exemplar,...]
 _owner:object=field(repr=False,compare=False)
 @property
 def fingerprint(self):return _pin(dict(width=self.width,classes=self.classes,exemplars=[asdict(x)for x in self.exemplars]))
def fit(memory,fixtures,vectorize):
 fixtures=tuple(sorted(fixtures));assert len(fixtures)==memory.classes and len({(s,c)for s,c,p in fixtures})==len(fixtures)
 epoch,generation=memory.pin();examples=[]
 for s,c,p in fixtures:
  r=memory.read(s,c)
  if r['profile']is None or r['epoch']!=epoch or r['generation']!=generation:raise ValueError('source profile not authorized')
  examples.append(Exemplar(s,c,p,r['profile'],r['proof'],_tuple(r['pins']),r['request_sha'],generation,_vector(vectorize(p))))
 if len({e.profile for e in examples})!=memory.classes or memory.pin()!=(epoch,generation):raise ValueError('ambiguous/incomplete calibration profile roster')
 return SpectralTheta(memory.width,memory.classes,tuple(examples),memory.owner)
def read(memory,theta,theta_sha,s,c,*,uncertain=False,flat=False):
 if memory.owner is not theta._owner or memory.width!=theta.width or memory.classes!=theta.classes or theta.fingerprint!=theta_sha:raise ValueError('foreign or changed spectral operator')
 epoch,generation=memory.pin();target=memory.read(s,c,uncertain=uncertain,flat=flat)
 def no(status):return dict(status=status,profile=None,vector=None,target=target,theta_sha=theta_sha,calibration_proofs=(),source_authority=False,execution_permitted=False)
 if target['profile']is None or target['epoch']!=epoch or target['generation']!=generation:return no('target_source_not_authorized')
 # Calibration source roster must remain exactly current; target experience
 # cannot silently introduce or relabel a learned native source prototype.
 for e in theta.exemplars:
  r=memory.read(e.source,e.context,flat=flat)
  if (r['profile']!=e.profile or _tuple(r['pins'])!=e.pins or r['request_sha']!=e.request_sha or (not flat and r['proof']!=e.proof)or r['epoch']!=epoch or r['generation']!=generation):return no('calibration_source_stale')
 selected=[e for e in theta.exemplars if target['profile']==e.profile]
 if len(selected)!=1:return no('calibration_profile_ambiguous')
 if memory.pin()!=(epoch,generation):return no('source_epoch_changed')
 e=selected[0]
 return dict(status='current_source_spectral_cue',profile=e.profile,vector=e.vector,target=target,theta_sha=theta_sha,calibration_proofs=(e.proof,),source_exemplar=e.source,source_authority=False,execution_permitted=False)

def dataset(seed,classes=3):
 """Independent balanced authored fields; no native output labels."""
 rng=random.Random(seed);ids=list(TARGETS);rng.shuffle(ids);ctx=list(CONTEXTS);rng.shuffle(ctx);codes=list(enabled(classes));rng.shuffle(codes)
 values={(s,c):codes[(i+j)%len(codes)]for i,s in enumerate(ids)for j,c in enumerate(ctx)}
 acquire=tuple((s,c,values[s,c],0)for s in TARGETS for c in CONTEXTS)
 corr=[(s,CONTEXTS[i%3])for i,s in enumerate(TARGETS[:4])]
 revised=dict(values)
 for key in corr:revised[key]=codes[(codes.index(values[key])+1)%len(codes)]
 revise=tuple((s,c,revised[s,c],1)for s,c in corr)
 revoked=tuple((s,CONTEXTS[i%3])for i,s in enumerate(TARGETS[4:6]))
 conflicts=tuple((s,CONTEXTS[i%3])for i,s in enumerate(TARGETS[6:8]))
 conflict_ops=tuple((s,c,codes[(codes.index(revised[s,c])+1)%len(codes)],1)for s,c in conflicts)
 return dict(acquire=acquire,values=values,revise=revise,revised=revised,revoked=revoked,conflicts=conflicts,conflict_ops=conflict_ops)
def fixtures(classes):return tuple((s,c,p)for s,c,i,p in SOURCE_FIELDS if i in enabled(classes))
