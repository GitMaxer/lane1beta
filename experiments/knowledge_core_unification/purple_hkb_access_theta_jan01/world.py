"""Independent actual Atlas source-marker labels and mutable relation memory."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.bound_world import paired
from experiments.knowledge_core_unification.hkb.contract import LABELS,decode,encode
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from experiments.knowledge_core_unification.purple_hkb_sparse_route_certificate_jan01.adapter import Route
FACETS=(2,8,17,27,35,43,50,62)
SPLITS={'train':(61001,61003,61007),'cal':(61101,61103,61109),'held':(61201,61207,61211,61213)}
ROLES=('agent','patient');MARKER_ROLES=('sensor','descriptor');NOVEL_ROLES=('observer','artifact')
# Independent fixed input-generating environmental factors shared across worlds;
# model is not supplied these templates and learns only authored route marker fields.
def latent():
 rng=np.random.default_rng(99871);return tuple(Field(tuple((i,int(rng.integers(10,54)),tuple(map(float,rng.dirichlet(np.ones(3)*.65)))) for i in FACETS)) for _ in range(6))
TEMPLATES=latent()
def random_field(rng):return Field(tuple((i,int(rng.integers(4,60)),tuple(map(float,rng.dirichlet(np.ones(3)*.65)))) for i in FACETS))
def perturb(a,rng,s=.12,drop=0):
 mask=set(rng.choice(len(a.rows),drop,replace=False)) if drop else set();rows=[]
 for n,(i,l,p) in enumerate(a.rows):
  if n in mask:continue
  rows.append((i,int(np.clip(l+rng.integers(-max(1,int(s*20)),max(1,int(s*20))+1),0,63)),tuple(map(float,(1-s)*np.array(p)+s*rng.dirichlet(np.ones(3))))))
 return Field(tuple(rows))
def mix(a,b):return Field(tuple((i,int(round((l+m)/2)),tuple((np.array(p)+np.array(q))/2)) for (i,l,p),(j,m,q) in zip(a.rows,b.rows)))
def packet(event,group,left,pred,right,before,after,place,revision=0):
 obj=decode(paired(event,group,'fit',left,pred,right,{i:p for i,l,p in before.rows},{i:p for i,l,p in after.rows},place=place,revision=revision));obj['before_levels']={LABELS[i]:l for i,l,p in before.rows};obj['after_levels']={LABELS[i]:l for i,l,p in after.rows};return encode(obj)
EMPTY=Field(())
def record(b,tag,event,left,pred,right,before,after,place,revision=0):return tuple(b.write(packet(event,f'{tag}-witness-{g}',left,pred,right,before,after,place,revision),expected_prior=revision-1 if revision else None).receipt for g in (0,1))
def marker_spec(seed,split):
 rng=np.random.default_rng(seed+70000);rows=[]
 for label in range(4):
  n=10 if split=='train' else 8
  for j in range(n):
   strength,drop=((.08,0),(.25,0),(.12,3))[j%3];rows.append((label,('clean','noisy','sparse')[j%3],perturb(TEMPLATES[label],rng,strength,drop)))
 for j in range(8):
  rows.append((None,'mixed',perturb(mix(TEMPLATES[j%4],TEMPLATES[(j+1)%4]),rng,.05)))
  rows.append((None,'unknown_family',perturb(TEMPLATES[4+j%2],rng,.10)))
  rows.append((None,'unknown_random',random_field(rng)))
 return rows

def marker_world(seed,split):
 specs=marker_spec(seed,split);tag=f'{split}-{seed}';ids=[f'{tag}-marker-{j}' for j in range(len(specs))];b=KnowledgeBody(tag,ids+['descriptor'],{'route-marker':MARKER_ROLES},deep_limit=4096);rows=[]
 for j,(label,kind,f) in enumerate(specs):
  loc=(tag,f'cue-context-{j}',7);pins=record(b,tag,f'marker-{j}',ids[j],'route-marker','descriptor',EMPTY,f,loc);k=(*loc,'route-marker','sensor',ids[j],'descriptor');facts=factual(b,_probe(k));assert facts.evidence.status=='observed' and facts.paired.rows==f.rows;rows.append(dict(seed=seed,kind=kind,label=label,field=facts.paired,pins=pins,source_key=k))
 return rows
@dataclass(frozen=True)
class Sample:
 kind:str
 marker:Field
 content:Field
 route:int|None
 marker_key:tuple
 marker_pins:tuple
 expected:tuple # candidate per phase (initial, acquired, revised, revoked)

def create(seed):
 rng=np.random.default_rng(seed);tag=f'held-{seed}';width=(256,512)[SPLITS['held'].index(seed)%2]
 places=((tag,f'north-{seed}',7),(tag,f'south-{seed}',7),(tag,f'outside-{seed}',7));options=tuple((places[c],'sense',ROLES[r],ROLES[1-r]) for c in range(2) for r in range(2))+((places[2],'sense',*ROLES),(places[2],'novel',*NOVEL_ROLES))
 L=[[f'{tag}-left-{c}-{i}' for i in range(6)] for c in range(2)];R=[[f'{tag}-right-{c}-{i}' for i in range(6)] for c in range(2)];extra=[f'{tag}-{s}' for s in ('acq-L','acq-R','rev-L','alias1-L','alias1-R','alias2-L','alias2-R','outside-L','outside-R','novel-L','novel-R','marker-descriptor')]
 acql,acqr,revl,al1,ar1,al2,ar2,outl,outr,novl,novr,descriptor=extra
 marker_ids=[f'{tag}-marker-{i}' for i in range(128)];allids=sum(L,[])+sum(R,[])+extra+marker_ids
 b=KnowledgeBody(tag,allids,{'sense':ROLES,'novel':NOVEL_ROLES,'route-marker':MARKER_ROLES},deep_limit=4096)
 shared=[random_field(rng) for _ in range(4)];fields={};pins={};content={};shared_acq=random_field(rng);alias=random_field(rng);outside=random_field(rng);novel=random_field(rng)
 for c in range(2):
  for i in range(6):
   # First four identical across context and orientation; last two route-specific.
   f=shared[i] if i<4 else random_field(rng);rev=shared[i] if i<4 else random_field(rng)
   if c==1 and i==5:f=shared_acq # competing exact content outside target route before acquire
   fields[c*2,i]=f;fields[c*2+1,i]=rev
   pins[c,i]=record(b,tag,f'event-{c}-{i}',L[c][i],'sense',R[c][i],rev,f,places[c])
 # Local alias (two distinct qualified anchors with equal paired geometry).
 record(b,tag,'alias-1',al1,'sense',ar1,random_field(rng),alias,places[0]);record(b,tag,'alias-2',al2,'sense',ar2,random_field(rng),alias,places[0])
 record(b,tag,'outside',outl,'sense',outr,random_field(rng),outside,places[2]);record(b,tag,'novel',novl,'novel',novr,random_field(rng),novel,places[2])
 samples=[]
 def addr(route,identity):return (*options[route][0],options[route][1],options[route][2],identity,options[route][3])
 def add(kind,marker,content,route,expected):
  j=len(samples);loc=(tag,f'input-cue-{j}',7);ident=marker_ids[j];proof=record(b,tag,f'query-marker-{j}',ident,'route-marker',descriptor,EMPTY,marker,loc);k=(*loc,'route-marker','sensor',ident,'descriptor');f=factual(b,_probe(k));assert f.evidence.status=='observed' and f.paired.rows==marker.rows;samples.append(Sample(kind,f.paired,content,route,k,proof,expected))
 for route in range(4):
  c=route//2;role=route%2
  for i in range(6):
   identity=(L if role==0 else R)[c][i];old=addr(route,identity);expected=[old]*4
   # Revision: left source anchor c0/i4 changes; reverse candidate uses same
   # right anchor but newly observed identity is independently verified.
   if route==0 and i==4:expected[2:]=[addr(route,revl)]*2
   # Revoke one group of c1/i4: both role orientations unavailable.
   if c==1 and i==4:expected[3]=None
   for flavor,strength,drop in (('clean',.08,0),('noisy',.25,0),('sparse',.12,3)):
    add(flavor,perturb(TEMPLATES[route],rng,strength,drop),fields[route,i],route,tuple(expected))
 # Same content requests across real M source mutation, no target IDs in marker.
 add('novel_acquisition',perturb(TEMPLATES[0],rng,.08),shared_acq,0,(None,addr(0,acql),addr(0,acql),addr(0,acql)))
 add('local_alias',perturb(TEMPLATES[0],rng,.08),alias,0,(None,)*4)
 # Novel route class/family controls: source content may be valid but the
 # independent marker is outside trained route classes and should abstain.
 for j in range(4):
  add('unknown_family',perturb(TEMPLATES[4],rng,.10),outside,None,(None,)*4)
  add('unknown_role',perturb(TEMPLATES[5],rng,.10),novel,None,(None,)*4)
  add('mixed_marker',perturb(mix(TEMPLATES[j],TEMPLATES[(j+1)%4]),rng,.05),fields[j,5],None,(None,)*4)
  add('unknown_random',random_field(rng),fields[j,5],None,(None,)*4)
 m=Memory.acquire(b,('sense','novel'),width=width,seed=seed);body=BodyInterface(m,b)
 def acquire():
  ops=tuple(Write(packet('acq',f'{tag}-witness-{g}',acql,'sense',acqr,random_field(np.random.default_rng(seed+717)),shared_acq,places[0]),None) for g in (0,1));return body.write(ops)
 def revision():
  ops=[]
  for pin in pins[0,4]:
   o=next(decode(raw) for op,raw in reversed(b._journal) if op=='write' and decode(raw)['source']==pin[0]);o['left']=revl;o['revision']+=1;ops.append(Write(encode(o),0))
  return body.write(tuple(ops))
 def revoke():return body.write((Revoke(pins[1,4][0]),))
 return body,tuple(samples),options,(acquire,revision,revoke),width
