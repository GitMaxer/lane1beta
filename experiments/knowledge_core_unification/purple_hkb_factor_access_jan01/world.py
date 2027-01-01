"""Independent actual context/role source descriptors and fixed held applications."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.bound_world import paired
from experiments.knowledge_core_unification.hkb.contract import LABELS,decode,encode
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
FACETS=(2,8,17,27,35,43,50,62)
# Only generator knows which axes carry stable factor signal. Fit sees source fields.
INFORM={'context':set(FACETS[:4]),'role':set(FACETS[4:])}
SPLITS={'train':(62001,62003,62007),'cal':(62101,62103,62109),'held':(62201,62207,62211,62213)}
DROLES=('descriptor-id','descriptor-value');IROLES=('input-id','input-value');EMPTY=Field(())
def random_field(rng):return Field(tuple((i,int(rng.integers(4,60)),tuple(map(float,rng.dirichlet(np.ones(3)*.65)))) for i in FACETS))
def cue(desc,rng,factor,strength=.10,drop=0):
 mask=set(rng.choice(len(desc.rows),drop,replace=False)) if drop else set();rows=[]
 for n,(i,l,p) in enumerate(desc.rows):
  if n in mask:continue
  if i not in INFORM[factor]:l=int(rng.integers(4,60));w=tuple(map(float,rng.dirichlet(np.ones(3)*.65)))
  else:l=int(np.clip(l+rng.integers(-max(1,int(strength*20)),max(1,int(strength*20))+1),0,63));w=tuple(map(float,(1-strength)*np.array(p)+strength*rng.dirichlet(np.ones(3))))
  rows.append((i,l,w))
 return Field(tuple(rows))
def mix(a,b):return Field(tuple((i,int(round((l+m)/2)),tuple((np.array(p)+np.array(q))/2)) for (i,l,p),(j,m,q) in zip(a.rows,b.rows)))
def packet(event,group,left,pred,right,before,after,place,revision=0):
 obj=decode(paired(event,group,'fit',left,pred,right,{i:p for i,l,p in before.rows},{i:p for i,l,p in after.rows},place=place,revision=revision));obj['before_levels']={LABELS[i]:l for i,l,p in before.rows};obj['after_levels']={LABELS[i]:l for i,l,p in after.rows};return encode(obj)
def rec(b,tag,event,left,pred,right,before,after,place,groups=(0,1)):
 return tuple(b.write(packet(event,f'{tag}-witness-{g}',left,pred,right,before,after,place)).receipt for g in groups)
def descriptor_key(reg,factor,identity):return (*reg,f'{factor}-descriptor',DROLES[0],identity,DROLES[1])
def input_key(reg,factor,identity):return (*reg,f'{factor}-input',IROLES[0],identity,IROLES[1])
def field_source(b,k):
 f=factual(b,_probe(k));assert f.evidence.status=='observed' and f.paired.rows;return f.paired,f.evidence.pins

def marker_world(seed,split):
 rng=np.random.default_rng(seed);tag=f'{split}-{seed}';reg=(tag,'registry',0);desc_ids={f:[f'{tag}-{f}-{j}' for j in range(4)] for f in INFORM};input_ids=[f'{tag}-input-{j}' for j in range(200)];target='descriptor-value';b=KnowledgeBody(tag,sum(desc_ids.values(),[])+input_ids+[target],{f'{f}-descriptor':DROLES for f in INFORM}|{f'{f}-input':IROLES for f in INFORM},deep_limit=4096);rows=[];banks={};j=0
 for factor,ids in desc_ids.items():
  templates={ident:random_field(rng) for ident in ids};bank={}
  for ident,f in templates.items():rec(b,tag,'desc-'+ident,ident,f'{factor}-descriptor',target,EMPTY,f,reg);bank[ident]=field_source(b,descriptor_key(reg,factor,ident))
  banks[factor]=bank
  def add(label,kind,value):
   nonlocal j
   ident=input_ids[j];j+=1;rec(b,tag,'input-'+ident,ident,f'{factor}-input',target,EMPTY,value,reg);k=input_key(reg,factor,ident);f,p=field_source(b,k);rows.append(dict(seed=seed,factor=factor,kind=kind,label=label,field=f,pins=p,key=k))
  for ident,f in templates.items():
   for flavor,s,d in (('clean',.06,0),('noisy',.23,0),('partial',.13,2)):
    for _ in range(2):add(ident,flavor,cue(f,rng,factor,s,d))
  for k in range(8):
   add(None,'unknown_whole',cue(random_field(rng),rng,factor,.05));add(None,'mixed',cue(mix(templates[ids[k%4]],templates[ids[(k+1)%4]]),rng,factor,.04))
 return rows,banks
@dataclass(frozen=True)
class Sample:
 kind:str
 context:Field
 role:Field
 content:Field
 predicate:str
 context_key:tuple
 context_pins:tuple
 role_key:tuple
 role_pins:tuple
 true_context:str|None
 true_role:str|None
 expected_routes:tuple # (context,role) or None for each phase
 expected_candidates:tuple
PHASES=('initial','content_acquired','descriptors_acquired','context_conflict','role_revoked')

def create(seed):
 rng=np.random.default_rng(seed);tag=f'held-{seed}';width=(256,512)[SPLITS['held'].index(seed)%2];contexts=[f'{tag}-context-{i}' for i in range(3)];roles=[f'{tag}-role-{i}' for i in range(4)];preds=('rel-a','rel-b');pr={preds[0]:tuple(roles[:2]),preds[1]:tuple(roles[2:])};reg=(tag,'registry',0);locations=[(tag,c,7) for c in contexts];target='descriptor-value';inputids=[f'{tag}-input-{i}' for i in range(256)];L=[[f'{tag}-L-{c}-{p}-{i}' for i in range(3)] for c in range(3) for p in range(2)];R=[[f'{tag}-R-{c}-{p}-{i}' for i in range(3)] for c in range(3) for p in range(2)];extra=[f'{tag}-{s}' for s in ('acq-L','acq-R','alias-L1','alias-R1','alias-L2','alias-R2')];acql,acqr,al1,ar1,al2,ar2=extra
 body=KnowledgeBody(tag,contexts+roles+inputids+sum(L,[])+sum(R,[])+extra+[target],pr|{f'{f}-descriptor':DROLES for f in INFORM}|{f'{f}-input':IROLES for f in INFORM},deep_limit=4096)
 desc={'context':{c:random_field(rng) for c in contexts},'role':{r:random_field(rng) for r in roles}};pins={}
 for f,ids in desc.items():
  for i,(ident,v) in enumerate(ids.items()):
   if i==2:continue # actual context2 and role2 descriptors initially absent
   pins[f,ident]=rec(body,tag,'desc-'+ident,ident,f'{f}-descriptor',target,EMPTY,v,reg)
 shared=[random_field(rng) for _ in range(3)];alias=random_field(rng);acq=random_field(rng);fields={}
 for c,place in enumerate(locations):
  for p,pred in enumerate(preds):
   k=c*2+p
   for i in range(3):
    # Overlap across all contexts & roles at i0/i1; i2 context/role distinct.
    aft=shared[i] if i<2 else random_field(rng);bef=shared[i] if i<2 else random_field(rng)
    if c==1 and p==0 and i==2:aft=acq # competing exact content elsewhere before acquisition
    fields[c,p,0,i]=aft;fields[c,p,1,i]=bef;rec(body,tag,f'event-{c}-{p}-{i}',L[k][i],pred,R[k][i],bef,aft,place)
 rec(body,tag,'alias1',al1,preds[0],ar1,random_field(rng),alias,locations[0]);rec(body,tag,'alias2',al2,preds[0],ar2,random_field(rng),alias,locations[0])
 samples=[];j=0
 def route_expected(c,r):
  base=(contexts[c],roles[r]);return [base if c!=2 and r!=2 else None,base if c!=2 and r!=2 else None,base,base if c!=1 else None,base if c!=1 and r!=3 else None]
 def add(kind,cf,rf,content,pred,c,r,expected_route,expected_candidate):
  nonlocal j
  names=inputids[j:j+2];j+=2;out=[]
  for factor,field,ident in zip(('context','role'),(cf,rf),names):rec(body,tag,'input-'+ident,ident,f'{factor}-input',target,EMPTY,field,reg);q=input_key(reg,factor,ident);value,p=field_source(body,q);out.append((value,q,p))
  a,z=out;samples.append(Sample(kind,a[0],z[0],content,pred,a[1],a[2],z[1],z[2],None if c is None else contexts[c],None if r is None else roles[r],tuple(expected_route),tuple(expected_candidate)))
 for c in range(3):
  for r in range(4):
   p=r//2;ori=r%2;k=c*2+p
   for flavor,i,strength,drop in (('clean',0,.06,0),('noisy',1,.23,0),('partial',2,.13,2)):
    identity=(L if ori==0 else R)[k][i];address=(*locations[c],preds[p],roles[r],identity,roles[r^1]);expected=route_expected(c,r);candidate=[address if x is not None else None for x in expected]
    add(flavor,cue(desc['context'][contexts[c]],rng,'context',strength,drop),cue(desc['role'][roles[r]],rng,'role',strength,drop),fields[c,p,ori,i],preds[p],c,r,expected,candidate)
 expected=route_expected(0,0);ka=(*locations[0],preds[0],roles[0],acql,roles[1]);add('content_acquisition',cue(desc['context'][contexts[0]],rng,'context',.06),cue(desc['role'][roles[0]],rng,'role',.06),acq,preds[0],0,0,expected,[None,ka,ka,ka,ka])
 add('same_route_alias',cue(desc['context'][contexts[0]],rng,'context',.06),cue(desc['role'][roles[0]],rng,'role',.06),alias,preds[0],0,0,expected,[None]*5)
 for i in range(4):
  c=i%2;r=i%2;p=0;goodc=cue(desc['context'][contexts[c]],rng,'context',.06);goodr=cue(desc['role'][roles[r]],rng,'role',.06);f=fields[c,p,r,2]
  add('unknown_context',cue(random_field(rng),rng,'context',.06),goodr,f,preds[p],None,r,[None]*5,[None]*5)
  add('unknown_role',goodc,cue(random_field(rng),rng,'role',.06),f,preds[p],c,None,[None]*5,[None]*5)
  add('mixed_context',cue(mix(desc['context'][contexts[0]],desc['context'][contexts[1]]),rng,'context',.04),goodr,f,preds[p],None,r,[None]*5,[None]*5)
  add('mixed_role',goodc,cue(mix(desc['role'][roles[0]],desc['role'][roles[1]]),rng,'role',.04),f,preds[p],c,None,[None]*5,[None]*5)
 m=Memory.acquire(body,preds,width=width,seed=seed);interface=BodyInterface(m,body)
 def acquire_content():
  return interface.write(tuple(Write(packet('acq',f'{tag}-witness-{g}',acql,preds[0],acqr,random_field(np.random.default_rng(seed+99)),acq,locations[0]),None) for g in (0,1)))
 def acquire_desc():
  ops=[]
  for f,ident in (('context',contexts[2]),('role',roles[2])):
   for g in (0,1):ops.append(Write(packet('desc-'+ident,f'{tag}-witness-{g}',ident,f'{f}-descriptor',target,EMPTY,desc[f][ident],reg),None))
  return interface.write(tuple(ops))
 def conflict():
  ident=contexts[1];old=pins['context',ident][0];o=next(decode(raw) for op,raw in reversed(body._journal) if op=='write' and decode(raw)['source']==old[0]);new=random_field(np.random.default_rng(seed+777));o['revision']=1;o['after']={LABELS[i]:list(v) for i,l,v in new.rows};o['after_levels']={LABELS[i]:l for i,l,v in new.rows};return interface.write((Write(encode(o),0),))
 def revoke():return interface.write((Revoke(pins['role',roles[3]][0]),))
 return interface,tuple(samples),reg,tag,7,pr,(acquire_content,acquire_desc,conflict,revoke),width
