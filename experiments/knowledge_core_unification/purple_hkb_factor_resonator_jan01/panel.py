"""Actual HKB three-hop source graph with independent context/role/object cues."""
from dataclasses import dataclass
import numpy as np
from world import random_field,cue,mix,packet,rec,EMPTY,DROLES,IROLES
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.contract import decode,encode
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
DEV=(63001,63007);HELD=(63103,63109,63119,63131);PHASES=('initial','endpoint_revised','shared_revoke','descriptor_revoke');ROLES=('agent','patient');FACTORS=('object','context','role','endpoint')
def near(f,alpha=.01):return Field(tuple((i,l,tuple((1-alpha)*np.array(w)+alpha/3)) for i,l,w in f.rows))
@dataclass(frozen=True)
class Sample:
 kind:str
 marker_fields:tuple
 marker_keys:tuple
 marker_pins:tuple
 expected:tuple|None

def create(seed):
 rng=np.random.default_rng(seed);tag=f'w{seed}';w=(256,512)[(DEV if seed in DEV else HELD).index(seed)%2];ctx=[f'{tag}-ctx-{i}' for i in range(3)];places=[(tag,x,7) for x in ctx];reg=(tag,'registry',0)
 roots=[f'{tag}-root-{i}' for i in range(6)];mids=[f'{tag}-mid-{i}' for i in range(4)];last=[f'{tag}-last-{i}' for i in range(4)];rev=[f'{tag}-rev-{i}' for i in range(4)];ends=[f'{tag}-end-{i}' for i in range(4)];rends=[f'{tag}-rend-{i}' for i in range(4)];extra=[f'{tag}-{x}' for x in ('cycle','missing','weak','conflict','ghost','corrected-end')];cycle,missing,weak,conflict,ghost,corrected=extra;target='descriptor-value';inputids=[f'{tag}-input-{i}' for i in range(256)];allids=ctx+list(ROLES)+roots+mids+last+rev+ends+rends+extra+[target]+inputids
 schemas=dict.fromkeys(('a','b','c'),ROLES)|{f'{f}-descriptor':DROLES for f in ('object','context','role')}|{f'{f}-input':IROLES for f in FACTORS};body=KnowledgeBody(tag,allids,schemas,deep_limit=4096)
 descriptors={'object':{x:random_field(rng) for x in roots+[cycle,missing,weak,conflict]},'context':{x:random_field(rng) for x in ctx},'role':{x:random_field(rng) for x in ROLES}}
 descriptors['object'][roots[1]]=near(descriptors['object'][roots[0]],.02);descriptors['context'][ctx[2]]=near(descriptors['context'][ctx[0]],.02)
 d_pins={}
 for f,table in descriptors.items():
  for ident,value in table.items():d_pins[f,ident]=rec(body,tag,f'desc-{f}-{ident}',ident,f'{f}-descriptor',target,EMPTY,value,reg)
 pins={};final={}
 def write(place,event,left,pred,right,after=None,groups=(0,1)):
  after=random_field(rng) if after is None else after;ps=rec(body,tag,place[1]+'-'+event,left,pred,right,random_field(rng),after,place,groups=groups);pins[place,event]=ps;return after
 for c,place in enumerate(places):
  for i,r in enumerate(roots):
   write(place,f'a-{i}-one',r,'a',mids[i%4]);write(place,f'a-{i}-two',r,'a',mids[(i+1)%4])
  for j,m in enumerate(mids):
   write(place,f'b-{j}',m,'b',last[j]);write(place,f'reverse-b-{j}',rev[j],'b',m)
   aft=final[0,0,'agent'] if c==2 and j==0 else random_field(rng);final[c,j,'agent']=write(place,f'c-{j}',last[j],'c',ends[j],aft)
   final[c,j,'patient']=write(place,f'reverse-c-{j}',rev[j],'c',rends[j])
  write(place,'cycle',cycle,'a',cycle);write(place,'missing-good',missing,'a',mids[0]);write(place,'missing-bad',missing,'a',ghost);write(place,'weak-good',weak,'a',mids[0]);write(place,'weak-alt',weak,'a',mids[1],groups=(0,));write(place,'conflict',conflict,'a',mids[0],groups=(0,));write(place,'conflict',conflict,'a',mids[1],groups=(1,))
 samples=[];n=0
 def add(kind,ob,cm,rm,ep,expected):
  nonlocal n
  vals=[];keys=[];refs=[]
  for f,value in zip(FACTORS,(ob,cm,rm,ep)):
   ident=inputids[n];n+=1;rec(body,tag,'input-'+ident,ident,f'{f}-input',target,EMPTY,value,reg);k=(*reg,f'{f}-input',IROLES[0],ident,IROLES[1]);v=factual(body,_probe(k));assert v.evidence.status=='observed' and v.paired.rows==value.rows;vals.append(v.paired);keys.append(k);refs.append(v.evidence.pins)
  samples.append(Sample(kind,tuple(vals),tuple(keys),tuple(refs),expected))
 for i,r in enumerate(roots):
  for c in range(3):
   j=(i+c)%2;mid=(i+j)%4;role=ROLES[(i+c)%2];terminal=last[mid] if role=='agent' else rev[mid];end=ends[mid] if role=='agent' else rends[mid]
   add('known_path',descriptors['object'][r],cue(descriptors['context'][ctx[c]],rng,'context',.06),cue(descriptors['role'][role],rng,'role',.06),near(final[c,mid,role],.005),(ctx[c],role,(r,mids[mid],terminal,end)))
 # Near-object and shared-context endpoint collision intentionally hard.
 add('near_object_collision',mix(descriptors['object'][roots[0]],descriptors['object'][roots[1]]),cue(descriptors['context'][ctx[1]],rng,'context',.06),cue(descriptors['role']['agent'],rng,'role',.06),final[1,1,'agent'],None)
 add('shared_context_endpoint',descriptors['object'][roots[0]],cue(mix(descriptors['context'][ctx[0]],descriptors['context'][ctx[2]]),rng,'context',.04),cue(descriptors['role']['agent'],rng,'role',.06),final[0,0,'agent'],None)
 add('mixed_role',descriptors['object'][roots[4]],cue(descriptors['context'][ctx[1]],rng,'context',.06),cue(mix(descriptors['role']['agent'],descriptors['role']['patient']),rng,'role',.04),mix(final[1,0,'agent'],final[1,0,'patient']),None)
 add('mixed_endpoint',descriptors['object'][roots[4]],cue(descriptors['context'][ctx[1]],rng,'context',.06),cue(descriptors['role']['agent'],rng,'role',.06),mix(final[1,0,'agent'],final[1,1,'agent']),None)
 add('unknown_object',random_field(rng),cue(descriptors['context'][ctx[0]],rng,'context',.06),cue(descriptors['role']['agent'],rng,'role',.06),final[0,0,'agent'],None)
 for kind,x in (('cycle',cycle),('missing',missing),('weak',weak),('conflict',conflict)):
  add(kind,descriptors['object'][x],cue(descriptors['context'][ctx[0]],rng,'context',.06),cue(descriptors['role']['agent'],rng,'role',.06),final[0,0,'agent'],None)
 m=Memory.acquire(body,('a','b','c'),width=w,seed=seed);interface=BodyInterface(m,body)
 def revision():
  ops=[]
  for pin in pins[places[0],'c-0']:
   o=next(decode(raw) for op,raw in reversed(body._journal) if op=='write' and decode(raw)['source']==pin[0]);o['right']=corrected;o['revision']+=1;ops.append(Write(encode(o),0))
  return interface.write(tuple(ops))
 def revoke():return interface.write((Revoke(pins[places[0],'b-0'][0]),))
 def revoke_descriptor():return interface.write((Revoke(d_pins['context',ctx[2]][0]),))
 return interface,tuple(samples),reg,tag,7,descriptors,(revision,revoke,revoke_descriptor),w
