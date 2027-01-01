"""Actual source-attested sparse product fixture and disjoint factor metric fit."""
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from world import packet,rec,random_field,EMPTY,FACETS
from factor import residual,metric,sha
from lineage import full
FACTORS=('context','role','object')
DESC={f:f+'-descriptor27' for f in FACTORS};DROLES=('descriptor-id','descriptor-value');INPUT={f:f+'-input27' for f in FACTORS};IROLES=('input-id','input-value')
PRED=tuple(f'knowledge-{i}' for i in range(5));ROLES={p:(p+'-from',p+'-to') for p in PRED};TARGET='target-value';DESCTARGET='marker-value'
STABLE={'context':set(FACETS[:4]),'role':set(FACETS[4:]),'object':set(FACETS[::2])}
FIT=(78101,78103,78109);SIZES={78201:(256,3,2,16),78203:(512,4,3,32),78209:(256,4,3,48),78213:(512,5,4,64)}
PHASES=('initial','new_combo','new_identity','new_role','new_context','local_revision','weak_competitor','revoke_competitor','revoke_combo','same_cas_aba')
def marker_cue(desc,rng,factor,noise=.10,drop=0):
 keep=set(rng.choice(len(desc.rows),len(desc.rows)-drop,replace=False));rows=[]
 for j,(i,l,p) in enumerate(desc.rows):
  if j not in keep:continue
  if i not in STABLE[factor]:l=int(rng.integers(4,60));w=tuple(map(float,rng.dirichlet(np.ones(3))))
  else:l=int(np.clip(l+rng.integers(-max(1,int(noise*12)),max(1,int(noise*12))+1),0,63));w=tuple(map(float,(1-noise)*np.asarray(p)+noise*rng.dirichlet(np.ones(3))))
  rows.append((i,l,w))
 return Field(tuple(rows))
def dkey(tag,f,identity):return (tag,'registry',0,DESC[f],DROLES[0],identity,DROLES[1])
def ikey(tag,f,identity):return (tag,'registry',0,INPUT[f],IROLES[0],identity,IROLES[1])
def fit_world(seed):
 rng=np.random.default_rng(seed);tag='fit27-'+str(seed);ids={f:[f'{tag}-{f}-{i}' for i in range(6)] for f in FACTORS};samples=[f'{tag}-sample-{i}' for i in range(3*6*5)];schema={DESC[f]:DROLES for f in FACTORS}|{INPUT[f]:IROLES for f in FACTORS};owner=KnowledgeBody(tag,sum(ids.values(),[])+samples+[DESCTARGET],schema,deep_limit=4096);reg=(tag,'registry',0);rows=[];banks={};n=0
 for f,items in ids.items():
  banks[f]={}
  for ident in items:
   v=random_field(rng);rec(owner,tag,'descriptor-'+ident,ident,DESC[f],DESCTARGET,EMPTY,v,reg);a=full(owner,dkey(tag,f,ident));require(a.evidence.status=='observed' and len(a.evidence.groups)>=2,'fit descriptor unqualified');banks[f][ident]=(a.paired,a.evidence.pins)
  for ident in items:
   for j in range(5):
    q=samples[n];n+=1;v=marker_cue(banks[f][ident][0],rng,f,.06+.05*j,2 if j==4 else 0);rec(owner,tag,'input-'+q,q,INPUT[f],DESCTARGET,EMPTY,v,reg);a=full(owner,ikey(tag,f,q));require(a.evidence.status=='observed' and len(a.evidence.groups)>=2,'fit marker unqualified');rows.append((f,ident,a.paired,a.evidence.pins))
 return banks,rows

def train():
 pos={f:np.zeros(8) for f in FACTORS};neg={f:np.zeros(8) for f in FACTORS};pn={f:np.zeros(8) for f in FACTORS};nn={f:np.zeros(8) for f in FACTORS};proofs=[]
 for seed in FIT:
  banks,rows=fit_world(seed)
  for f,label,x,pins in rows:
   proofs.append((seed,f,label,sha((pins,x.rows))))
   for k,(v,p) in banks[f].items():
    d,m=residual(x,v)
    if k==label:pos[f]+=d*m;pn[f]+=m
    else:neg[f]+=d*m;nn[f]+=m
 weights=[]
 for f in FACTORS:
  require(np.all(pn[f]>0)&np.all(nn[f]>0),'fit facet support')
  a=pos[f]/pn[f];b=neg[f]/nn[f];w=np.clip((b-a)/(a+.01),.02,20.);w/=w.sum();weights.append((f,tuple(map(float,w))))
 return dict(version='purple.theta27.v1',factor_weights=tuple(weights),fit_worlds=FIT,source_examples=len(proofs),source_proof_sha=sha(proofs))

def target_key(tag,c,p,o):return (tag,c,0,p,ROLES[p][0],o,ROLES[p][1])
def build(seed):
 width,nc,nr,no=SIZES[seed];rng=np.random.default_rng(seed);tag='adapt-'+str(seed);contexts=tuple(tag+f'-context-{j}' for j in range(nc+1));objects=tuple(tag+f'-object-{j}' for j in range(no+1));roles=PRED[:nr+1];targets=tuple(tag+f'-target-{i}' for i in range(no+1));schema={p:ROLES[p] for p in roles}|{DESC[f]:DROLES for f in FACTORS};owner=KnowledgeBody(tag,list(contexts)+list(objects)+list(roles)+list(targets)+[DESCTARGET,tag+'-other-target'],schema,deep_limit=4096)
 axes=(contexts,roles,objects);markers={f:{v:random_field(rng) for v in axis} for f,axis in zip(FACTORS,axes)};markers['object'][objects[1]]=markers['object'][objects[0]] # true descriptor aliases
 fields={};base_fields={o:random_field(rng) for o in objects};base_fields[objects[1]]=base_fields[objects[0]]
 reg=(tag,'registry',0);records={};desc_records={}
 for f,axis in zip(FACTORS,axes):
  for ident in axis[:-1]:
   eid='descriptor-'+ident;pins=rec(owner,tag,eid,ident,DESC[f],DESCTARGET,EMPTY,markers[f][ident],reg);desc_records[f,ident]=(eid,pins)
 # Sparse source roster ~13%; force existing alias pair competitor and distant stable.
 observed={(contexts[0],roles[0],objects[0]),(contexts[-2],roles[-2],objects[-2])};missing=(contexts[0],roles[0],objects[1])
 for c in contexts[:-1]:
  for p in roles[:-1]:
   for o in objects[:-1]:
    if (c,p,o)!=missing and rng.random()<.13:observed.add((c,p,o))
 for c,p,o in sorted(observed):
  t=targets[objects.index(o)];v=base_fields[o];eid='event-'+c+'-'+p+'-'+o;pins=rec(owner,tag,eid,o,p,t,EMPTY,v,(tag,c,0));records[c,p,o]=(eid,t,pins);fields[c,p,o]=v
 # Latent future fields are synthetic target values only, not source evidence.
 future={'combo':missing,'identity':(contexts[0],roles[0],objects[-1]),'role':(contexts[0],roles[-1],objects[2]),'context':(contexts[-1],roles[0],objects[3])}
 for k in future.values():fields[k]=base_fields[k[2]]
 body=BodyInterface(Memory.acquire(owner,tuple(schema),width=width,seed=seed),owner)
 return dict(seed=seed,width=width,tag=tag,axes=axes,markers=markers,fields=fields,records=records,desc_records=desc_records,body=body,missing=missing,future=future,targets=targets,base_fields=base_fields,distant=(contexts[-2],roles[-2],objects[-2]),chosen=(contexts[0],roles[0],objects[0]),revised_field=random_field(rng),rng=rng)
def new_descriptor(w,f,ident):
 eid='descriptor-'+ident;scope=(w['tag'],'registry',0);v=w['markers'][f][ident];return tuple(Write(packet(eid,f'{w["tag"]}-witness-{g}',ident,DESC[f],DESCTARGET,EMPTY,v,scope),None) for g in (0,1))
def new_target(w,key):
 c,p,o=key;t=w['targets'][w['axes'][2].index(o)];v=w['fields'][key];eid='event-'+c+'-'+p+'-'+o
 return tuple(Write(packet(eid,f'{w["tag"]}-witness-{g}',o,p,t,EMPTY,v,(w['tag'],c,0)),None) for g in (0,1))
def live_event(w,key):
 c,p,o=key;eid='event-'+c+'-'+p+'-'+o
 return [(pin,row) for pin,row in w['body'].owner._active.values() if row.scope==w['tag'] and row.event==eid]
def mutations(w):
 yield 'new_combo',new_target(w,w['future']['combo'])
 for f,phase in (('object','new_identity'),('role','new_role'),('context','new_context')):
  key=w['future'][phase.split('_')[1]];ident=key[FACTORS.index(f)]
  yield phase,new_descriptor(w,f,ident)+new_target(w,key)
 key=w['chosen'];c,p,o=key;prior=live_event(w,key);v=w['revised_field'];eid=prior[0][1].event
 yield 'local_revision',tuple(Write(packet(eid,row.group,o,p,row.right,EMPTY,v,(w['tag'],c,0),revision=row.revision+1),row.revision) for pin,row in prior)
 yield 'weak_competitor',(Write(packet('weak-competing27','other-single-witness',o,p,w['tag']+'-other-target',EMPTY,w['base_fields'][o],(w['tag'],c,0)),None),)
 weak=[pin for pin,row in w['body'].owner._active.values() if row.event=='weak-competing27'];require(len(weak)==1,'weak competitor receipt missing');from experiments.knowledge_core_unification.hkb.body import _receipt
 yield 'revoke_competitor',tuple(Revoke(_receipt(pin)) for pin in weak)
 yield 'revoke_combo',tuple(Revoke(_receipt(pin)) for pin,row in live_event(w,w['future']['combo']))
 # Authentic source-only ABA receipt replica; temporary fixture source body has no M.
 rep=KnowledgeBody.loads(w['body'].owner.dumps());scope=(w['tag']+'-aba','outside',0);o=w['axes'][2][0];p=w['axes'][1][0];v=w['base_fields'][o];target=w['targets'][0]
 ops=tuple(Write(packet('aba-source27',f'aba-witness-{g}',o,p,target,EMPTY,v,scope),None) for g in (0,1));pins=tuple(rep.write(x.packet,expected_prior=None).receipt for x in ops);del rep
 yield 'same_cas_aba',ops+tuple(Revoke(x) for x in pins)
