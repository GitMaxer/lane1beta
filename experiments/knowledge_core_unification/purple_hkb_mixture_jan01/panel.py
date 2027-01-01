"""Fresh source-disjoint Atlas worlds, one HKB width per world."""
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.bound_world import paired
from experiments.knowledge_core_unification.hkb.contract import LABELS,decode,encode
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from uncertainty import BatchBank

FACETS=(2,8,17,27,35,43,50,62)
ROLES=("agent","patient")
SPLITS={'train':(57001,57011,57017,57023),'cal':(57101,57103,57119,57131),'held':(57203,57221,57223,57241,57251,57259,57269,57271)}
def width(split,seed):return (256,512)[SPLITS[split].index(seed)%2]
def new(rng):
 return Field(tuple((i,int(rng.integers(8,56)),tuple(map(float,rng.dirichlet(np.ones(3)*.65)))) for i in FACETS))
def mask(a,indices):return Field(tuple(row for j,row in enumerate(a.rows) if j in indices))
def perturb(a,rng,s=.12,missing=0):
 rows=[];drop=set(rng.choice(len(a.rows),missing,replace=False)) if missing else set()
 for n,(i,l,p) in enumerate(a.rows):
  if n in drop:continue
  rows.append((i,int(np.clip(l+rng.integers(-max(1,int(s*20)),max(1,int(s*20))+1),0,63)),tuple(map(float,(1-s)*np.array(p)+s*rng.dirichlet(np.ones(3))))))
 return Field(tuple(rows))
def mix(a,b,alpha):
 bm={i:(l,p) for i,l,p in b.rows}
 return Field(tuple((i,int(round(alpha*l+(1-alpha)*bm[i][0])),tuple(alpha*np.array(p)+(1-alpha)*np.array(bm[i][1]))) for i,l,p in a.rows if i in bm))
def make(split,seed,n=14):
 rng=np.random.default_rng(seed);tag=f'{split}-{seed}';w=width(split,seed)
 places=((f'world-{tag}',f'north-{tag}',7),(f'world-{tag}',f'south-{tag}',7))
 ids=[f'{tag}-obj-{i}' for i in range(n)]; reverse=[f'{tag}-out-{i}' for i in range(n)]; extra=[f'{tag}-duplicate',f'{tag}-conflict',f'{tag}-unknown']
 owner=KnowledgeBody(f'owner-{tag}',ids+reverse+extra,{'sense':ROLES})
 values={};groups={};receipts=[]
 for pi,place in enumerate(places):
  f=[new(rng) for i in ids];b=[new(rng) for i in ids]
  # Exact/near cross-context overlap independent of queried location.
  if pi:
   f[1]=values[places[0],'agent'][1];f[2]=perturb(values[places[0],'agent'][2],rng,.035)
   f[3]=mask(values[places[0],'agent'][3],(0,1,2,4,6,7))
  f[12]=perturb(f[11],rng,.04);f[13]=mask(f[13],(0,1,2,4,6));b[13]=mask(b[13],(1,2,3,5,7))
  values[place,'agent']=f;values[place,'patient']=b
  def write(l,r,bf,af,event,count):
   for g in range(count):
    obj=decode(paired(event,f'{tag}-witness-{g}','fit',l,'sense',r,{i:p for i,v,p in bf.rows},{i:p for i,v,p in af.rows},place=place))
    obj['before_levels']={LABELS[i]:v for i,v,p in bf.rows};obj['after_levels']={LABELS[i]:v for i,v,p in af.rows}
    receipts.append(owner.write(encode(obj)).receipt)
  for i,(l,r) in enumerate(zip(ids,reverse)):
   count=(2,3,4)[i%3];groups[place,i]=count;write(l,r,b[i],f[i],f'event-{pi}-{i}',count)
  write(extra[0],reverse[1],Field(()),f[0],f'dup-{pi}',2)
  conflict=new(rng);values[place,'conflict']=conflict
  # Separate groups same event different target: not qualified evidence.
  for gi,target in enumerate((reverse[0],extra[2])):
   obj=decode(paired(f'conflict-{pi}',f'{tag}-witness-{gi}','fit',extra[1],'sense',target,{}, {i:p for i,v,p in conflict.rows},place=place))
   obj['after_levels']={LABELS[i]:v for i,v,p in conflict.rows};receipts.append(owner.write(encode(obj)).receipt)
 m=Memory.acquire(owner,('sense',),width=w,seed=seed);s=SealedMemory(m)
 banks={(place,r):BatchBank(s,owner,place,'sense',r,t) for place in places for r,t in (ROLES,ROLES[::-1])}
 cases=[]
 for pi,place in enumerate(places):
  f=values[place,'agent'];b=values[place,'patient'];other=places[1-pi];fo=values[other,'agent']
  def add(role,label,cue,target=None):cases.append((place,role,label,cue,(*place,'sense',role,target,ROLES[1-ROLES.index(role)]) if target else None))
  for i in range(4,11):
   for strength,drop,label in ((.08,0,'clean_noise'),(.28,0,'noisy'),(.12,3,'sparse_cue')):add('agent',label,perturb(f[i],rng,strength,drop),ids[i])
   add('patient','true_reverse',perturb(b[i],rng,.10),reverse[i])
  for i in (4,6,8):
   for a in (.5,.7,.82,.88):
    add('agent','mixed_balanced' if a==.5 else 'mixed_weak',mix(f[i],f[i+1],a))
    add('agent','mixed_sparse',perturb(mix(f[i],f[i+1],a),rng,.06,3))
   add('agent','wrong_context',perturb(fo[i],rng,.05));add('agent','wrong_role',perturb(b[i],rng,.08));add('agent','unknown',new(rng))
  for i in (1,2,3):
   # Explicitly ambiguous origin despite a supplied context; true typed provenance
   # is unavailable. Even the exact known vector cannot establish its context.
   add('agent','context_overlap',fo[i]);add('agent','context_overlap_sparse',perturb(fo[i],rng,.05,min(3,len(fo[i].rows)-3)))
  add('agent','exact_duplicate',f[0]);add('agent','near_duplicate',mix(f[11],f[12],.5));add('agent','near_duplicate_positive',perturb(f[11],rng,.025),ids[11])
  add('agent','sparse_source',perturb(f[13],rng,.06),ids[13]);add('patient','sparse_source',perturb(b[13],rng,.06),reverse[13]);add('agent','conflict',values[place,'conflict'])
 return owner,s,banks,cases,places
