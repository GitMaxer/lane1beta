"""Independent actual Atlas source worlds with complete context/role alternatives."""
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.bound_world import paired
from experiments.knowledge_core_unification.hkb.contract import LABELS,decode,encode
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from prior_dag import Step,Chain
from recursive import Layer,Request
ROLES=('agent','patient');FACETS=(2,8,17,27,35,43,50,62)
DEV=(58001,58007);HELD=(58103,58109,58121,58127)
def create(seed,n=20,hubs=4):
 rng=np.random.default_rng(seed);tag=f'w{seed}';w=(256,512)[(DEV if seed in DEV else HELD).index(seed)%2]
 places=((tag,'north',7),(tag,'south',7));roots=[f'{tag}-root-{i}' for i in range(n)]
 mids=[f'{tag}-mid-{i}' for i in range(hubs)];last=[f'{tag}-last-{i}' for i in range(hubs)];rev=[f'{tag}-rev-{i}' for i in range(hubs)];ends=[f'{tag}-end-{i}' for i in range(hubs)];rends=[f'{tag}-rend-{i}' for i in range(hubs)]
 extra=[f'{tag}-{q}' for q in ('fork','missing','weak','conflict','cycle','bad','unknown','ghost','simple','overlaproot','overlapmid','overlaplast','overlapend')];fork,missing,weak,conflict,cycle,bad,unknown,ghost,simple,overlaproot,overlapmid,overlaplast,overlapend=extra
 b=KnowledgeBody(tag,roots+mids+last+rev+ends+rends+extra,dict.fromkeys(('a','b','c'),ROLES),deep_limit=4096)
 def rand():return Field(tuple((i,int(rng.integers(8,56)),tuple(map(float,rng.dirichlet(np.ones(3)*.65)))) for i in FACETS))
 geom={};pins={}
 def write(event,l,p,r,place,bf=None,af=None,groups=(0,1),present=True):
  bf=rand() if bf is None else bf;af=rand() if af is None else af;receipts=[]
  for g in groups:
   obj=decode(paired(place[1]+'-'+event,f'{tag}-witness-{g}','fit',l,p,r,{i:v for i,lev,v in bf.rows},{i:v for i,lev,v in af.rows},place=place))
   obj['before_levels']={LABELS[i]:lev for i,lev,v in bf.rows};obj['after_levels']={LABELS[i]:lev for i,lev,v in af.rows}
   if not present:
    obj['present']=False
    for k in ('before','after','before_levels','after_levels','intervals'):obj[k]={}
   rec=b.write(encode(obj)).receipt;receipts.append(rec)
  pins[place,event]=receipts;return bf,af
 overlap_field=rand()
 for pi,p in enumerate(places):
  for i,r in enumerate(roots):
   write(f'a-{i}-one',r,'a',mids[i%hubs],p)
   write(f'a-{i}-two',r,'a',mids[(i+1)%hubs],p)
  for j,mid in enumerate(mids):
   bf,af=write(f'b-{j}',mid,'b',last[j],p);geom[p,mid,'agent']=af
   bf,af=write(f'reverse-b-{j}',rev[j],'b',mid,p);geom[p,mid,'patient']=bf
   write(f'c-{j}',last[j],'c',ends[j],p);write(f'reverse-c-{j}',rev[j],'c',rends[j],p)
  # Special observed, unknown, weak, contradictory, cycle, negative branches.
  write('simple-a',simple,'a',mids[0],p)
  write('overlap-a',overlaproot,'a',overlapmid,p);write('overlap-b',overlapmid,'b',overlaplast,p,af=overlap_field);write('overlap-c',overlaplast,'c',overlapend,p)
  write('fork-a',fork,'a',mids[0],p);write('fork-b',fork,'a',mids[1],p)
  write('missing-a',missing,'a',mids[0],p);write('missing-b',missing,'a',ghost,p)
  write('weak-a',weak,'a',mids[0],p);write('weak-b',weak,'a',ghost,p,groups=(0,))
  write('conflicting-a',conflict,'a',mids[0],p,groups=(0,));write('conflicting-a',conflict,'a',mids[1],p,groups=(1,))
  write('cycle-a',cycle,'a',cycle,p);write('bad-a',bad,'a',mids[0],p,present=False)
 m=Memory.acquire(b,('a','b','c'),width=w,seed=seed);s=SealedMemory(m)
 def steps(pred,roles=(ROLES,)):
  return tuple(Step(p,pred,*r) for p in places for r in roles)
 opts1=steps('a');opts2=steps('b',(ROLES,ROLES[::-1]));opts3=steps('c')
 req=[];truth=[];labels=[]
 def add(start,layers,expected,label):req.append(Request((start,),tuple(layers)));truth.append(expected);labels.append(label)
 for i,r in enumerate(roots):
  j=(i+seed)%2;mid=mids[(i+j)%hubs];idx=mids.index(mid);pi=(i//2)%2;p=places[pi];role=ROLES[(i//4)%2]
  # Exact independently observed geometric cue, minor deterministic perturbation.
  # Same frozen policy as Wave5, no tune. No direct identity in cue.
  f=geom[p,mid,role];cue=Field(tuple((k,lev,tuple(.995*np.asarray(v)+.005/3)) for k,lev,v in f.rows))
  target=last[idx] if role=='agent' else rev[idx];end=ends[idx] if role=='agent' else rends[idx]
  add(r,(Layer(opts1),Layer(opts2,cue),Layer(opts3)),(r,mid,target,end),'partial_context_role')
  add(r,(Layer(opts1),Layer(opts2,cue)),(r,mid,target),'two_hop')
  # Repeated shared subquery from same starting root and cue, explicit endpoint observation.
  add(r,(Layer(opts1),Layer(opts2),Layer(opts3,required_target=end)),None,'target_only_context_overlap')
 # fixed comparable route no explicit alternative options; prior DAG/UKC share semantics.
 fixed=tuple(Step(places[0],p,*ROLES) for p in ('a','b','c'))
 add(simple,tuple(Layer((st,)) for st in fixed),(simple,mids[0],last[0],ends[0]),'exact_fixed')
 add(fork,tuple(Layer((st,)) for st in fixed),None,'fork_no_cue')
 cue=geom[places[0],mids[0],'agent'];chosen=(Layer(opts1),Layer(opts2,cue),Layer(opts3))
 for name in (missing,weak,conflict,cycle,bad,unknown):add(name,chosen,None,'control_'+name.split('-')[-1])
 # Distinct start candidates: geometry at shared second hop cannot identify root.
 req.append(Request((roots[0],roots[hubs-1]),chosen));truth.append(None);labels.append('multi_start')
 # Unknown geometry and identical context rival: no fabricated unique path.
 add(roots[0],(Layer(opts1),Layer(opts2,rand()),Layer(opts3)),None,'unknown_cue')
 add(overlaproot,(Layer(opts1),Layer(steps('b'),overlap_field),Layer(opts3)),None,'identical_context_geometry')
 # Explicit target prior can disambiguate within single known context/role only.
 add(fork,(Layer((fixed[0],)),Layer((fixed[1],)),Layer((fixed[2],),required_target=ends[0])),(fork,mids[0],last[0],ends[0]),'exact_endpoint_constraint')
 return b,s,tuple(req),tuple(truth),tuple(labels),pins,w,places,fixed,roots,mids
