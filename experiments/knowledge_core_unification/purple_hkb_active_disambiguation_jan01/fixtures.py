import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from world import rec,random_field,packet,EMPTY
from snapshot_graph import GraphSnapshot
from panel import PRED,ROLES,TERM,TR
from active import QUESTIONS,OPRED,OROLES,enumerate_complete
DEV=(75101,75103,75109);HELD=(75201,75203,75209,75213)
ARMS=('uniform','calibrated','static','lookahead','all')
# World-specific availability profile; actual hidden observation only revealed on requested action.
PROBS=(.83,.74,.34,.64,.46,.91,.72)
KINDS=('clean','clean','partial','partial','partial','mixed','mixed','unknown','misinformation')
def build(seed,arm_names=ARMS):
 rng=np.random.default_rng(seed);tag='active-'+str(seed);ctx=(tag+'-a',tag+'-b');nodes=[[tag+f'-n-{i}-{j}' for j in range(3)] for i in range(5)];targets=[tag+f'-v-{j}' for j in range(3)]
 ids=[qid(tag,k,a) for k in range(len(KINDS)) for a in arm_names];types={p:ROLES for p in PRED}|{TERM:TR}|{p:OROLES for p in OPRED}
 b=KnowledgeBody(tag,list(ctx)+sum(nodes,[])+targets+list(PRED)+ids+[tag+'-foreign-value'],types,deep_limit=4096);edgefield=random_field(rng);fields=[random_field(rng) for _ in range(2)]
 links={}
 for ci,c in enumerate(ctx):
  for l in range(4):
   for j,node in enumerate(nodes[l]):
    # role branches converge in some positions, diverge in others; exact roles remain separate.
    first=int(rng.integers(3));second=first if (ci+l+j)%3==0 else (first+1+int(rng.integers(2)))%3
    for k,jj in enumerate((first,second)):
     target=nodes[l+1][jj];links[ci,l,j,k]=target;rec(b,tag,f'edge-{ci}-{l}-{j}-{k}',node,PRED[k],target,EMPTY,edgefield,(tag,c,7))
  for j,node in enumerate(nodes[-1]):
   rec(b,tag,f'term-{ci}-{j}',node,TERM,targets[j],EMPTY,fields[(j+ci)%2],(tag,c,7))
 body=BodyInterface(Memory.acquire(b,(TERM,),width=256 if seed%10<7 else 512,seed=seed),b);s=GraphSnapshot(body,tag)
 base=dict(depth=4,contexts=ctx,start=nodes[0][0],schedule=((PRED[0],PRED[1]),)*4,cue=fields[0]);g,r,paths=enumerate_complete(s,base);require(1<len(paths)<=64,'actual competing path fixture')
 rng2=np.random.default_rng(seed+100000);cases=[]
 for i,kind in enumerate(KINDS):
  q=dict(base);truth=() if kind=='unknown' else (paths[int(rng2.integers(len(paths)))],)
  if kind=='unknown':q['cue']=random_field(rng2)
  if kind=='mixed':
   a=truth[0];other=[p for p in paths if p!=a];b2=other[int(rng2.integers(len(other)))];truth=(a,b2)
  # Source misinformation: coherent qualified observations of another real possible path.
  observed=truth
  if kind=='misinformation':
   other=[p for p in paths if p!=truth[0]];observed=(other[int(rng2.integers(len(other)))],)
  obs={}
  for n,name in enumerate(QUESTIONS):
   available=(kind=='clean' or kind=='misinformation' or rng2.random()<PROBS[n]);weak=(kind not in ('clean','misinformation') and rng2.random()<.14)
   if kind=='unknown':values=(tag+'-foreign-value',) if available else ()
   else:values=tuple(sorted({p.val(name) for p in observed})) if available else ()
   obs[name]=(values,weak)
  cases.append(dict(i=i,kind=kind,q=q,truth=truth,observed=observed,external=obs))
 return dict(seed=seed,tag=tag,body=body,snapshot=s,cases=cases,paths=paths,edgefield=edgefield,arms=arm_names)
def qid(tag,i,arm):return f'{tag}-query-{i}-{arm}'
def location(w,case,arm):return (w['tag']+'-queries',qid(w['tag'],case['i'],arm))
def operations(w,case,arm,name):
 # This separate fixture provider is the only access to unrequested observations and latent truth.
 scope,ident=location(w,case,arm);values,weak=case['external'][name];out=[]
 for j,value in enumerate(values):
  event=ident+'-'+name+'-'+str(j)
  for g in range(1 if weak else 2):
   out.append(Write(packet(event,f'{event}-witness-{g}',ident,'observe-'+name,value,EMPTY,w['edgefield'],(scope,'query-evidence',0)),None))
 return tuple(out)
def observe(w,case,arm,name):
 s=w['snapshot'];ops=operations(w,case,arm,name);before=s.state
 if ops:change=s.update(ops);require(s.state[1:]==before[1:] and s.state[0]>before[0] and not change['geometry_changed'] and not change['affected'],'query-source observation modified graph M')
 return dict(writes=len(ops),before=before,after=s.state)
