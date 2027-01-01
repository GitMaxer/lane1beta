import numpy as np
from world import rec,random_field,packet,EMPTY
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from experiments.knowledge_core_unification.hkb.contract import encode,decode,require,LABELS
from factor import sha
SEEDS=(71101,71103,71109);PRED=tuple(f'branch-{i}' for i in range(4));ROLES=('from','to');TERM='terminal';TR=('item','value');WIDTH_N=6;DEPTH=8

def create(seed,mode):
 n={74101:4,74103:8,74109:12}.get(seed,6);rng=np.random.default_rng(seed);tag=f'deep-{seed}';contexts=(tag+'-context-a',tag+'-context-b');nodes=[[f'{tag}-n-{i}-{j}' for j in range(n)] for i in range(DEPTH+1)];targets=[[f'{tag}-v-{i}-{j}' for j in range(n)] for i in range(DEPTH+1)];roles={p:ROLES for p in PRED}|{TERM:TR};b=KnowledgeBody(tag,sum(nodes,[])+sum(targets,[]),roles,deep_limit=4096);edgepins={};termpins={};links={};fields={};edgefield=random_field(rng)
 for ci,ctx in enumerate(contexts):
  loc=(tag,ctx,7)
  for l in range(DEPTH):
   for j,node in enumerate(nodes[l]):
    # Four typed alternatives; branches 0/1 deliberately converge after one hop.
    pick=tuple(map(int,rng.choice(n,3,replace=False)));dests=(pick[0],pick[0],pick[1],pick[2])
    for k,p in enumerate(PRED):
     target=nodes[l+1][dests[k]];event=f'e-{ci}-{l}-{j}-{k}';edgepins[ci,l,j,k]=rec(b,tag,event,node,p,target,EMPTY,edgefield,loc);links[ci,l,j,k]=target
  for l in (4,5,6,7,8):
   for j,node in enumerate(nodes[l]):
    # actual identical terminal geometry for j0/j1 in context B, distinct identities.
    v=fields[ci,l,0] if ci==1 and j==1 else random_field(rng);fields[ci,l,j]=v;termpins[ci,l,j]=rec(b,tag,f't-{ci}-{l}-{j}',node,TERM,targets[l][j],EMPTY,v,loc)
 width=256 if seed%10 in (1,9) else 512
 if mode=='raw':interface=BodyInterface(Memory.acquire(b,(TERM,),width=width,seed=seed),b)
 else:
  from sole_deep import make_surface
  interface=make_surface(b,seed,mode)
 qs=[]
 def add(kind,depth,cs,schedule,cue):qs.append(dict(index=len(qs),kind=kind,depth=depth,contexts=tuple(contexts[c] for c in cs),start=nodes[0][0],schedule=tuple(tuple(PRED[i] for i in allowed) for allowed in schedule),cue=cue))
 for l in (4,6,8):
  for ci in (0,1):
   # Unique deterministic path via branch0 only, exact terminal source cue.
   j=0
   for step in range(l):j=nodes[step+1].index(links[ci,step,j,0])
   v=fields[ci,l,j];add('unique',l,(ci,),[(0,)]*l,v);add('two_parallel_same_endpoint',l,(ci,),[(0,1)]*l,v);add('all_four',l,(ci,),[(0,1,2,3)]*l,v)
   # Other endpoint cue among full branches; zero known eligible if cue random.
   add('all_four_other_endpoint',l,(ci,),[(0,1,2,3)]*l,fields[ci,l,(j+2)%n]);add('unknown_terminal',l,(ci,),[(0,1,2,3)]*l,random_field(rng))
  add('both_contexts',l,(0,1),[(0,1,2,3)]*l,fields[0,l,0]);add('mixed_branch',l,(0,),[(0,2) if step%2==0 else (1,) for step in range(l)],fields[0,l,0])
 # targeted unique queries on path first branch0, plus graph-only mutations
 return dict(seed=seed,terminal_count=len(termpins),width=width,body=interface,scope=tag,contexts=contexts,nodes=nodes,targets=targets,links=links,edgepins=edgepins,termpins=termpins,fields=fields,queries=qs,edgefield=edgefield)

def mutations(w):
 b=w['body'];p=w['edgepins'][0,0,0,0];yield 'weak_first_edge',(Revoke(p[0]),)
 # missing edge roster entirely for branch1 first step; all-four still has unresolved.
 p=w['edgepins'][0,0,0,1];yield 'missing_first_edge',tuple(Revoke(x) for x in p)
 # actual cyclic edge: branch2 from layer1 node1 back to exact start. Need new event
 # revision permitted only if source partition identity unchanged? use new rows plus revoke old.
 p=w['edgepins'][0,1,1,2];loc=(w['scope'],w['contexts'][0],7);ops=tuple(Revoke(x) for x in p)+tuple(Write(packet('cycle-replace',f'{w["scope"]}-cycle-witness-{g}',w['nodes'][1][1],PRED[2],w['nodes'][0][0],EMPTY,w['edgefield'],loc),None) for g in (0,1));yield 'cyclic_branch',ops
 # context B actual forward competitor with same typed anchor, different endpoint.
 loc=(w['scope'],w['contexts'][1],7);old=w['links'][1,0,0,0];target=next(x for x in w['nodes'][1] if x!=old);ops=tuple(Write(packet('conflict-relation',f'{w["scope"]}-conflict-witness-{g}',w['nodes'][0][0],PRED[0],target,EMPTY,w['edgefield'],loc),None) for g in (0,1));yield 'conflicting_branch',ops
