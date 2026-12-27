"""Run from candidate repo root, exact baseline memory/hippocampus.py is argv[1].
Real synthetic DHT stores and links only, no user data or GPU.
"""
import os,sys,ast,textwrap,json,random,struct
sys.path.insert(0,os.getcwd())
import torch
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.memory import hippocampus as hm
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
torch.set_num_threads(1)
def instrument(path):
 src=open(path).read()
 node=next(n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef) and n.name=='ppr_associative_recall')
 fn=ast.Module(body=[node],type_ignores=[])
 returns=[x for x in ast.walk(node) if isinstance(x,ast.Return)]
 last=max(returns,key=lambda x:x.lineno)
 # Expose unrounded local probabilities/parent order, without changing computation.
 last.value.keys += [ast.Constant(k) for k in ('_raw_ep','_raw_ranked','_ep_parent','_raw_concept','_concept_parent')]
 last.value.values += [ast.Name(id='p_curr',ctx=ast.Load()),ast.Name(id='ranked_eps',ctx=ast.Load()),ast.Name(id='parent_map',ctx=ast.Load()),
                        ast.parse("locals().get('c_curr', {})",mode='eval').body,ast.parse("locals().get('c_parent', {})",mode='eval').body]
 ast.fix_missing_locations(fn)
 scope=dict(vars(hm));exec(compile(fn,path,'exec'),scope)
 return scope['ppr_associative_recall']
old=instrument(sys.argv[1])
new=instrument(os.path.join(os.getcwd(),'ziwago/memory/hippocampus.py'))
def sha(x):return data_sha256(export_runtime_tree(x))
def enc(v):
 if isinstance(v,float):return {'float64_hex':struct.pack('<d',v).hex()}
 if isinstance(v,dict):return [[k,enc(a)] for k,a in v.items()]
 if isinstance(v,(list,tuple)):return [enc(a) for a in v]
 return v
rows=[]
for n in [7,32,128]:
 d=SBCVSAShardedHippocampus(seed=7)
 for i in range(n):
  d.store_composite_episode([(i%64,)*16]*4,concepts=['c'+str(i%min(16,n))])
 rng=random.Random(77)
 for i in range(n):
  for off in (2,3,7,17,31):
   j=(i+off)%n
   if i!=j:d.link_episodes(i,j,rng.choice([.125,.25,.5,1.]),bidirectional=False)
 for i in range(min(16,n)-1): d.bind_concept_edge('c'+str(i),'c'+str(i+1),.5)
 for mutation in range(3):
  anchor=sha(d)
  for alpha in [.05,.85,.95]:
   for count in [1,15]:
    for k in [1,n]:
     kw=dict(seed_episode_ids=[0,1,0],seed_concepts=['c0','c1'],max_iters=count,top_k=k,damping=alpha)
     a=enc(old(d,**kw));b=enc(new(d,**kw))
     assert a==b
     rows.append(dict(n=n,mutation=mutation,alpha=alpha,count=count,k=k,sha=anchor,raw_sha=data_sha256(a)))
  assert sha(d)==anchor
  for x in rows:print(json.dumps(x,sort_keys=True),flush=True)
  rows=[]
  if mutation==0:d.link_episodes(0,2,1e308,bidirectional=False);d.link_episodes(0,3,1e308,bidirectional=False)
  elif mutation==1:d._evict_episode(3)

