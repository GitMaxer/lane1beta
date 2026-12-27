"""Run from candidate repo root, exact baseline memory/hippocampus.py is argv[1].
Real synthetic DHT stores and links only, no user data or GPU.
"""
import os,sys,ast,textwrap,time,random,statistics,json
sys.path.insert(0,os.getcwd())
import torch
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.memory import hippocampus as hm
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
torch.set_num_threads(1)
src=open(sys.argv[1]).read()
node=next(n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef) and n.name=='ppr_associative_recall')
scope=dict(vars(hm));exec(textwrap.dedent(ast.get_source_segment(src,node)),scope);base_fn=scope['ppr_associative_recall']
def build(n):
 d=SBCVSAShardedHippocampus(seed=7)
 for i in range(n):
  d.store_composite_episode([tuple((i*(j+1)+j*3+k*13)%64 for k in range(16)) for j in range(4)],
    concepts=['c'+str(i%min(64,n))],salience=float(i%5)/5+.2)
 for i in range(n):
  for offset in (3,7,17,31,63,127,255):
   j=(i+offset)%n
   if i!=j:d.link_episodes(i,j,weight=(offset%7+1)*.125,bidirectional=False)
 return d
def sha(x):return data_sha256(export_runtime_tree(x))

rows=[]
for n in [128,512,1024]:
 d=build(n)
 for i in range(63):d.bind_concept_edge('c'+str(i),'c'+str(i+1),.5)
 before=sha(d);kwargs=dict(seed_episode_ids=[0,1],seed_concepts=['c0'],max_iters=15,top_k=5)
 fns={'base':lambda:base_fn(d,**kwargs),'candidate':lambda:d.ppr_associative_recall(**kwargs)}
 a=fns['base']();assert a==fns['candidate']()
 cpu={k:[] for k in fns};wall={k:[] for k in fns}
 for rep in range(7):
  labels=list(fns) if rep%2==0 else list(reversed(fns))
  for name in labels:
   w=time.perf_counter();p=time.process_time();r=fns[name]();
   cpu[name].append((time.process_time()-p)*1000);wall[name].append((time.perf_counter()-w)*1000)
   assert r==a
 assert sha(d)==before
 row=dict(n=n,iters=15,edges=sum(map(len,d.ppr_adj.values())),concept_edges=sum(map(len,d.concept_adj.values())),state_sha=before,report=a,exact=True,
   raw_cpu_ms=cpu,raw_wall_ms=wall,median_cpu_ms={k:statistics.median(v) for k,v in cpu.items()},
   median_wall_ms={k:statistics.median(v) for k,v in wall.items()},
   cpu_speedup=statistics.median(cpu['base'])/statistics.median(cpu['candidate']))
 print(json.dumps(row,sort_keys=True),flush=True)
