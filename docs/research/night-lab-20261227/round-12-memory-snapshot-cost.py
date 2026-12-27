"""Run from repository root; public synthetic in-memory portable memory fixtures.
No checkpoints written, no GPU or private data.
"""
import os,sys,time,io,statistics,json
sys.path.insert(0,os.getcwd())
import torch
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
torch.set_num_threads(1)
def bytes_(state):
 b=io.BytesIO();torch.save(state,b);return b.tell()
for n in [128,512,1024]:
 d=SBCVSAShardedHippocampus(seed=7)
 for i in range(n):
  d.store_composite_episode([tuple((i*(j+1)+j*3+k*13)%64 for k in range(16)) for j in range(4)],
                             salience=.2+float(i%5)/5.)
 for i in range(n):
  for off in (3,7,17,31,63,127):
   j=(i+off)%n
   if i!=j:d.link_episodes(i,j,.4,bidirectional=False)
 before=data_sha256(export_runtime_tree(d));fns={'present':lambda:export_runtime_tree(d),'diagnostic_omit':lambda:export_runtime_tree(d,exclude=('_ppr_incoming',))}
 raw={k:[] for k in fns};sizes={k:bytes_(f()) for k,f in fns.items()}
 for rep in range(5):
  labels=list(fns) if rep%2==0 else list(reversed(fns))
  for k in labels:
   t=time.process_time();snap=fns[k]();raw[k].append((time.process_time()-t)*1000)
 assert data_sha256(export_runtime_tree(d))==before
 print(json.dumps(dict(n=n,edges=sum(map(len,d.ppr_adj.values())),incoming_entries=sum(map(len,d._ppr_incoming.values())),
                       bytes=sizes,raw_export_cpu_ms=raw,median_cpu_ms={k:statistics.median(v) for k,v in raw.items()},
                       state_sha=before,diagnostic_not_applied=True),sort_keys=True),flush=True)
