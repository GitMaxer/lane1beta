import json,time,statistics
import torch
from experiments.knowledge_core_unification.yellow.y608.exact_hash import exact_sha256
from ziwago.organism.trainer_handoff import data_sha256

def run():
 torch.set_num_threads(1);g=torch.Generator().manual_seed(60701);a=[torch.rand((8_388_608,),generator=g,dtype=torch.float32) for i in range(4)]
 x={'weights':a,'repeat':a[0],'small_metadata':{f'field_{i}':[i,float(i),bool(i%2),a[i%4][:8]] for i in range(1000)}}
 expected=data_sha256(x);assert exact_sha256(x)==expected
 rows=[]
 for cycle in range(3):
  for label in ('A','B','B','A'):
   t=time.perf_counter();v=data_sha256(x) if label=='A' else exact_sha256(x);elapsed=time.perf_counter()-t;assert v==expected;rows.append(dict(cycle=cycle,label=label,seconds=elapsed,sha=v))
 A=[r['seconds'] for r in rows if r['label']=='A'];B=[r['seconds'] for r in rows if r['label']=='B'];return dict(scope='detached CPU synthetic memory, not actual native owner or wall benefit',native_ticks=0,logical_large_bytes=sum(v.numel()*v.element_size() for v in a),large_leaves=4,metadata_items=1000,rows=rows,median_native_reference=statistics.median(A),median_parallel=statistics.median(B),ratio=statistics.median(A)/statistics.median(B))
if __name__=='__main__':print(json.dumps(run(),indent=2))
