import json,time,statistics
import torch
from experiments.knowledge_core_unification.yellow.y610.cfast.fast import exact_sha256
from ziwago.organism.trainer_handoff import data_sha256

def run():
 torch.set_num_threads(1);g=torch.Generator().manual_seed(60901);a=torch.rand((25_932_612,),generator=g,dtype=torch.float32)
 # Synthetic dominant leaf ~103.7MB + metadata-heavy dictionaries and lists.
 x={'weights':a,'repeat':a,'lexicon':{f'token_{i}':i for i in range(50_257)},'reverse':{i:f'token_{i}' for i in range(50_257)},'metadata':{f'field_{i}':[i,float(i),bool(i%2),a[i:i+8]] for i in range(3000)},'merges':[(f'left_{i}',f'right_{i}') for i in range(50000)]}
 expected=data_sha256(x);assert exact_sha256(x)==expected;rows=[]
 for cycle in range(3):
  for label in ('A','B','B','A'):
   t=time.perf_counter();v=data_sha256(x) if label=='A' else exact_sha256(x);elapsed=time.perf_counter()-t;assert v==expected;rows.append(dict(cycle=cycle,label=label,seconds=elapsed,sha=v))
 A=[r['seconds'] for r in rows if r['label']=='A'];B=[r['seconds'] for r in rows if r['label']=='B'];return dict(scope='detached CPU synthetic metadata and single large leaf, not actual native owner',native_ticks=0,logical_large_bytes=a.numel()*a.element_size(),vocab_items=100514,metadata_items=3000,merge_items=50000,rows=rows,median_reference=statistics.median(A),median_c_exact=statistics.median(B),ratio=statistics.median(A)/statistics.median(B))
if __name__=='__main__':print(json.dumps(run(),indent=2))
