import sys,json,time,statistics,tracemalloc,hashlib,copy
from pathlib import Path
import numpy as np
from binary_dht_pin import binary_pin
from transactional_retention import canonical_value
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def old(h):return hashlib.sha256(json.dumps(canonical_value(vars(h)),separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def run(seed,cap):
 h=SBCVSAShardedHippocampus(shard_capacity=cap,seed=seed);r=np.random.default_rng(seed+cap)
 for i in range(cap):h.store_composite_episode([tuple(map(int,c))for c in r.integers(0,64,(4,16))],salience=float(r.random()),concepts=[f'group:{i%32}'])
 result={}
 for mode,fn in [('json',old),('binary',binary_pin)]:
  times=[];pin=None
  for _ in range(3):
   t=time.perf_counter();z=fn(h);times.append(time.perf_counter()-t);assert pin is None or pin==z;pin=z
  tracemalloc.start();fn(h);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();result[mode]=dict(s=times,peak_python_allocated_bytes=peak,pin=pin)
 q=copy.deepcopy(h);assert binary_pin(q)==result['binary']['pin']and old(q)==result['json']['pin'];q.gamma_tick_counter+=1;assert binary_pin(q)!=result['binary']['pin']and old(q)!=result['json']['pin'];return dict(seed=seed,capacity=cap,residents=len(h.episodes_vsa),bucket_rows=h.index_size(),edges=sum(len(x)for x in h.ppr_adj.values()),result=result)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[]
 for seed in(9561,9563,9567,9569):
  for cap in(128,512,4096,9600):
   out.append(run(seed,cap));print(seed,cap,flush=True);p.write_text(json.dumps(dict(status='in_progress',rows=out),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
