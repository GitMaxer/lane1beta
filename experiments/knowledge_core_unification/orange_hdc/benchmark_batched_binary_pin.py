import json,time,statistics,tracemalloc,sys
from pathlib import Path
import numpy as np
from binary_dht_pin import binary_pin
from batched_binary_dht_pin import batched_pin
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def run(seed,cap):
    h=SBCVSAShardedHippocampus(shard_capacity=cap,seed=seed);r=np.random.default_rng(seed)
    for i in range(cap):
        h.store_composite_episode([tuple(map(int,c))for c in r.integers(0,64,(4,16))],
                                  salience=float(r.random()),concepts=[f'group:{i%32}',f'meta:{i%7}'])
    a=binary_pin(h);assert a==batched_pin(h);times=[[],[]]
    for j in range(6):
        for i in ((0,1)if j%2==0 else(1,0)):
            fn=(binary_pin,batched_pin)[i];t=time.perf_counter();z=fn(h);times[i].append(time.perf_counter()-t);assert z==a
    peaks=[]
    for fn in(binary_pin,batched_pin):
        tracemalloc.start();assert fn(h)==a;_,p=tracemalloc.get_traced_memory();tracemalloc.stop();peaks.append(p)
    return dict(seed=seed,capacity=cap,exact_equal=True,reference_s=times[0],batched_s=times[1],reference_peak=peaks[0],batched_peak=peaks[1],pin=a)
if __name__=='__main__':
    dest=Path(sys.argv[1]);out={'status':'in_progress','rows':[]}
    def save():
        t=dest.with_suffix('.tmp');t.write_text(json.dumps(out,indent=2));t.replace(dest)
    save()
    for seed in(11001,11003,11007,11009):
        for cap in(128,512,4096,9600):
            out['rows'].append(run(seed,cap));save()
    out['status']='complete';save()
