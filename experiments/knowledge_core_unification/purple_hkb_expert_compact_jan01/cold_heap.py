import time,tracemalloc
from pathlib import Path
from bench17 import cold,lock
from compact import CompactCapability,QueryDirectory,deep_size
from panel import create,SPLITS
from experiments.knowledge_core_unification.hkb.contract import encode,require
tr=[create(s,'train') for s in SPLITS['train']];ca=[create(s,'cal') for s in SPLITS['cal']];x=lock();out={}
for n,fn in [('old',lambda:cold(tr,ca,x)),('compact',lambda:CompactCapability(tr,ca,x))]:
 tracemalloc.start();t=time.perf_counter_ns();a=fn();ns=time.perf_counter_ns()-t;current,peak=tracemalloc.get_traced_memory();tracemalloc.stop();require(a.validity()=={'context':True,'role':True},'unqualified bootstrap');out[n]=dict(traced_ns=ns,current_allocated=current,peak_allocated=peak,index_python_bytes=deep_size(a.refs) if n=='old' else a.footprint()['python_index_bytes']);print(n,out[n],flush=True);del a
w=create(68117,'held');b=w['interface'];reg=w['registry'];tracemalloc.start();t=time.perf_counter_ns();d=QueryDirectory(b,reg,reg[0],7,('content','content2'));ns=time.perf_counter_ns()-t;cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop();out['directory']=dict(traced_ns=ns,current_allocated=cur,peak_allocated=peak,roster=d.footprint());Path('cold-heap.json').write_bytes(encode(out))
