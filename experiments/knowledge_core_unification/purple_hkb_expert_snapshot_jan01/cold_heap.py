import time,tracemalloc
from pathlib import Path
from snapshot import Sender,Receiver
from matrix import MatrixDirectory
from compact import CompactCapability
from bench17 import lock
from bench18 import expand
from panel import create,SPLITS
from scaled_world import create as held_create
from experiments.knowledge_core_unification.hkb.contract import encode,require
tr=[create(s,'train') for s in SPLITS['train']];ca=[create(s,'cal') for s in SPLITS['cal']];cap=CompactCapability(tr,ca,lock());w=held_create(70117,'held');b=w['interface'];reg=w['registry'];d=MatrixDirectory(b,reg,reg[0],7,('content','content2'));expand(w,d,4,128);out={}
tracemalloc.start();t=time.perf_counter_ns();s=Sender(d,cap);ns=time.perf_counter_ns()-t;cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop();out['sender']=dict(traced_ns=ns,current_allocated=cur,peak_allocated=peak,snapshot_bytes=len(s.snapshot),existing_matrix=d.footprint())
tracemalloc.start();t=time.perf_counter_ns();r=Receiver(b,reg,reg[0],7,('content','content2'),cap,s.snapshot);ns=time.perf_counter_ns()-t;cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop();out['receiver']=dict(traced_ns=ns,current_allocated=cur,peak_allocated=peak,snapshot_bytes=len(r.snapshot),independent_matrix=r.directory.footprint());require(r.snapshot==s.snapshot,'receiver snapshot mismatch');Path('cold-heap.json').write_bytes(encode(out));print(out)
