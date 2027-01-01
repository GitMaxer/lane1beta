import time,tracemalloc
from pathlib import Path
from large_world import create
from terminal_delta import TerminalDelta
from snapshot_graph import GraphSnapshot
from experiments.knowledge_core_unification.hkb.contract import encode,require
w=create(73109);body=w['body'];out={};oldp=None
for name,fn in [('full',lambda:GraphSnapshot(body,w['scope'])),('delta_batch',lambda:TerminalDelta(body,w['scope']))]:
 tracemalloc.start();t=time.perf_counter_ns();a=fn();ns=time.perf_counter_ns()-t;cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop();out[name]=dict(traced_ns=ns,current_allocated=cur,peak_allocated=peak,memory=a.memory(),snapshot_sha=a.snapshot_sha)
 if oldp is None:oldp=a.proof_snapshot
 else:require(a.proof_snapshot==oldp,'cold exact source proof mismatch')
 print(name,out[name],flush=True);del a
Path('cold-heap.json').write_bytes(encode(out))
