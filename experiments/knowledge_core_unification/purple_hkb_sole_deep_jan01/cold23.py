import time,tracemalloc
from pathlib import Path
from sole_world import create
from sole_deep import SoleSnapshot
from snapshot_graph import GraphSnapshot
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
out=[]
# Independent cold source/authority allocation sample, 40 actual terminals.
for mode in ('raw','flat','compact','persistent'):
 tracemalloc.start();t=time.perf_counter_ns();w=create(74101,mode);ns=time.perf_counter_ns()-t;cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop();b=w['body'];source=dict(traced_ns=ns,current_allocated=cur,peak_allocated=peak,numeric_type=type(b.gate.issued.memory).__name__,authority_heap=heap(b.gate))
 if mode!='raw':source['allocation']=b.gate.allocation()
 else:
  from experiments.knowledge_core_unification.purple_compact_sole_jan01.gate import source_cost
  m=b.gate.issued.memory;a=m.allocation();s=source_cost(b.owner,b.gate.incidence,b.gate.issued.root);numeric=a['payload']+a['directory']+a['generation_and_epoch'];pins=8*len(m.pages)+128;source['allocation']=s|dict(m_wire=numeric,m_payload=a['payload'],m_directory=a['directory'],m_generation_epoch=a['generation_and_epoch'],authority_page_pins=pins,combined=s['total']+numeric+pins,pages=a['pages'],slots=a['slots'])
 tracemalloc.start();t=time.perf_counter_ns();s=GraphSnapshot(b,w['scope']) if mode=='raw' else SoleSnapshot(b,w['scope'],True);ns=time.perf_counter_ns()-t;cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop();proof=dict(traced_ns=ns,current_allocated=cur,peak_allocated=peak,memory=s.memory(),snapshot_sha=s.snapshot_sha);out.append(dict(mode=mode,terminal_count=w['terminal_count'],source=source,proof=proof));print(mode,source['numeric_type'],source['peak_allocated'],proof['peak_allocated'],flush=True);del s,w,b
Path('cold-heap.json').write_bytes(encode(out))
