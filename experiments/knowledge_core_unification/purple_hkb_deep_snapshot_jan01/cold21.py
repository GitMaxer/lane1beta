import time,tracemalloc
from pathlib import Path
from variant_world import create
from deep import Index,graph,dp,wire,verify
from snapshot_graph import GraphSnapshot,Receiver,reference,reconstruct,history_check,size
from experiments.knowledge_core_unification.hkb.contract import encode,require
w=create(72117);b=w['body'];q=next(q for q in w['queries'] if q['depth']==8 and q['kind']=='both_contexts');tracemalloc.start();t=time.perf_counter_ns();s=GraphSnapshot(b,w['scope']);ns=time.perf_counter_ns()-t;cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop();cold=dict(snapshot_bootstrap_ns=ns,current_allocated=cur,peak_allocated=peak,retained=s.memory());tracemalloc.start();t=time.perf_counter_ns();rec=Receiver(b,w['scope'],s.proof_snapshot);ns=time.perf_counter_ns()-t;cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop();cold['receiver_bootstrap_ns']=ns;cold['receiver_current_allocated']=cur;cold['receiver_peak_allocated']=peak
old=Index(b,w['scope'])
for query in w['queries']:graph(old,query);s.query_graph(query)
cold['old_lazy_retained_python_bytes']=size((old.raw,old.cache,old.term_cache));cold['new_retained_after_queries']=s.memory();g=s.query_graph(q);r,c,_=dp(g);ref=reference(s,q,g,r,c);raw=reconstruct(s.proof_snapshot,ref);t=time.perf_counter_ns();hist=history_check(b,w['scope']);res=verify(b,w['scope'],q,raw);cold['strong_history_no_cache_ns']=time.perf_counter_ns()-t;require(res==r and rec.verify(q,ref)==r,'cold proof parity');Path('cold-heap.json').write_bytes(encode(cold));Path('example-snapshot.json').write_bytes(s.proof_snapshot);Path('example-ref.json').write_bytes(ref);Path('example-full.json').write_bytes(raw);print(cold,flush=True)
