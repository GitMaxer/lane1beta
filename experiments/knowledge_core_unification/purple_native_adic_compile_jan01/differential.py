"""Fresh actual layout full compile differential, independent exact raw parity."""
import json,random,resource,tracemalloc
from pathlib import Path
from collections import Counter
from time import perf_counter_ns
from ..purple_integer_issued_query_jan01.world import make
from ..purple_shared_basis_jan01.codec import Policy,LATTICE
from ..purple_persistent_shared_jan01.body import Body
from ..purple_geometric_bitplanes_jan01.transport import Envelope
from ..purple_cached_adic_transport_jan01 import basis
from . import compiler
P=Path(__file__).parent
def run():
 rows=[];status=compiler.status();assert status['available']
 for seed,n,regime,c in ((27601,48,'repeated',24),(27603,96,'correlated',48),(27607,128,'unstructured',64)):
    o,*_=make(seed,n,regime,c);b=Body.open(o,Policy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,cache_budget=448<<10,pair_budget=0,share_metadata=True);d=b.gate.issued.memory.templates;rng=random.Random(seed)
    for p in b.gate.issued.pages:
        if p.mode!=LATTICE:continue
        l=Envelope.from_page(p,b.gate.policy,d).layout(b.gate.policy);times=[];stats=Counter()
        for _ in range(12):
            q={};out={}
            for m in rng.sample(('python','native'),2):
                t=perf_counter_ns();out[m]=basis.compile(l,8)if m=='python'else compiler.compile(l,8,stats);q[m]=perf_counter_ns()-t
            assert out['python']==out['native'];times.append(q)
        # Separate independent allocation peak without timing contamination.
        tracemalloc.start();a=compiler.compile(l,8);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        tracemalloc.start();b0=basis.compile(l,8);_,prior_peak=tracemalloc.get_traced_memory();tracemalloc.stop();assert a==b0
        rows.append(dict(seed=seed,width=l.width,columns=l.r,ranks=a.ranks,plan_bytes=len(a.raw),plan_pin=a.pin.hex(),times=times,native_stats=dict(stats),native_python_peak_bytes=peak,native_stack_bound=compiler.STACK_BOUND,python_peak_bytes=prior_peak,modeled_work_bytes=compiler.work_bound(l,8),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 return dict(status=status,rows=rows)
if __name__=='__main__':
 d=run();(P/'differential.json').write_text(json.dumps(d,indent=2)+'\n');print('exact plans',len(d['rows'])*12,flush=True)
