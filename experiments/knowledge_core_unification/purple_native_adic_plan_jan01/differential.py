"""Fresh independent actual Page numerical candidate differential; no source bypass."""
import json,random,resource,tracemalloc
from pathlib import Path
from collections import Counter
from time import perf_counter_ns
import numpy as np
from ..purple_integer_issued_query_jan01.world import make
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_cached_adic_transport_jan01.gate import TransportGate
from ..purple_cached_adic_transport_jan01 import basis
from ..purple_adic_bitplanes_jan01 import adic
from . import kernel
P=Path(__file__).parent
def run():
 rows=[];status=kernel.status();assert status['available']
 for seed,n,regime,c in ((27501,48,'repeated',24),(27503,96,'correlated',48),(27507,128,'unstructured',64)):
    o,*_=make(seed,n,regime,c);g=TransportGate(o,Policy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,'adic',cache_budget=448<<10,read_mode='bitset');rng=random.Random(seed)
    for p in g.issued.pages:
        if p.kind!='adic8':continue
        l=p.envelope().layout(g.policy);t=perf_counter_ns();z=basis.compile(l,8);compile_ns=perf_counter_ns()-t;t=perf_counter_ns();compressed=basis.CompressedPlan.from_plan(z);compress_ns=perf_counter_ns()-t
        dlen=int.from_bytes(p.packet[4:6],'little');d=p.packet[6:6+dlen];expected=(adic.decode(l,p.packet)//2)%256;times=[];stats=Counter()
        for _ in range(12):
            q={};out={}
            for m in rng.sample(('python','native'),2):
                t=perf_counter_ns();out[m]=basis.decode_residue(z,l,d)if m=='python'else kernel.decode_residue(z,l,d,stats);q[m]=perf_counter_ns()-t
            assert np.array_equal(out['python'],expected) and np.array_equal(out['native'],expected);times.append(q)
        # Separate tracemalloc runs, not contaminating timed trials.
        tracemalloc.start();a=kernel.decode_residue(z,l,d);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();assert np.array_equal(a,expected)
        tracemalloc.start();a=basis.decode_residue(z,l,d);_,prior_peak=tracemalloc.get_traced_memory();tracemalloc.stop();assert np.array_equal(a,expected)
        rows.append(dict(seed=seed,width=l.width,columns=l.r,ranks=z.ranks,plan_bytes=len(z.raw),zlib_bytes=len(compressed.data),compile_ns=compile_ns,compress_ns=compress_ns,times=times,native_stats=dict(stats),native_python_peak_bytes=peak,native_stack_and_abi_bound=kernel.WORK,python_peak_bytes=prior_peak,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 return dict(status=status,rows=rows)
if __name__=='__main__':
 d=run();(P/'differential.json').write_text(json.dumps(d,indent=2)+'\n');print('exact page candidates',len(d['rows'])*12,flush=True)
