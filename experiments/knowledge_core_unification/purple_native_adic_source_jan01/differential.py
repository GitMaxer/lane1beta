"""Fresh actual Page exact native encoder/restore candidate differential."""
import json,random,resource,tracemalloc
from pathlib import Path
from collections import Counter
from time import perf_counter_ns
from ..purple_integer_issued_query_jan01.world import make
from ..purple_shared_basis_jan01.codec import Policy,LATTICE
from ..purple_persistent_shared_jan01.body import Body
from ..purple_geometric_bitplanes_jan01.transport import Envelope
from ..purple_cached_adic_transport_jan01 import basis
from ..purple_vector_lattice_jan01.decode import words
from ..purple_adic_bitplanes_jan01.transport import restore as strict_python
from . import encoder,restore
from ..purple_native_adic_compile_jan01 import compiler
from ..purple_native_adic_plan_jan01 import kernel as decoder
P=Path(__file__).parent
def run():
 rows=[];status=dict(encoder=encoder.status(),compiler=compiler.status(),decoder=decoder.status());assert all(x['available']for x in status.values())
 for seed,n,regime,c in ((27701,48,'repeated',24),(27703,96,'correlated',48),(27707,128,'unstructured',64)):
    o,*_=make(seed,n,regime,c);b=Body.open(o,Policy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,cache_budget=448<<10,pair_budget=0,share_metadata=True);d=b.gate.issued.memory.templates;rng=random.Random(seed)
    for p in b.gate.issued.pages:
        if p.mode!=LATTICE:continue
        e=Envelope.from_page(p,b.gate.policy,d);l=e.layout(b.gate.policy);y=words(p.payload,p.width);times=[];es=Counter();ds=Counter()
        for _ in range(8):
            q={};out={}
            for m in rng.sample(('python','native'),2):
                t=perf_counter_ns();out[m]=basis.encode_fixed(l,y)if m=='python'else encoder.encode_fixed(l,y,es);q[m+'_encode_ns']=perf_counter_ns()-t
            assert out['python']==out['native']
            for m in rng.sample(('python','native'),2):
                t=perf_counter_ns();x=strict_python(e,out[m],b.gate.policy,d)if m=='python'else restore.candidate(e,out[m],b.gate.policy,d,ds);q[m+'_restore_ns']=perf_counter_ns()-t;assert x==p
            times.append(q)
        tracemalloc.start();a=encoder.encode_fixed(l,y);_,ep=tracemalloc.get_traced_memory();tracemalloc.stop()
        tracemalloc.start();a0=basis.encode_fixed(l,y);_,pp=tracemalloc.get_traced_memory();tracemalloc.stop();assert a==a0
        tracemalloc.start();a=restore.candidate(e,a0,b.gate.policy,d);_,rp=tracemalloc.get_traced_memory();tracemalloc.stop()
        tracemalloc.start();a0=strict_python(e,out['python'],b.gate.policy,d);_,pr=tracemalloc.get_traced_memory();tracemalloc.stop();assert a==a0==p
        rows.append(dict(seed=seed,width=l.width,columns=l.r,packet_bytes=len(out['native']),times=times,encoder_stats=dict(es),restore_stats=dict(ds),native_encode_peak=ep,python_encode_peak=pp,native_restore_peak=rp,python_restore_peak=pr,encoder_work_bound=encoder.work_bound(l),restore_work_bound=compiler.work_bound(l,8)+decoder.WORK,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 return dict(status=status,rows=rows)
if __name__=='__main__':
 d=run();(P/'differential.json').write_text(json.dumps(d,indent=2)+'\n');print('exact packets+original Pages',len(d['rows'])*8,flush=True)
