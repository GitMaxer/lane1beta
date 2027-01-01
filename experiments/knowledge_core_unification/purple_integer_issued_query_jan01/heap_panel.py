"""Fresh process, one adapter only, actual query/read/certificate update working set."""
import json,sys,gc,tracemalloc
from pathlib import Path
from time import perf_counter
from .world import make,panel,read_panel,operations
from .interface import Adapter
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_shared_basis_jan01.gate import SharedGate
from ..purple_integer_residual_jan01.fast_gate import FastIntegerGate
from ..purple_compact_sole_jan01.heap_probe import proc,retained
def run(mode,selective):
    gc.collect();tracemalloc.start();base=proc();seed=24281;b,f,p,r=make(seed,48,'correlated',24);pol=Policy(('sense',),seed,'flat'if mode=='flat_lattice'else'geo',True,lattice_bits=40)
    t=perf_counter();g=FastIntegerGate(b,pol,1<<20,448<<10,96<<10)if mode=='integer_fast'else SharedGate(b,pol,1<<20,(2<<20)-(64<<10));build=(perf_counter()-t)*1e3
    a=Adapter(g,selective=selective);cert=a.refresh()
    def snap():
        gc.collect();m=proc();return m|dict(heap=retained(g,a),allocation=g.allocation(),certificate=a.accounting())
    cold=snap();tracemalloc.reset_peak();qs=panel(f,p,seed+81,4);reads=read_panel(f,p,seed+82)
    t=perf_counter();out=[]
    for batch in qs:
        z=a.propose_batch(batch);assert all(x.status not in ('interference','stale_or_pending')for x in z.frames);out.append(z.stats)
    facts,s=a.read_packets(reads);read_ms=(perf_counter()-t)*1e3;warm=snap();tracemalloc.reset_peak();t=perf_counter()
    d=g.commit(g.prepare(g.issued,operations(f,p,r)[0][1]));g.issue(g.build_candidate(d),d);cert_update=a.refresh();z=a.propose_batch(qs[0]);refresh=snap();refresh_ms=(perf_counter()-t)*1e3;tracemalloc.stop()
    return dict(mode=mode,selective=selective,seed=seed,base=base,cold=cold,warm=warm,refresh=refresh,build_ms=build,cert=cert,cert_update=cert_update,query_stats=out,read_stats=s,read_trace_ms=read_ms,refresh_trace_ms=refresh_ms,post_query=z.stats)
if __name__=='__main__':
    mode=sys.argv[1];selective=sys.argv[2]=='selective';x=run(mode,selective);Path(__file__).with_name('heap_'+mode+'_'+sys.argv[2]+'.json').write_text(json.dumps(x,indent=2)+'\n');print(mode,selective,x['warm']['heap']['model_bytes'],x['warm']['rss_kib'],x['warm']['trace_peak'],x['warm']['certificate']['certificate_bytes'],flush=True)
