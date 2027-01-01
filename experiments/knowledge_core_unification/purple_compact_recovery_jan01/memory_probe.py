"""Independent actual heap/RSS around explicit recovery, no decoder content cache."""
from pathlib import Path
from time import perf_counter
import gc,json,sys,tracemalloc
from ..hkb.bound_world import report
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_compact_sole_jan01.heap_probe import retained,proc
from ..purple_compact_structure_jan01.benchmark import check
from .benchmark import setup,concrete
from .recovery import recover

def run(mode):
    seed,n,regime,case=22747,256,'mixed','local';g,states,places,hot,new,raw,wire=setup(mode,seed,n,regime,case);cap=wire+8192;g.combined_budget=cap;gc.collect();tracemalloc.start();base=proc()|dict(heap=retained(g),wire=wire);gc.collect();tracemalloc.reset_peak();base['pre_recovery_rss_kib']=proc()['rss_kib']
    t=perf_counter();ops=tuple(Write(report('obs-'+w,'blue',w,states[w],place=places[w]),None)for w in new);d=g.commit(g.prepare(g.issued,ops));normal=None
    try:
        m=concrete(g,d,hot,new,case)if mode=='concrete'else g.build_candidate(d);g.issue(m,d);normal='issued'
    except ValueError as exc:normal=str(exc)
    if 'm'in locals():del m
    result=None
    if g.pending is d:
        if mode=='staged':result=recover(g,d,expected_cap=cap,expected_raw_cap=raw,stages=('local','context','global'))
        elif mode=='triple':result={'status':g.recover_explicit(d,expected_cap=cap,expected_raw_cap=raw).status}
    elapsed=(perf_counter()-t)*1e3;gc.collect();after=proc()|dict(heap=retained(g),wire=g.allocation()['combined'],current=g.issued.current());assert after['heap']['compact_m']==1 and after['heap']['raw_m']==after['heap']['raw_pages']==0
    positive=negative=0
    if g.issued.current():
        keys=tuple(key(w,p)for w,p in places.items());truth={k:factual(g.owner,_probe(k)).paired for k in keys if factual(g.owner,_probe(k)).paired.rows}
        for i in range(0,len(keys),32):a,b=check(keys[i:i+32],g.issued.read_batch(keys[i:i+32]),truth);positive+=a;negative+=b
    else:assert g.pending is d and not g.issued.current()
    tracemalloc.stop();r=dict(mode=mode,seed=seed,n=n,raw_cap=raw,combined_cap=cap,base=base,after=after,normal=normal,recovery_status=result and result['status'],elapsed_ms=elapsed,positive=positive,negative=negative);Path(__file__).with_name(f'memory_{mode}.json').write_text(json.dumps(r,indent=2)+'\n');print(r,flush=True)
if __name__=='__main__':run(sys.argv[1])
