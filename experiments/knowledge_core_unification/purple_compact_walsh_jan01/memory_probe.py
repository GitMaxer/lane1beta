"""Fresh process per decoder/cache and source regime, whole sole gate retained."""
import sys,json,gc,tracemalloc
from pathlib import Path
from time import perf_counter
import numpy as np
from ..hkb.hybrid_benchmark import key
from ..hkb.compact_batch import FactorCache
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_sole_jan01.heap_probe import retained,proc
from .benchmark import make,ops,mutate,caches
from .walsh import WalshCache
from .session import WalshSession

def main(mode,regime):
    n=48 if regime=='mixed'else 24;seed=21971 if regime=='mixed'else 21973
    gc.collect();tracemalloc.start();base=proc();t=perf_counter()
    b,states,places,receipts=make(seed,n,regime);ids=[w for w in states if w!='duplicate']
    flat=mode=='packed_flat';g=CompactGate(b,CodecPolicy(('sense',),seed,'flat'if flat else 'compact','direct'if flat else 'context',n*4096+65536,0 if flat else 1<<20,0 if flat else 128<<10),2**30)
    cache=None if flat else caches()[mode];keys=tuple(key(w,places[w])for w in states)
    build_ms=(perf_counter()-t)*1e3;gc.collect();cold=proc()|dict(build_ms=build_ms,heap=retained(g,cache),wire=g.allocation())
    def reader():
        if isinstance(cache,WalshCache):return WalshSession(g.issued,cache).read_batch
        return lambda batch:g.issued.read_batch(batch,cache)
    def workload():
        read=reader()
        for _ in range(2):
            for start in range(0,len(keys),16):assert all(s=='recovered'for s,f in read(keys[start:start+16]))
        rng=np.random.default_rng(seed)
        for _ in range(12):
            batch=tuple(keys[int(i)]for i in rng.integers(len(keys),size=16))
            assert all(s=='recovered'for s,f in read(batch))
    tracemalloc.reset_peak();t=perf_counter();workload();warm_ms=(perf_counter()-t)*1e3;gc.collect()
    warm=proc()|dict(read_ms=warm_ms,heap=retained(g,cache),wire=g.allocation(),cache=cache.accounting()if cache else {})
    tracemalloc.reset_peak();t=perf_counter();refresh=mutate(g,ops('mask_growth',states,places,receipts,ids));refresh_ms=(perf_counter()-t)*1e3;t=perf_counter();workload();reload_ms=(perf_counter()-t)*1e3;gc.collect()
    after=proc()|dict(refresh_ms=refresh_ms,reload_ms=reload_ms,heap=retained(g,cache),wire=g.allocation(),cache=cache.accounting()if cache else {},metrics=refresh)
    assert after['heap']['raw_m']==after['heap']['raw_pages']==0
    tracemalloc.stop();r=dict(mode=mode,regime=regime,base=base,cold=cold,warm=warm,refresh=after)
    Path(__file__).with_name('memory_'+regime+'_'+mode+'.json').write_text(json.dumps(r,indent=2)+'\n');print(r,flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
