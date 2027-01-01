"""Explicit native candidate miss handler on the exact existing W48 cache.
No replacement, monkeypatch or second cache; identical demand/ledger/eviction.
"""
from time import perf_counter_ns
from ..hkb.contract import require
from ..purple_cached_adic_transport_jan01 import basis
from . import compiler
def get(cache,l,k):
    require(type(cache)is basis.Cache,'exact existing W48 geometry cache')
    cache.guard();require(k==8 and compiler.work_bound(l,k)<=cache.work,'frozen modular cache width/work');key=l.pin();cache.seq+=1;z=cache.entries.get(key)
    if z is not None:
        require(type(z)in(basis.Plan,basis.CompressedPlan),'typed exact modular basis');cache.entries.move_to_end(key);cache.stats['hits']+=1
        if type(z)is basis.CompressedPlan:
            t=perf_counter_ns();p=z.unpack(l,k);cache.stats['decompress_ns']+=perf_counter_ns()-t;return p
        require(z.intact(l,k),'exact cached modular basis pin');return z
    cache.stats['misses']+=1;old=cache.demand.pop(key,None);ct=old[0]+1 if old is not None and cache.seq-old[1]<=8 else 1;cache.demand[key]=(ct,cache.seq)
    while len(cache.demand)>16:cache.demand.popitem(last=False)
    while cache.demand and cache.charged()>cache._cap:cache.demand.popitem(last=False)
    need=compiler.work_bound(l,k);require(need<=cache.work,'bounded native modular basis compilation');cache.stats['work_peak']=max(cache.stats['work_peak'],need);t=perf_counter_ns()
    try:z=compiler.compile(l,k,cache.stats)
    except (ValueError,TypeError,AttributeError,OSError,OverflowError):
        cache.stats['native_compile_fallback']+=1;z=basis.compile(l,k)
    cache.stats['compile_ns']+=perf_counter_ns()-t;cache.stats['builds']+=1
    if ct>=cache.streak:
        if cache.storage=='zlib':
            t=perf_counter_ns();q=basis.CompressedPlan.from_plan(z);cache.stats['compress_ns']+=perf_counter_ns()-t;cache.store(key,q if len(q.data)<len(z.raw) else z)
        else:cache.store(key,z)
    else:cache.stats['cold_ephemeral']+=1
    return z
