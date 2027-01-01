"""Fresh hot/cold workload, rank-cost-aware factor retention vs exact LRU."""
from pathlib import Path
from statistics import median
from time import perf_counter
import json
import numpy as np
from ..hkb.compact_batch import FactorCache
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from .benchmark import build_gates,ops,mutate
from .walsh import WalshCache
from .session import WalshSession

def run(seed,n,regime):
    g,flat,states,places,receipts,fr,info=build_gates(seed,n,regime);ids=[w for w in states if w!='duplicate'];keys=tuple(key(w,places[w])for w in states)
    cache={'dense_lru_256k':FactorCache(256<<10),
           'walsh_lru_256k':WalshCache(192<<10,64<<10,32<<20,backend='numpy'),
           'walsh_rank_256k':WalshCache(192<<10,64<<10,32<<20,backend='numpy',replacement='rank'),
           'walsh_lru_no_pair_256k':WalshCache(256<<10,0,32<<20,backend='numpy')}
    phases=[]
    for phase in ('initial','mask_growth','revoke'):
        if phase!='initial':mutate(g,ops(phase,states,places,receipts,ids));mutate(flat,ops(phase,states,places,fr,ids))
        truth={}
        for k in keys:
            f=factual(g.owner,_probe(k)).paired
            if f.rows:truth[k]=f
        baseline={}
        for start in range(0,len(keys),16):
            for k,(status,f)in zip(keys[start:start+16],g.issued.read_batch(keys[start:start+16]),strict=True):
                if f is not None:baseline[k]=f
        # Independently fixed schedule: 70% requests target first two
        # context groups, 30% from all others. No model/content-dependent picks.
        hot=[k for k in keys if k[1]in ('context-0','context-1')];rng=np.random.default_rng(seed+len(phases)*101)
        batches=[]
        for i in range(72):
            size=(1,4,16)[i%3]
            batch=[]
            for _ in range(size):
                group=hot if rng.random()<.7 else keys;batch.append(group[int(rng.integers(len(group)))])
            batches.append(tuple(batch))
        out={}
        for name,c in cache.items():
            read=WalshSession(g.issued,c).read_batch if isinstance(c,WalshCache)else lambda keys,c=c:g.issued.read_batch(keys,c)
            prior=c.accounting();times=[];positive=negative=0
            for batch in batches:
                t=perf_counter();r=read(batch);times.append((len(batch),(perf_counter()-t)*1e3))
                for k,(status,f)in zip(batch,r,strict=True):
                    if k in truth:assert status=='recovered'and _same_field(f,truth[k])and _same_field(f,baseline[k]);positive+=1
                    else:assert f is None;negative+=1
            after=c.accounting()
            out[name]=dict(positive=positive,negative=negative,median={str(size):median(ms for q,ms in times if q==size)for size in (1,4,16)},p95={str(size):float(np.percentile([ms for q,ms in times if q==size],95))for size in (1,4,16)},before=prior,after=after)
        phases.append(dict(phase=phase,rows=out))
        print(seed,n,phase,[(k,v['median'],v['after'].get('misses'))for k,v in out.items()],flush=True)
    return dict(seed=seed,n=n,regime=regime,build=info,phases=phases)
if __name__=='__main__':
    data=[run(21981,48,'mixed'),run(21983,24,'dense')]
    Path(__file__).with_name('rank_cache_results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
