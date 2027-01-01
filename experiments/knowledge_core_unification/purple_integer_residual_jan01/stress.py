"""Fresh 96-address dense unstructured cache-thrash and actual local revision."""
import json,sys,resource
from pathlib import Path
from time import perf_counter
import numpy as np
from .fast_benchmark import Arm,check
from ..purple_shared_basis_jan01.world import operations
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
MODES=('stock_flat','flat_lattice','geo_lattice','integer_512k','integer_fast_512k','integer_fast_256k')
def run(seed=24061):
    arms={m:Arm(m,seed,96,'unstructured')for m in MODES};ref=arms['flat_lattice'];keys=tuple(key(w,ref.p[w])for w in ref.f);cap=max(a.g.allocation()['combined']for a in arms.values())*3//2+8192
    for a in arms.values():a.g.combined_budget=cap
    rng=np.random.default_rng(seed+99);rows=[];updates=[];ops=operations(ref.f,ref.p,ref.r,'unstructured')[:2]
    # Alternating contexts: all pages revisited, total factor set exceeds
    # tight cache. Query schedule independent of source values.
    for i in range(64):
        if i in (16,32):
            updates.append({m:a.update(ops[i//16-1][1])for m,a in arms.items()})
        size=1 if i%2==0 else 16;block=(i//2)%12;group=keys[block*8:(block+1)*8]
        ks=tuple(group[int(j)]for j in rng.integers(len(group),size=size));truth={k:factual(ref.body,_probe(k)).paired for k in set(ks)}
        row={}
        for m in rng.permutation(MODES):
            a=arms[m];t=perf_counter();v=a.read(ks);ms=(perf_counter()-t)*1e3;p,n=check(ks,v,truth);assert a.g.issued.current();row[m]=dict(ms=ms,p=p,n=n)
        rows.append(row)
    return dict(seed=seed,cap=cap,initial={m:a.build_ms for m,a in arms.items()},rows=rows,updates=updates,final={m:a.allocation()for m,a in arms.items()},rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    x=run();Path(__file__).with_name('stress.json').write_text(json.dumps(x,indent=2)+'\n');print({m:(round(sum(r[m]['ms']for r in x['rows']),1),x['final'][m]['cache'].get('evictions',0),x['final'][m]['cache'].get('bytes',0))for m in MODES},flush=True)
