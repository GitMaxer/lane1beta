"""G38 actual product result transport vs naive canonical JSON and gzip."""
from statistics import median
from time import perf_counter
import gzip,json
import numpy as np
from .test_context_product_atlas import product_world
from .context_product_atlas import rank_context_product
from .test_overlap_fusion import fusion_world
from .overlap_product_atlas import OverlapFactor,rank_overlap_product
from .compact_product_atlas import compact_product,restore_product,naive_product

def run():
    rows=[]
    for seed in (6343,6361,6373,6397,6421,6439):
        for kind in ('full','partial'):
            if kind=='full':
                b,f,h,q=product_world(seed,nh=48);s=np.tile([.3,.7],(len(q),1));r=rank_context_product(b,f,h,q,s)
            else:
                b,sp,a,m,h,y=fusion_world(seed);f=tuple(OverlapFactor(f'f{i}',a,v,1.)for i,v in enumerate(m));q=m[0].validation_anchors
                s=np.tile([.3,.7],(len(q),1));r=rank_overlap_product(b,f,h,q,s,share_current_reads=True)
            count=sum(len(x.candidates)for x in r.results);times=[]
            for _ in range(3):
                t=perf_counter();raw=naive_product(r);raw_ms=1000*(perf_counter()-t)
                t=perf_counter();wire=compact_product(r);compact_ms=1000*(perf_counter()-t)
                t=perf_counter();gzraw=gzip.compress(raw,mtime=0);gzraw_ms=1000*(perf_counter()-t)
                t=perf_counter();gzwire=gzip.compress(wire,mtime=0);gzwire_ms=1000*(perf_counter()-t)
                t=perf_counter();decoded=restore_product(wire);restore_ms=1000*(perf_counter()-t)
                assert decoded==r and restore_product(gzip.decompress(gzwire))==r and gzip.decompress(gzraw)==raw
                times.append((raw_ms,compact_ms,gzraw_ms,gzwire_ms,restore_ms))
            rows.append(dict(seed=seed,kind=kind,exact_rows=count,naive_bytes=len(raw),compact_bytes=len(wire),gzip_naive_bytes=len(gzraw),gzip_compact_bytes=len(gzwire),median_ms=dict(zip(('json','compact','gzip_json','gzip_compact','restore'),np.median(times,axis=0).tolist()))))
    summary={}
    for kind in ('full','partial'):
        r=[x for x in rows if x['kind']==kind]
        summary[kind]=dict(**{k:sum(x[k]for x in r)for k in ('exact_rows','naive_bytes','compact_bytes','gzip_naive_bytes','gzip_compact_bytes')},median_pack_ms=median(x['median_ms']['compact']for x in r),median_restore_ms=median(x['median_ms']['restore']for x in r))
    return dict(caveat='Actual HKB fixture product outputs, exact diagnostic wire only, source authority remains live requalification. gzip-naive byte-exact comparator does not typed restore. No source cache or network claim.',summary=summary,rows=rows)

if __name__=='__main__':print(json.dumps(run(),indent=2))
