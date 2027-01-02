"""G25 exact bounded path lineage transport versus JSON and gzip."""
import gzip,json
from statistics import median
from time import perf_counter
import numpy as np
from ..goa_orange.test_cross_space_ranked import rectangular_world
from ..goa_orange.cross_space_ranked import align_ranked
from .partial_relation_path import relation_paths
from .compact_relation_path import compact_paths,restore_paths,naive_paths

def run():
    rows=[]
    for seed in (4813,4831,4861):
        for ds,dt in ((6,4),(8,12)):
            b,s,a,f,c,h,*_=rectangular_world(seed,ds=ds,dt=dt,nfit=24,ncal=6,nhold=24)
            m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05).candidate;assert m
            for n in (12,48):
                rng=np.random.default_rng(seed+n)
                p=tuple((h[i%12],h[(i+1)%12],h[12+int(i//12)])for i in range(n))
                # repeated contiguous link, distinct explicit path
                r=relation_paths(b,a,m,p);assert r.status=='candidate_only';tim=[]
                for _ in range(3):
                    t=perf_counter();raw=naive_paths(r);raw_ms=1000*(perf_counter()-t)
                    t=perf_counter();wire=compact_paths(r);pack_ms=1000*(perf_counter()-t)
                    t=perf_counter();graw=gzip.compress(raw,mtime=0);gzraw_ms=1000*(perf_counter()-t)
                    t=perf_counter();gwire=gzip.compress(wire,mtime=0);gzwire_ms=1000*(perf_counter()-t)
                    t=perf_counter();rest=restore_paths(wire);restore_ms=1000*(perf_counter()-t)
                    assert rest==r and restore_paths(gzip.decompress(gwire))==r and gzip.decompress(graw)==raw
                    tim.append([raw_ms,pack_ms,gzraw_ms,gzwire_ms,restore_ms])
                rows.append(dict(seed=seed,ds=ds,dt=dt,paths=n,edges=n*2,naive_bytes=len(raw),compact_bytes=len(wire),gzip_naive_bytes=len(graw),gzip_compact_bytes=len(gwire),median_ms=dict(zip(('json','compact','gzip_json','gzip_compact','restore'),np.median(tim,axis=0).tolist())),exact_paths=n,hkb_calls=r.hkb_calls))
    return dict(caveat='Actual HKB controlled fixture path receipts, diagnostic only. Gzip baseline is byte-exact but not typed restore. No live owner/authority from wire, separate source-current qualification remains required.',summary=dict(panels=len(rows),exact_paths=sum(r['exact_paths']for r in rows),naive_bytes=sum(r['naive_bytes']for r in rows),compact_bytes=sum(r['compact_bytes']for r in rows),gzip_naive_bytes=sum(r['gzip_naive_bytes']for r in rows),gzip_compact_bytes=sum(r['gzip_compact_bytes']for r in rows),median_compact_ms=median(r['median_ms']['compact']for r in rows),median_restore_ms=median(r['median_ms']['restore']for r in rows)),rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
