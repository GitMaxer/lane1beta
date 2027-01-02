"""G08 actual local HKB fixture receipt, exact detached compression."""
import json
from dataclasses import asdict
from statistics import median
from time import perf_counter
from ..goa_orange.test_cross_space import world
from ..goa_orange.cross_space import align
from .atlas_query import rank_atlas_batch
from .compact_atlas import compact,restore,_encode


def run():
    rows=[]
    for seed in (7109,8123,9337):
        for width in (2,4,8):
            b,_,a,f,c,h,*_=world(seed,width=width,nhold=16,block_rotation=True)
            m=align(a,'left','right',fit_anchors=f,validation_anchors=c,tolerance=1e-8).candidate;batch=rank_atlas_batch(b,a,m,h,h)
            naive=[];packed=[];rest=[]
            for _ in range(5):
                start=perf_counter();old=_encode(asdict(batch));naive.append(perf_counter()-start)
                start=perf_counter();wire=compact(batch);packed.append(perf_counter()-start)
                start=perf_counter();decoded=restore(wire);rest.append(perf_counter()-start)
                assert decoded==batch and compact(decoded)==wire
            rows.append(dict(seed=seed,width=width,queries=len(batch.results),exact_rows=sum(len(r.candidates)for r in batch.results),naive_bytes=len(old),compact_bytes=len(wire),naive_encode_ms=median(naive)*1000,compact_encode_ms=median(packed)*1000,compact_restore_ms=median(rest)*1000,additional_hkb_reads=0))
    return dict(caveat='Diagnostic serialized receipt only. Actual HKB API, synthetic controlled sources. SHA detects accidental damage, no authentication/current-source authority; live HKB requalification required on reuse. No RSS or physical HKB IO claim. Baseline JSON same complete dataclass data.',summary=dict(exact_rows=sum(r['exact_rows']for r in rows),total_naive_bytes=sum(r['naive_bytes']for r in rows),total_compact_bytes=sum(r['compact_bytes']for r in rows),median_compression=median(r['naive_bytes']/r['compact_bytes']for r in rows),median_encode_speed=median(r['naive_encode_ms']/r['compact_encode_ms']for r in rows),median_restore_ms=median(r['compact_restore_ms']for r in rows)),rows=rows)

if __name__=='__main__':print(json.dumps(run(),indent=2))
