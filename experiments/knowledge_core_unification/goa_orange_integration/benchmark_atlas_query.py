"""G04: actual HKB API, equal geometry, batch vs repeated current reads."""
from dataclasses import replace
import json
from statistics import median
from time import perf_counter
from ..goa_orange.test_cross_space import world
from ..goa_orange.cross_space import align
from .atlas_query import rank_atlas,rank_atlas_batch


def run():
    rows=[]
    for seed in (7109,8123,9337):
        for width in (2,4,8):
            body,_,atlas,fit,cal,held,*_=world(seed,width=width,nhold=16,block_rotation=True)
            transform=align(atlas,'left','right',fit_anchors=fit,validation_anchors=cal,tolerance=1e-8).candidate
            assert transform is not None
            before=body.dumps(); scal=[];bat=[]
            for _ in range(3):
                start=perf_counter();ss=[rank_atlas(body,atlas,transform,held,q)for q in held]; scal.append(perf_counter()-start)
                start=perf_counter();b=rank_atlas_batch(body,atlas,transform,held,held);bat.append(perf_counter()-start)
                assert tuple(replace(x,hkb_calls=0,hkb_inspected=0)for x in ss)==b.results
            assert before==body.dumps()
            rows.append(dict(seed=seed,width=width,queries=len(held),candidate_count=len(held),exact_rank_rows=sum(len(r.candidates)for r in b.results),top1=int(sum(r.candidates[0].anchor==q for q,r in zip(held,b.results))),scalar_hkb_calls=sum(r.hkb_calls for r in ss),batch_hkb_calls=b.hkb_calls,scalar_hkb_inspected=sum(r.hkb_inspected for r in ss),batch_hkb_inspected=b.hkb_inspected,scalar_ms=median(scal)*1000,batch_ms=median(bat)*1000,atlas_coordinate_bytes=atlas.coordinate_bytes,atlas_receipt_bytes=atlas.receipt_bytes,transform_numeric_bytes=transform.nbytes))
    return dict(caveat='Actual HKB KnowledgeBody API with synthetic verified fixture, not external facts or native speech. Same exact geometry and one current batch; no cross-call cache and caller serializes writers. Timing includes HKB requalification; bytes are logical content not Python RSS.',rows=rows,summary=dict(exact_rank_rows=sum(r['exact_rank_rows']for r in rows),top1=sum(r['top1']for r in rows),queries=sum(r['queries']for r in rows),scalar_hkb_calls=sum(r['scalar_hkb_calls']for r in rows),batch_hkb_calls=sum(r['batch_hkb_calls']for r in rows),median_speed=median(r['scalar_ms']/r['batch_ms']for r in rows)))

if __name__=='__main__':print(json.dumps(run(),indent=2))
