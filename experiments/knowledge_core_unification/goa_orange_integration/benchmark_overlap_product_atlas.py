"""G33 conditional scoped product and held actual overlap audit."""
from statistics import median
from time import perf_counter
from dataclasses import replace
import json
import numpy as np
from ..goa_orange.cross_space import extract
from .test_overlap_fusion import fusion_world
from .overlap_product_atlas import OverlapFactor,rank_overlap_product

def run():
    rows=[]
    for seed in (5851,5861,5879,5903,5923,5939):
        for mode,shift in (('complementary',0.),('parallel',0.),('complementary',.05)):
            b,s,a,m,h,y=fusion_world(seed,mode,shift);f=tuple(OverlapFactor(f'f{i}',a,v,1.)for i,v in enumerate(m))
            q=m[0].validation_anchors[:3];shares=np.array([[1.,0.],[0.,1.],[.3,.7]]);scopes=(h[:8],h[3:11],h[4:]);union=tuple(dict.fromkeys(k for p in scopes for k in p));before=b.dumps()
            start=perf_counter();r=rank_overlap_product(b,f,union,q,shares,candidate_sets=scopes);batch_ms=1000*(perf_counter()-start)
            start=perf_counter();serial=[rank_overlap_product(b,f,p,q[i:i+1],shares[i:i+1])for i,p in enumerate(scopes)];serial_ms=1000*(perf_counter()-start)
            assert all(x==z.results[0]for x,z in zip(r.results,serial,strict=True))
            # Direct observed target audit only after the conditional ranking.
            truth=extract(b,(replace(s[2],packets=s[2].packets[60:]),));reg=truth.region('target')
            errors=[];hits=0;exact=0
            for i,res in enumerate(r.results):
                wanted={}
                for x in res.candidates:
                    yy=np.asarray(reg.point(x.anchor).coordinate);qq=np.asarray(a.region('target').point(q[i]).coordinate);value=float(sum(shares[i,j]*np.sum((m[j].map.Q@(yy-qq))**2)for j in range(len(m))if shares[i,j]>0))
                    wanted[x.anchor]=value;errors.append(abs(x.overlap_score-value))
                hits+=res.candidates[0].anchor==min(wanted,key=wanted.get);exact+=len(res.candidates)
            rows.append(dict(seed=seed,mode=mode,shift=shift,exact_rows=exact,top1_matches_held_overlap=int(hits),max_error=max(errors),median_error=median(errors),batch_calls=r.hkb_calls,serial_calls=sum(x.hkb_calls for x in serial),held_audit_calls=truth.hkb_calls,batch_ms=batch_ms,serial_ms=serial_ms))
            assert b.dumps()==before
    summary={}
    for mode,shift in (('complementary',0.),('parallel',0.),('complementary',.05)):
        rr=[r for r in rows if (r['mode'],r['shift'])==(mode,shift)];summary[f'{mode}/{shift}']=dict(exact_rows=sum(r['exact_rows']for r in rr),top1_matches_held_overlap=sum(r['top1_matches_held_overlap']for r in rr),max_error=max(r['max_error']for r in rr),batch_calls=sum(r['batch_calls']for r in rr),serial_calls=sum(r['serial_calls']for r in rr),median_speed=median(r['serial_ms']/r['batch_ms']for r in rr))
    return dict(caveat='Actual HKB controlled fixture, score is only overlap metric with explicit unknown rank, never full target rank/fact. Separate held target observed overlap audit after selection, shifted source illustrates current source evidence not truth.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
