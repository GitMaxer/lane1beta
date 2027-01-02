"""G39 observed HKB controlled two-hop chart path, no hidden middle read."""
from dataclasses import replace
from statistics import median
from time import perf_counter
import json
import numpy as np
from ..goa_orange.cross_space import extract
from .test_partial_transport_path import transport_world
from .partial_transport_path import transport_partial

def run():
    rows=[]
    for seed in (6521,6547,6553,6571,6581,6619):
        for mode,shift in (('aligned',0.),('mixed',0.),('orthogonal',0.),('aligned',.05)):
            b,s,a,m,h,y=transport_world(seed,mode,shift);before=b.dumps()
            t=perf_counter();r=transport_partial(b,a,m,h);ms=(perf_counter()-t)*1000
            # Audit only after all path hypotheses returned.
            truth=extract(b,(replace(s[2],packets=s[2].packets[60:]),));reg=truth.region('c')
            errors=[];unknown=[];filled=[];leaks=[]
            for x in r.points:
                actual=np.asarray(reg.point(x.anchor).coordinate)
                # Diagnostic naive full origin-filling, not an available
                # factual fallback or compared production candidate.
                raw=np.asarray(a.region('a').point(x.anchor).coordinate)
                naive=m[1].map.predict(m[0].map.predict(raw));filled.append(float(np.linalg.norm(naive-actual)))
                if x.status!='conditional_transport_overlap':continue
                q=np.asarray(x.basis);error=float(np.linalg.norm(np.asarray(x.coordinates)-q@(actual-np.asarray(x.origin))))
                errors.append(error);unknown.append(x.unknown_rank);leaks.extend(x.leakage)
            assert b.dumps()==before
            rows.append(dict(seed=seed,mode=mode,shift=shift,candidates=len(h),admitted=len(errors),unknown_ranks=sorted(set(unknown)),median_overlap_error=median(errors)if errors else None,median_naive_full_error=median(filled),max_leak=max(leaks)if leaks else None,hkb_calls=r.hkb_calls,held_audit_calls=truth.hkb_calls,ms=ms))
    summary={}
    for mode,shift in (('aligned',0.),('mixed',0.),('orthogonal',0.),('aligned',.05)):
        r=[x for x in rows if (x['mode'],x['shift'])==(mode,shift)];ad=[x for x in r if x['admitted']]
        summary[f'{mode}/{shift}']=dict(queries=sum(x['candidates']for x in r),admitted=sum(x['admitted']for x in r),unknown_ranks=sorted(set(j for x in r for j in x['unknown_ranks'])),median_overlap_error=median(x['median_overlap_error']for x in ad)if ad else None,median_naive_full_error=median(x['median_naive_full_error']for x in r),median_calls=median(x['hkb_calls']for x in r))
    return dict(caveat='Actual HKB controlled isometric two-hop paths, no held intermediate read, exact source support each map, explicit rank/unknown, conditional only. Origin-filled full baseline diagnostic not factual. Wrong source still geometrically admissible, no source truth claim.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
