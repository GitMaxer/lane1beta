"""G45 actual HKB grouped-relative chart qualification and held displacement."""
from dataclasses import replace
from statistics import median
from time import perf_counter
import json
import numpy as np
from ..goa_orange.cross_space import extract
from .test_relative_atlas import relative_world
from .relative_atlas import align_relative_atlas,project_relative_current

def run():
    rows=[]
    for seed in (7331,7351,7369,7393,7411,7433):
        for translation in (True,False):
            b,s,a,f,c,h,y=relative_world(seed,translation);before=b.dumps()
            t=perf_counter();r=align_relative_atlas(a,'a','b',fit=f,cal=c,rank=2,tolerance=.01);fit_ms=(perf_counter()-t)*1000
            values=dict(seed=seed,translation=translation,status=r.status,fit_ms=fit_ms,metrics=dict(r.metrics),count=0)
            if r.candidate:
                pairs=tuple((h[i],h[j])for g in range(0,len(h),4)for i in range(g,g+4)for j in range(i+1,g+4))
                t=perf_counter();p=project_relative_current(b,a,r.candidate,pairs);ms=(perf_counter()-t)*1000
                assert p.status=='conditional_only'
                truth=extract(b,(replace(s[1],packets=s[1].packets[48:]),));reg=truth.region('b');error=[]
                for x in p.pairs:
                    d=np.asarray(reg.point(x.right).coordinate)-np.asarray(reg.point(x.left).coordinate);error.append(float(np.linalg.norm(np.asarray(x.overlap)-np.asarray(x.basis)@d)))
                values.update(count=len(p.pairs),max_overlap_error=max(error),median_overlap_error=median(error),hkb_calls=p.hkb_calls,held_audit_calls=truth.hkb_calls,projection_ms=ms)
            assert b.dumps()==before;rows.append(values)
    summary={}
    for mode in (True,False):
        rr=[r for r in rows if r['translation']==mode];ad=[r for r in rr if r['count']]
        summary[str(mode)]=dict(panels=len(rr),admitted=len(ad),held_pairs=sum(r['count']for r in ad),max_error=max(r['max_overlap_error']for r in ad)if ad else None,median_cal_gain=median(r['metrics']['relative_gain']for r in rr))
    return dict(caveat='Actual HKB controlled fixture repeated actor witness groups, exact within-group displacement only; relative translation nuisance declared by generator, not inferred common origin from shared group alone. CAL independently gates strong same-rank absolute and zero. Source receipts current; no HKB write/fact/native grant.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
