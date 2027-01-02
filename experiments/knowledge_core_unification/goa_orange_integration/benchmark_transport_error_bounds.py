"""G40 explicit conditional error propagation across actual partial HKB path."""
from dataclasses import replace
from statistics import median
import json
import numpy as np
from ..goa_orange.cross_space import extract
from .test_partial_transport_path import transport_world
from .partial_transport_path import transport_partial

def run():
    rows=[];eps=(.005,.005);radius=(1.2,)
    for seed in (6653,6673,6679,6691,6701,6719):
        for mode,shift in (('aligned',0.),('mixed',0.),('near_mixed',0.),('orthogonal',0.),('aligned',.05)):
            b,s,a,m,h,y=transport_world(seed,mode,shift)
            strict=transport_partial(b,a,m,h)
            r=transport_partial(b,a,m,h,max_leak=1e-7,overlap_errors=eps,intermediate_radii=radius)
            # Ground-truth intermediate and target reads solely AFTER output.
            actual=extract(b,(replace(s[1],packets=s[1].packets[60:]),replace(s[2],packets=s[2].packets[60:])))
            for x,v in zip(strict.points,r.points,strict=True):
                xx=np.asarray(a.region('a').point(x.anchor).coordinate);mid=np.asarray(actual.region('b').point(x.anchor).coordinate);end=np.asarray(actual.region('c').point(x.anchor).coordinate)
                B=m[0].map.Q;known=B@(mid-m[0].map.origin);e0=np.linalg.norm(xx@m[0].map.P-known)
                e1=np.linalg.norm(mid@m[1].map.P-m[1].map.Q@(end-m[1].map.origin))
                unknown=np.linalg.norm(mid-B.T@(B@mid));assumed=e0<=eps[0] and e1<=eps[1] and unknown<=radius[0]
                error=None if not v.coordinates else float(np.linalg.norm(np.asarray(v.coordinates)-np.asarray(v.basis)@(end-np.asarray(v.origin))))
                bound=v.conditional_error_bounds[-1]if error is not None else None
                rows.append(dict(seed=seed,mode=mode,shift=shift,strict=x.status,stable=v.status,unknown_rank=v.unknown_rank,error=error,bound=bound,assumptions_met=bool(assumed),covered=None if error is None else error<=bound,observed_map_errors=[float(e0),float(e1)],observed_unknown_radius=float(unknown),numerical_leak=v.leakage))
    summary={}
    for mode,shift in (('aligned',0.),('mixed',0.),('near_mixed',0.),('orthogonal',0.),('aligned',.05)):
        rr=[r for r in rows if (r['mode'],r['shift'])==(mode,shift)];ad=[r for r in rr if r['error']is not None]
        summary[f'{mode}/{shift}']=dict(queries=len(rr),strict_admitted=sum(r['strict']=='conditional_transport_overlap'for r in rr),bounded_admitted=len(ad),unknown_ranks=sorted(set(r['unknown_rank']for r in ad)),assumptions_met=sum(r['assumptions_met']for r in ad),covered=sum(r['covered']for r in ad),median_error=median(r['error']for r in ad)if ad else None,median_bound=median(r['bound']for r in ad)if ad else None)
    return dict(caveat='Controlled actual HKB API, conditional epsilon per-hop/radius explicitly supplied; not inferred from CAL or guaranteed hidden conditions. Bounds include deterministic operator gain and leakage plus float margin, not formal interval machine proof. Held audit after output.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
