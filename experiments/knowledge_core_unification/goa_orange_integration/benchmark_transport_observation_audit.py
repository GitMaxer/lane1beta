"""G41 direct observation reconciliation vs conditional chart path."""
from statistics import median
from time import perf_counter
import json
from .test_partial_transport_path import transport_world
from .transport_observation_audit import audit_transport_target

def run():
    rows=[]
    for seed in (6733,6761,6781,6791,6823,6841):
        for mode,shift in (('aligned',0.),('mixed',0.),('orthogonal',0.),('aligned',.05)):
            b,s,a,m,h,y=transport_world(seed,mode,shift);requests=tuple(zip(h,s[2].packets[60:],strict=True));before=b.dumps()
            cfg=dict(overlap_errors=(.005,.005),intermediate_radii=(1.2,))
            t=perf_counter();r=audit_transport_target(b,a,m,requests,**cfg);ms=1000*(perf_counter()-t)
            assert b.dumps()==before
            direct=tuple(v.observed for v in r.rows)
            assert all(v is not None for v in direct)
            b.revoke(a.region('c').point(m[1].fit_anchors[0]).pins[0])
            later=audit_transport_target(b,a,m,requests,**cfg)
            assert tuple(v.observed for v in later.rows)==direct
            st={}
            for v in r.rows:st[v.status]=st.get(v.status,0)+1
            rows.append(dict(seed=seed,mode=mode,shift=shift,statuses=st,exact_observed_after_stale=len(direct),path_status=later.path_status,actual_calls=r.hkb_calls,target_calls=r.target_calls,after_calls=later.hkb_calls,ms=ms))
    summary={}
    for mode,shift in (('aligned',0.),('mixed',0.),('orthogonal',0.),('aligned',.05)):
        rr=[r for r in rows if (r['mode'],r['shift'])==(mode,shift)];st={}
        for r in rr:
            for k,v in r['statuses'].items():st[k]=st.get(k,0)+v
        summary[f'{mode}/{shift}']=dict(statuses=st,observed_unchanged_after_stale=sum(r['exact_observed_after_stale']for r in rr),median_calls=median(r['actual_calls']for r in rr),median_target_calls=median(r['target_calls']for r in rr))
    return dict(caveat='Actual HKB controlled fixture path and explicit direct target observation. Conditional discrepancy is a diagnostic only; target current observation separate, no source modification, no auto repair or authority escalation.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
