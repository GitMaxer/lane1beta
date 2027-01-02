"""One independent target-context HKB witness at equal query cost.

FIT-exception-informed facet vs fixed and uniform per-entity facets, plus
full target read at the same API call count. No held target content is used
for priority. Synthetic declared independent groups exercise source guards,
not independent physical authentication.
"""
from __future__ import annotations

import json
from statistics import median
from time import perf_counter

import numpy as np

from .cross_space_witness import WitnessRequest,witness_current,witness_priority
from .test_cross_space_witness import witness_world


MODES=("clean","same_facet","new_facet","isotropic")
SEEDS=(7303,7309,7321,7327,7351,7359)
TOL=.045


def panel(seed,d,mode):
    b,a,m,h,labels,packets,full,y,ff,hf,nh=witness_world(seed,width=d,mode=mode,nheld=24,ncal=5)
    before=b.dumps()
    row=dict(seed=seed,width=d,mode=mode,held=len(h),exceptions=nh,
             map_status=m.status,fit_exception_facet=ff if mode in ("same_facet","new_facet") else None,
             held_exception_facet=hf,models={})
    if m.candidate is None:
        return row
    ranking=witness_priority(a,m.candidate)
    selected=ranking[0][0]
    row["priority"]=ranking
    row["active_label"]=selected
    rng=np.random.default_rng(seed+d)
    chosen=tuple(labels[i]for i in rng.integers(0,len(labels),len(h)))
    model_requests={
      "active": tuple(WitnessRequest(k,(selected,),packets[k,selected])for k in h),
      "fixed": tuple(WitnessRequest(k,(labels[0],),packets[k,labels[0]])for k in h),
      "uniform": tuple(WitnessRequest(k,(label,),packets[k,label])for k,label in zip(h,chosen,strict=True)),
      "full":tuple(WitnessRequest(k,labels,full[k])for k in h),
    }
    # Full target observations only accessed by their own final comparator.
    for model,requests in model_requests.items():
        t0=perf_counter()
        out=witness_current(b,a,m.candidate,requests,tolerance=TOL)
        wall=perf_counter()-t0
        detected=false=missed_regular=missed=unobserved=observed=0
        witness_refused=0; consistent=0
        for i,p in enumerate(out.outcomes):
            assert not p.execution_permitted
            if p.status=="witness_context_conflict":
                if i<nh:
                    detected+=1
                else:
                    false+=1
                assert not p.candidate_labels and not p.candidate_coordinate
            elif p.status in ("partial_witness_consistent","full_witness_consistent"):
                consistent+=1
                if p.candidate_labels:
                    pred=np.asarray(p.candidate_coordinate).reshape(-1,2)
                    truth=y[i].reshape(-1,2)
                    errors=[np.linalg.norm(v-truth[labels.index(l)])
                            for l,v in zip(p.candidate_labels,pred,strict=True)]
                    if max(errors)>TOL:
                        if i<nh:
                            missed+=1
                        else:
                            missed_regular+=1
            else:
                witness_refused+=1
            unobserved+=len(p.candidate_labels)
            observed+=len(p.observed_labels)
            if p.observed_labels:
                measured=np.asarray(p.observed_coordinate).reshape(-1,2)
                expected=np.asarray([y[i].reshape(-1,2)[labels.index(l)]for l in p.observed_labels])
                np.testing.assert_allclose(measured,expected,rtol=0,atol=1e-14)
        row["models"][model]=dict(detected=detected,false_conflicts=false,
            undetected_large_unobserved=missed,regular_large_unobserved=missed_regular,
            consistent=consistent,witness_refused=witness_refused,
            observed_facets=observed,candidate_unobserved_facets=unobserved,
            map_calls=out.map_hkb_calls,witness_calls=out.witness_hkb_calls,
            witness_inspected=out.witness_inspected,
            witness_packet_bytes=out.witness_packet_bytes,witness_frame_bytes=out.witness_frame_bytes,
            wall_s=wall)
    assert b.dumps()==before
    return row


def summarize(rows):
    groups=[]
    for d in (4,8):
        for mode in MODES:
            r=[x for x in rows if x["width"]==d and x["mode"]==mode]
            q=[x for x in r if x["models"]]
            models={}
            for key in ("active","fixed","uniform","full"):
                v=[x["models"][key]for x in q]
                counters=("detected","false_conflicts","undetected_large_unobserved",
                    "regular_large_unobserved","consistent","witness_refused",
                    "observed_facets","candidate_unobserved_facets","map_calls",
                    "witness_calls","witness_inspected","witness_packet_bytes","witness_frame_bytes")
                models[key]={k:sum(x[k]for x in v)for k in counters}
                models[key]["median_wall_s"]=None if not v else median(x["wall_s"]for x in v)
            groups.append(dict(width=d,mode=mode,panels=len(r),qualified=len(q),
               all_held=sum(x["held"]for x in r),all_exceptions=sum(x["exceptions"]for x in r),
               qualified_exceptions=sum(x["exceptions"]for x in q),models=models))
    return groups


def main():
    rows=[panel(seed,d,m)for seed in SEEDS for d in (4,8) for m in MODES]
    print(json.dumps(dict(version="goa.cross-space.witness.benchmark.v1",
        groups=summarize(rows),panels=rows),indent=2,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
