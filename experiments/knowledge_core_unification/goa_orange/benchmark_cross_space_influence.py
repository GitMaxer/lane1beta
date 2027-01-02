"""Actual HKB typed influence-CAL and source-only revision stress.

Controlled fixture source observations, not natural-world truth. The
independent influence CAL target is read only in its declared scope;
HELD target frames are read separately only for diagnostics, never fed
to source-current reliability.
"""
from __future__ import annotations
from dataclasses import replace
from time import perf_counter
import json
import numpy as np
from .cross_space import extract
from .cross_space_ranked import align_ranked,project_ranked_current
from .cross_space_influence import certify_influence_current,project_influence_current
from .test_cross_space_ranked import rectangular_world
from .test_cross_space import witness

def revise(b,s,x,data,i,delta):
    new=x[i].copy();new[0]+=delta
    for g in range(2):
        source,group=data["source",i,g]
        b.write(witness("source",f"source:{i}",f"entity{i:04d}",new,group,
                        labels=s[0].labels,source=source,revision=1),expected_prior=0)

def refresh(b,s):
    return extract(b,(s[0],replace(s[1],packets=s[1].packets[:30])))

def panel(seed,ds,dt,intrinsic,noise):
    b,s,a,f,c,h,x,y,data=rectangular_world(seed,ds=ds,dt=dt,nfit=24,ncal=6,nhold=12,
        fit_cluster=2,low_intrinsic=intrinsic,noise=noise)
    before=b.dumps();alignment=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                            ranks=(1,2),tolerance=.08,min_cal_coverage=.20)
    row=dict(seed=seed,source_width=ds,target_width=dt,low_intrinsic=intrinsic,noise=noise,
             map_status=alignment.status,certificate_status=None,events=[])
    if alignment.candidate is None:return row
    m=alignment.candidate;cal=tuple(replace(r,packets=r.packets[30:35])for r in s)
    t0=perf_counter();q=certify_influence_current(b,a,m,cal,h[:5]);qms=1000*(perf_counter()-t0)
    row.update(certificate_status=q.status,direction_support=q.direction_support,span_support=q.span_support,
               certificate_ms=qms,certificate_hkb_calls=q.hkb_calls,certificate_inspected=q.hkb_inspected)
    assert b.dumps()==before
    if q.certificate is None:return row
    cert=q.certificate;requested=h[5:]
    t0=perf_counter();base=project_ranked_current(b,a,m,requested);base_ms=1000*(perf_counter()-t0)
    t0=perf_counter();old=project_influence_current(b,a,m,cert,requested);reliability_ms=1000*(perf_counter()-t0)
    assert old.status=="reliability_diagnostics_only"
    # Separate held-target evaluation, no target frame passed to reliability.
    ev=extract(b,(replace(s[1],packets=s[1].packets[35:]),));truth=ev.region("target")
    Y=np.asarray([truth.point(k).coordinate for k in requested]);measured,_=m.map.target_parts(Y)
    pred=np.asarray([p.overlap_coordinates for p in base.points]);err=np.linalg.norm(pred-measured,axis=1)
    row.update(map_digest=m.digest,certificate_digest=cert.digest,fit_groups=cert.fit_group_count,
               cal_gate=cert.gate.threshold,cal_group_count=cert.gate.selected_cal_groups,
               unknown_rank=m.map.unknown_target_rank,current_hkb_calls=old.hkb_calls,
               base_hkb_calls=base.hkb_calls,reliability_ms=reliability_ms,base_ms=base_ms,
               evaluation_hkb_calls=ev.hkb_calls,held=[dict(status=p.status,score=p.score,
                    measured_overlap_error=float(e))for p,e in zip(old.points,err)])
    assert b.dumps()==before
    # Change independent source-only point outside subsequent request.
    protected=project_influence_current(b,a,m,cert,h[5:7]);revise(b,s,x,data,41,.02)
    assert project_influence_current(b,a,m,cert,h[5:7])==protected
    row["events"].append("unrelated_source_revision_exact")
    # Requested source change invalidates old frame, fresh read changes
    # reliability estimate while preserving another point exactly.
    revise(b,s,x,data,35,.025);stale=project_influence_current(b,a,m,cert,h[5:7])
    assert stale.points[0].status=="stale_projected_point"and stale.points[1]==protected.points[1]
    fresh=refresh(b,s);new=project_influence_current(b,fresh,m,cert,h[5:7])
    assert new.points[1]==protected.points[1]and new.points[0].certificate_digest==cert.digest
    row["events"].append("requested_source_stale_then_current")
    row["requested_score_delta"]=new.points[0].score-protected.points[0].score
    # Actual typed opposing observations: preserve both facts, do not
    # delete or down-weight either. HKB source facet conflicts, no score.
    i=36;changed=x[i].copy();changed[0]+=.16
    for j in range(2):
        b.write(witness("source",f"source:{i}",f"entity{i:04d}",changed,
                        f"independent:conflict:{j}",labels=s[0].labels,source=f"conflict:{j}"))
    fresh=refresh(b,s);assert h[6] not in {p.anchor for p in fresh.region("source").points}
    conflict=project_influence_current(b,fresh,m,cert,h[5:7])
    assert conflict.points[1].score is None and conflict.points[0]==new.points[0]
    row["events"].append("typed_conflict_no_score_neighbor_exact")
    # Independent influence CAL source change does not invalidate base
    # chart but invalidates reliability certificate.
    revise(b,s,x,data,30,.02)
    assert project_ranked_current(b,fresh,m,(h[5],)).status=="candidate_only"
    assert project_influence_current(b,fresh,m,cert,(h[5],)).status=="stale_influence_cal"
    row["events"].append("source_cal_revision_only_reliability_stale")
    # Relevant FIT support source change/revocation invalidates base chart.
    b.revoke(a.region("source").point(f[0]).pins[0])
    assert project_influence_current(b,fresh,m,cert,(h[5],)).status=="stale_support_hkb"
    row["events"].append("source_support_revoked")
    return row

def run():
    return [panel(seed,ds,dt,intrinsic,noise)
            for seed in (619,631,643,659)
            for ds,dt in ((6,4),(8,12),(64,64))
            for intrinsic,noise in ((True,.008),(False,.025))]

if __name__=="__main__":
    print(json.dumps(dict(version="goa.cross-space-influence.v1",rows=run()),sort_keys=True,indent=2))
