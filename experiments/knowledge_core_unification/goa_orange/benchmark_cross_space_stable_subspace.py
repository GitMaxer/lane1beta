"""Actual HKB arbitrary stable-subspace certificates and equal-rank controls."""
from __future__ import annotations
from dataclasses import replace
from time import perf_counter
import json
import numpy as np
from .cross_space import extract
from .cross_space_ranked import align_ranked,project_ranked_current,coalesce_groups
from .cross_space_influence import build_rank_influence
from .cross_space_stable_subspace import certify_stable_current,project_stable_current
from .stable_subspace import select_stable_subspace,fixed_subspace,_GUARD
from .benchmark_wisdm_interspace import weights,grouped_select
from .test_cross_space_ranked import rectangular_world
from .test_cross_space import witness

def panel(seed,ds,dt,rank,intrinsic,noise):
    b,s,a,f,c,h,x,y,data=rectangular_world(seed,ds=ds,dt=dt,nfit=24,ncal=6,nhold=12,
        fit_cluster=2,low_intrinsic=intrinsic,noise=noise)
    before=b.dumps();alignment=align_ranked(a,"source","target",fit_anchors=f,validation_anchors=c,
                            ranks=(rank,),tolerance=.10,min_cal_coverage=.20)
    row=dict(seed=seed,source_width=ds,target_width=dt,requested_rank=rank,low_intrinsic=intrinsic,noise=noise,
             base_status=alignment.status,certificate_status=None,events=[])
    if alignment.candidate is None:return row
    m=alignment.candidate;cal=tuple(replace(r,packets=r.packets[30:35])for r in s)
    t0=perf_counter();q=certify_stable_current(b,a,m,cal,h[:5],tolerance=.10)
    cert_ms=1000*(perf_counter()-t0)
    influence=build_rank_influence(m);folds=tuple(f.Q for f in influence.folds)
    sub=select_stable_subspace(m.map.Q,folds)
    row.update(certificate_status=q.status,selected_rank=sub.rank,base_rank=m.map.effective_rank,
               rank_upper_bound=sub.rank_upper_bound,globally_maximal=sub.optimal_rank_certified,
               subspace_method=sub.method,support=sub.worst_principal_support,candidates=sub.candidates_evaluated,
               certificate_ms=cert_ms,certificate_hkb_calls=q.hkb_calls,controls=[])
    assert b.dumps()==before
    if sub.rank:
        # Evaluation-only separate current CAL/HELD target observations.
        c_atlas=extract(b,cal);h_atlas=extract(b,(replace(s[1],packets=s[1].packets[35:]),))
        ca,cb=(c_atlas.region(k)for k in ("source","target"))
        hx=np.asarray([a.region("source").point(k).coordinate for k in h[5:]])
        hy=np.asarray([h_atlas.region("target").point(k).coordinate for k in h[5:]])
        cx,cy=(np.asarray([r.point(k).coordinate for k in h[:5]])for r in (ca,cb))
        fy=np.asarray([m.target_support.point(k).coordinate for k in f]);fx=np.asarray([m.source_support.point(k).coordinate for k in f])
        fg=np.asarray(m.fit_group_components);fw=weights(fg);mu=fw@fy
        cg=coalesce_groups(ca,cb,h[:5]);cw=weights(cg)
        controls={"arbitrary":sub}
        controls.update({name:fixed_subspace(m.map.Q,folds,sub.rank,method=name)for name in ("prefix","axis","mean")})
        M,t,_=grouped_select(fx,fy,fg)
        for name,ss in [*controls.items(),("projected_full",sub),("projected_mean",sub)]:
            if name=="projected_full":
                cp=(cx@M+t-m.map.origin)@ss.target_basis.T;hp=(hx@M+t-m.map.origin)@ss.target_basis.T
            elif name=="projected_mean":
                z=(mu-m.map.origin)@ss.target_basis.T;cp=np.broadcast_to(z,(len(cx),len(z)));hp=np.broadcast_to(z,(len(hx),len(z)))
            else:
                cp=(cx@m.map.P)@ss.coefficients;hp=(hx@m.map.P)@ss.coefficients
            cr=cy-m.map.origin;hr=hy-m.map.origin
            cm=cr@ss.target_basis.T;hm=hr@ss.target_basis.T
            ce=np.linalg.norm(cp-cm,axis=1);he=np.linalg.norm(hp-hm,axis=1)
            known=float(cw@np.sum(cm*cm,axis=1));total=float(cw@np.sum(cr*cr,axis=1))
            coverage=known/total if total>1e-14 else 0.
            baseline=float(cw@np.sum((cm-(mu-m.map.origin)@ss.target_basis.T)**2,axis=1))
            gain=1.-float(cw@(ce**2))/baseline if baseline>1e-14 else -1.
            admitted=bool(ss.worst_principal_support>=.80+_GUARD and coverage>=.20 and
                           np.max(ce)<=.10 and (gain>=.05 or name=="projected_mean"))
            row["controls"].append(dict(name=name,support=ss.worst_principal_support,cal_coverage=coverage,
                cal_gain=gain,cal_max=float(np.max(ce)),held_projected_error=float(np.mean(he)),
                held_error_rows=len(he),qualified=admitted))
        assert (q.certificate is not None)==row["controls"][0]["qualified"]
    if q.certificate is None:return row
    cert=q.certificate
    t0=perf_counter();base=project_ranked_current(b,a,m,h[5:7]);base_ms=1000*(perf_counter()-t0)
    t0=perf_counter();old=project_stable_current(b,a,m,cert,h[5:7]);stable_ms=1000*(perf_counter()-t0)
    assert old.status=="stable_diagnostics_only"
    row.update(certificate_digest=cert.digest,unknown_target_rank=cert.subspace.unknown_target_rank,
               stable_hkb_calls=old.hkb_calls,base_hkb_calls=base.hkb_calls,stable_ms=stable_ms,base_ms=base_ms)
    for p,r in zip(base.points,old.points):
        np.testing.assert_array_equal(r.stable_coordinates,np.asarray(p.overlap_coordinates)@sub.coefficients)
        assert not hasattr(r,"approximate_full")and set(p.pins)<=set(r.pins)
    assert b.dumps()==before
    # Current source changes preserve unaffected neighbor; old frame stale.
    def revise(i):
        new=x[i].copy();new[0]+=.025
        for g in range(2):
            source,group=data["source",i,g]
            b.write(witness("source",f"source:{i}",f"entity{i:04d}",new,group,
                            labels=s[0].labels,source=source,revision=1),expected_prior=0)
    revise(41);assert project_stable_current(b,a,m,cert,h[5:7])==old
    row["events"].append("unrelated_source_exact")
    revise(35);stale=project_stable_current(b,a,m,cert,h[5:7])
    assert stale.points[0].status=="stale_projected_point"and stale.points[1]==old.points[1]
    fresh=extract(b,(s[0],replace(s[1],packets=s[1].packets[:30])))
    new=project_stable_current(b,fresh,m,cert,h[5:7])
    assert new.points[1]==old.points[1]and new.points[0].certificate_digest==cert.digest
    row["events"].append("requested_source_stale_then_current")
    forged=replace(cert,cal_overlap_max=cert.cal_overlap_max+1.)
    assert project_stable_current(b,fresh,m,forged,(h[5],)).status=="invalid_stable_certificate"
    row["events"].append("forged_cal_metric_refused")
    revise(30);assert project_stable_current(b,fresh,m,cert,(h[6],)).status=="stale_stable_cal"
    row["events"].append("independent_cal_stale")
    b.revoke(a.region("source").point(f[0]).pins[0])
    assert project_stable_current(b,fresh,m,cert,(h[6],)).status=="stale_support_hkb"
    row["events"].append("map_support_stale")
    return row

def run():
    return [panel(seed,ds,dt,rank,intrinsic,noise)
            for seed in (619,631,643,659)
            for ds,dt in ((6,4),(8,12),(64,64))
            for rank in (2,3)
            for intrinsic,noise in ((True,.008),(False,.025))]

if __name__=="__main__":
    print(json.dumps(dict(version="goa.cross-space-stable-subspace.v1",rows=run()),sort_keys=True,indent=2))
