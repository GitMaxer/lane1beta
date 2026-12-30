"""Matched recurrent experience cycle, source-linked synthetic views + HKB.
No native input or claim of semantics/physiology. Strong typed flat control.
"""
from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import argparse,json
import numpy as np
from ..hkb.bound_world import HOME,PATHS,calibration,world,paired,report,target,read_packet
from ..hkb.contract import LABELS,Query,decode,encode
from ..hkb.body import _receipt
from ..hkb.joint import factual
from ..hkb.trajectory import freeze
from ..hmce.vsa2_projector.morph_benchmark import Stream
from .experience_core import Experience,ExperienceCore

SEEDS=(9613,9619,9631,9643)
def elapsed(f):
    t=perf_counter_ns();r=f();return r,(perf_counter_ns()-t)/1e6

def run(seed,width):
    w=world(seed,4,reserved=("chart-source","new-subject"))
    core=ExperienceCore(w.body,"cycle",scope=HOME[0]);s=Stream(seed);s.context=HOME[1]
    cal,maps,_=calibration(seed);theta=freeze(cal,HOME,("a","b"));path=PATHS[0]
    qa=w.queries["held-0"];qb=read_packet("new-subject")
    va=s.samples(0,1)[0].point;vb=s.samples(1,1)[0].point
    checks=[];timing={};sizes={};flat_checks=0
    def read(q,v):
        return core.read(q,v,theta,path,width=width,seed=seed)
    def cohort(k,protect=()):
        def qualify(rows):
            return tuple(Experience(paired("chart-"+x.group,x.group,"fit","chart-source","sense","sensor",{},{}),
                                    s.sensor,x.point) for x in rows)
        return tuple(qualify(rows) for rows in (s.samples(k,72),s.samples(k,32),s.samples(4,48),protect))
    def learn(k,protect=(),ref=None):
        f,c,n,p=cohort(k,protect)
        result=core.acquire(HOME[1],s.sensor,f,c,n,protect=p,
                            operation="refine" if ref else "discover",ref=ref,expected_digest=core.digest())
        assert result["geometry_changed"],result["geometry"]
        return result,f
    def correct(frame,state,q):
        nonlocal flat_checks
        assert frame.status=="inferred",frame.status
        actual=dict(decode(frame.trajectory)["inferred"])
        expected=target(state,path,maps)
        assert set(actual)=={LABELS[i] for i in expected}
        for i,p in expected.items():np.testing.assert_allclose(actual[LABELS[i]],p,atol=1e-10,rtol=0)
        _,b=core.views();f=factual(b,Query.parse(q));assert f.evidence.status=="observed"
        direct=target({i:p for i,_,p in f.paired.rows},path,maps)
        assert direct.keys()==expected.keys()
        for i,p in direct.items():np.testing.assert_allclose(actual[LABELS[i]],p,atol=1e-10,rtol=0)
        flat_checks+=1
    assert read(qa,va).status=="unknown";checks.append("no_chart")
    (r,first),timing["acquire_A_ms"]=elapsed(lambda:learn(0))
    assert r["fact_writes"]==152;sizes["A"]=len(core.snapshot())
    a=read(qa,va);correct(a,w.states["held-0"],qa);checks.append("A")
    assert read(qb,vb).status=="unknown";frozen=ExperienceCore.restore(core.snapshot())
    new=w.states["held-2"]
    _,timing["write_B_facts_ms"]=elapsed(lambda:core.revise(tuple(report("fresh",g,"new-subject",new) for g in ("red","blue")),expected_digest=core.digest()))
    # Exact externally witnessed B facts remain accessible before its chart exists.
    b=read(qb,vb)
    assert b.status=="unknown" and decode(b.navigation)["read"]["facts"]["evidence"]["status"]=="observed"
    checks.append("B_fact_only")
    (r,second),timing["acquire_B_ms"]=elapsed(lambda:learn(1,s.samples(0,20)))
    sizes["B"]=len(core.snapshot());b=read(qb,vb);correct(b,new,qb)
    assert b.theta==a.theta and b.memory!=a.memory
    correct(read(qa,va),w.states["held-0"],qa)
    assert frozen.read(qb,vb,theta,path,width=width,seed=seed).status=="unknown"
    checks.append("B_new_chart_A_retained")
    # Two independent corrections, same chart/view/program; conflict never becomes output.
    next_state=w.states["held-3"]
    old_b=b
    for i,g in enumerate(("red","blue")):
        _,timing[f"B_revision_{i}_ms"]=elapsed(lambda:core.revise((report("fresh",g,"new-subject",next_state,1),),expected_digest=core.digest()))
        b=read(qb,vb)
        assert b.status==("disputed_field","inferred")[i]
    correct(b,next_state,qb);assert b.atlas==old_b.atlas and b.theta==old_b.theta and b.memory!=old_b.memory
    checks.append("frozen_theta_revision")
    # Withdraw one supporting chart observation, not the knowledge of B itself.
    cat,body=core.views();ref=cat.route(vb,HOME[1]).candidates[0].chart;archived=cat.chart(ref)
    source=decode(second[0].packet)["source"];pin=_receipt(body._active[source][0])
    _,timing["withdraw_chart_source_ms"]=elapsed(lambda:core.revise(revocations=(pin,),expected_digest=core.digest()))
    denied=read(qb,vb);assert denied.status=="stale_navigation"
    correct(read(qa,va),w.states["held-0"],qa)
    assert decode(denied.navigation)["read"]["facts"]["evidence"]["status"]=="observed"
    (_,third),timing["requalify_B_ms"]=elapsed(lambda:learn(1,(),ref))
    cat,_=core.views();ref2=cat.route(vb,HOME[1]).candidates[0].chart
    assert ref2.space==ref.space and ref2.version==ref.version+1 and cat.chart(ref)==archived
    correct(read(qb,vb),next_state,qb);checks.append("source_withdrawal_requalify_A_retained")
    sizes["final"]=len(core.snapshot())
    restored=ExperienceCore.restore(core.snapshot())
    assert restored.read(qb,vb,theta,path,width=width,seed=seed)==read(qb,vb)
    checks.append("reopen")
    # Identical recovered state on repeat; timing is workload-specific.
    ref_frame=read(qb,vb);samples=[]
    for _ in range(32):
        frame,ms=elapsed(lambda:read(qb,vb));assert frame==ref_frame;samples.append(ms)
    timing["warm_read_p50_ms"]=float(np.median(samples));timing["warm_read_p95_ms"]=float(np.quantile(samples,.95))
    return dict(seed=seed,width=width,checks=checks,flat_exact=flat_checks,snapshot_bytes=sizes,timing=timing,
                status="PASS",atlas=ref_frame.atlas,memory=ref_frame.memory,theta=ref_frame.theta)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS));p.add_argument("--widths",type=int,nargs="+",default=[256,512])
    a=p.parse_args();rows=[]
    for seed in a.seeds:
        for width in a.widths:
            try: row=run(seed,width)
            except Exception as e: row=dict(seed=seed,width=width,status="FAIL",error=f"{type(e).__name__}: {e}")
            rows.append(row);print(seed,width,row["status"],row.get("error",""),flush=True)
    a.out.write_text(json.dumps(dict(version="ukc.experience-cycle-benchmark.v1",rows=rows,
                         numpy=np.__version__,synthetic=True,native_activation=False),indent=2,sort_keys=True)+"\n")
    raise SystemExit(0 if all(row["status"]=="PASS" for row in rows) else 1)
if __name__=="__main__":main()
