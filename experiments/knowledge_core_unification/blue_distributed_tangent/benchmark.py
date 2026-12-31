"""Measured CPU controls on actual Wave14 HKB Atlas and learned Program.
Synthetic generator, no native owner, no GPU. Re-run with BLAS threads=1.
"""
import json,time,platform,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import world,calibration,record,HOME,PATHS,target
from ..hkb.contract import Query,LABELS,encode
from ..hkb.superposition import Memory,address,values
from ..hkb.trajectory import freeze,travel as old_travel
from .memory import TangentMemory
from .plan import PagePlan,read_batch
from .trajectory import travel

SEEDS=(9581,9587,9591)
SIZES=(8,12,16,24,32,40,64,96)
def keys(w):return tuple(address(Query.parse(p)) for p in w.queries.values())
def reference_batch(m,ks):
    assert m.current() and m.content_current()
    pending=set(ks);out={}
    for p in m.pages:
        selected=pending.intersection(s.key for s in p.slots)
        if selected:
            rows=p.unbind(m.seed);assert rows is not None
            out.update({k:rows[k] for k in selected});pending-=selected
    assert not pending and m.current() and m.content_current()
    return out

def timed(f,n=5):
    xs=[];res=None
    for _ in range(n):
        t=time.perf_counter_ns();res=f();xs.append((time.perf_counter_ns()-t)/1e6)
    return res,{"ms_median":float(np.median(xs)),"ms_p95":float(np.quantile(xs,.95)),"samples_ms":xs}

def panel(seed,width,n):
    w=world(seed,n)
    ks=keys(w)
    old,t0=timed(lambda:Memory.acquire(w.body,("sense",),width=width,seed=seed),3)
    new,t1=timed(lambda:TangentMemory.acquire(w.body,("sense",),width=width,seed=seed),3)
    base,ref_time=timed(lambda:reference_batch(old,ks))
    proposed,new_time=timed(lambda:read_batch(new,ks))
    plans,plan_compile=timed(lambda:tuple(PagePlan.compile(new,p) for p in new.pages),3)
    fast,plan_time=timed(lambda:read_batch(new,ks,plans))
    flat,flat_time=timed(lambda:{k:base[k] for k in ks})
    maxerr=0.;correct=0
    for k in ks:
        s,a=proposed[k];s2,b=fast[k]
        assert s==s2=="recovered" and a.mask==b.mask==base[k].mask
        e=max(float(np.max(np.abs(values(x)-values(base[k])))) for x in (a,b))
        maxerr=max(e,maxerr);correct+=int(e<1e-10)
    oa,na=old.allocation(),new.allocation()
    # Flat stores identical typed field values; directory/epoch proxy is included,
    # but Python object/index overhead and Atlas source journal are not counted.
    flat_payload=sum(values(x).nbytes for x in flat.values())
    plan_bytes=sum(p.nbytes() for p in plans)
    oldtotal=oa["payload"]+oa["directory"]+oa["generation_and_epoch"]
    newtotal=na["payload"]+na["directory"]+na["generation_and_epoch"]
    return dict(seed=seed,width=width,n=n,correct=correct,max_error=maxerr,old=oa,new=na,
                old_total=oldtotal,new_total=newtotal,flat_payload=flat_payload,
                flat_total_proxy=flat_payload+oa["directory"]+oa["generation_and_epoch"],
                plan_bytes=plan_bytes,planned_total=newtotal+plan_bytes,
                timings={"old_build":t0,"new_build":t1,"old_batch":ref_time,"new_batch":new_time,
                         "plan_compile":plan_compile,"planned_batch":plan_time,"flat_cached_read_lower_bound":flat_time})

def trajectory_panel(seed,width,n=24):
    b,maps,_=calibration(seed);theta=freeze(b,HOME,("a","b"))
    w=world(seed,n);p0=w.queries["held-0"];ks=keys(w);target_key=address(Query.parse(p0))
    m=TangentMemory.acquire(w.body,("sense",),width=width,seed=seed)
    old=Memory.acquire(w.body,("sense",),width=width,seed=seed)
    frozen=m;prior=m.generation;theta_pin=theta.digest
    errors=[];paths_ok=0;wrong_order_distinct=0
    for who,p in w.queries.items():
        for path in PATHS:
            a=travel(m,theta,p,path);r=old_travel(old,theta,p,path)
            assert a.status==r.status=="inferred"
            expected=target(w.states[who],path,maps);aa=dict(a.inferred);rr=dict(r.inferred)
            assert set(aa)==set(rr)=={LABELS[i] for i in expected}
            err=max(float(np.max(np.abs(np.array(aa[LABELS[i]])-v))) for i,v in expected.items())
            err=max(err,max(float(np.max(np.abs(np.array(aa[k])-rr[k]))) for k in aa))
            errors.append(err);paths_ok+=int(err<1e-10)
        a=travel(m,theta,p,PATHS[0]);r=travel(m,theta,p,PATHS[1])
        wrong_order_distinct+=int(set(dict(a.inferred))!=set(dict(r.inferred))
                                    or any(np.max(np.abs(np.array(dict(a.inferred)[k])-dict(r.inferred)[k]))>1e-10
                                           for k in set(dict(a.inferred)).intersection(dict(r.inferred))))
    base=read_batch(m,ks);before=travel(m,theta,p0,PATHS[0])
    plans=tuple(PagePlan.compile(m,p) for p in m.pages)
    updates=[];original=w.states["held-0"]
    for rev,state in ((1,{i:tuple(np.roll(v,1)) for i,v in original.items()}),(2,original),
                      (3,{i:tuple(np.roll(v,2)) for i,v in original.items()}),(4,original)):
        record(w.body,"obs-held-0","held-0",state,rev)
        assert not m.current()
        t=time.perf_counter_ns();new=m.refresh();dt=(time.perf_counter_ns()-t)/1e6
        read=read_batch(new,ks,plans);protect=0;maxerr=0.
        for k in ks:
            assert read[k][0]=="recovered"
            if k!=target_key:
                err=float(np.max(np.abs(values(base[k][1])-values(read[k][1]))));maxerr=max(maxerr,err)
                protect+=int(err<1e-10)
        out=travel(new,theta,p0,PATHS[0]);expected=target(state,PATHS[0],maps);vv=dict(out.inferred)
        err=max(float(np.max(np.abs(np.array(vv[LABELS[i]])-v))) for i,v in expected.items())
        assert out.status=="inferred" and theta.digest==theta_pin and new.generation!=m.generation
        fresh=TangentMemory.acquire(w.body,("sense",),width=width,seed=seed)
        compare=read_batch(fresh,ks)
        delta_err=max(float(np.max(np.abs(values(compare[k][1])-values(read[k][1])))) for k in ks)
        updates.append(dict(revision=rev,protected=protect,total_protected=n-1,protected_max_error=maxerr,
                            corrected_error=err,delta_vs_rebuild_error=delta_err,theta_unchanged=True,
                            stale_prior=True,updates=new.updates,ms_refresh=dt,
                            same_query=True,return_to_A=rev%2==0))
        m=new
    return dict(seed=seed,width=width,n=n,paths=paths_ok,total_paths=n*len(PATHS),max_path_error=max(errors),
                wrong_order_distinct=wrong_order_distinct,updates=updates)

def main(path):
    data=dict(ref="a56e3ca0a1846c2df9abd8711d2f4f2b23ca5679",python=sys.version,numpy=np.__version__,
              cpu=platform.machine(),seeds=SEEDS,capacity=[],trajectory=[])
    dest=Path(path)
    def save():dest.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    for seed in SEEDS:
        for width in (256,512):
            for n in SIZES:
                d=panel(seed,width,n);data["capacity"].append(d);save()
                print("capacity",seed,width,n,d["correct"],d["old"]["pages"],d["new"]["pages"],flush=True)
            d=trajectory_panel(seed,width);data["trajectory"].append(d);save()
            print("trajectory",seed,width,d["paths"],d["total_paths"],flush=True)
if __name__=="__main__":main(sys.argv[1])
