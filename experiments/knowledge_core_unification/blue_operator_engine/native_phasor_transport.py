"""Actual Flat/HMT14 physical transport of a 4-bin balanced C phasor schedule.

No teacher, native learning, output token, HKB authority or semantic claim.
The 32 channel bin labels are constructed from the input itself and used
solely for the offline readout. Exact rollback per isolated source/arm.
"""
from __future__ import annotations
import argparse,base64,json,lzma,random,time,subprocess,pickle
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
import ziwago.organism.integrated as integrated
from ziwago.core.harmonic_microzones import compile_native_tokens
from ..blue_zone_activation.benchmark import make_core
from ..blue_zone_activation.geometry import Geometry,unit
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256,hasharray
from .phasors import PhasePermutation,SpikeEvents,unpack_real

DIMS=(12,12,8)
SPLITS=(("fit",18),("cal",8),("held",18))
ARMS=("AB","BA","sham_AB","sham_BA","static")
ANGLE=.22
INTEGRATED_BLOB="644ca0a5cdceb30d2744518e03688272de9d9a60"
SEEDS=(13411,13417)
RIDGES=(.001,.01,.1,1.,10.,100.)

def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def balanced_bins(h):
    x=np.asarray(h,dtype=float)
    if x.shape!=(64,) or not np.isfinite(x).all():raise ValueError("finite packed C frame")
    z=unpack_real(x);out=[];off=0
    for d in DIMS:
        role=z[off:off+d];p=np.argsort(np.angle(role),kind="stable")
        bins=np.empty(d,dtype=np.int64)
        bins[p]=np.repeat(np.arange(4),d//4)
        out.append(bins);off+=d
    return np.concatenate(out)

def operators(seed=13400):
    rng=np.random.default_rng(seed)
    ps=[]
    for shifts in ((1,0,2),(0,3,1)):
        p=[];q=[];off=0
        for d,s in zip(DIMS,shifts):
            p.extend((rng.permutation(d)+off).tolist())
            q.extend([s*np.pi/2]*d);off+=d
        ps.append(PhasePermutation(np.array(p),np.array(q)))
    A,B=ps
    req(not np.array_equal(A.then(B).permutation,B.then(A).permutation),"fixed operators accidentally commute")
    return A,B

def labels_from_bins(b):
    b=np.asarray(b)
    if b.shape!=(32,) or b.dtype.kind not in "iu" or np.any((b<0)|(b>3)):raise ValueError("32 integer bin labels")
    y=np.eye(4,dtype=np.uint8)[b].T
    off=0
    for d in DIMS:
        req(np.all(y[:,off:off+d].sum(1)==d//4),"unbalanced role schedule");off+=d
    return y

def construct(h,raw,seed):
    bins=balanced_bins(h);A,B=operators()
    ev=SpikeEvents((32,),4,np.arange(32),bins)
    ab=A.then(B).apply_events(ev);ba=B.then(A).apply_events(ev)
    req(np.array_equal(ab.time_bins,B.apply_events(A.apply_events(ev)).time_bins),"AB event composition")
    req(np.array_equal(ba.time_bins,A.apply_events(B.apply_events(ev)).time_bins),"BA event composition")
    req(np.array_equal(A.then(B).inverse().apply_events(ab).time_bins,bins),"AB event inverse")
    req(np.array_equal(B.then(A).inverse().apply_events(ba).time_bins,bins),"BA event inverse")
    rng=np.random.default_rng(seed)
    schedules={"AB":labels_from_bins(ab.time_bins),"BA":labels_from_bins(ba.time_bins)}
    # Independent per-source role-local channel shuffle. Same elementary
    # event multiset and balanced 3/3/2 at each tick, not true label timing.
    for arm in ("AB","BA"):
        v=(ab if arm=="AB" else ba).time_bins.copy();off=0
        for d in DIMS:v[off:off+d]=v[off:off+d][rng.permutation(d)];off+=d
        schedules["sham_"+arm]=labels_from_bins(v)
    anchor=np.asarray(raw,dtype=float).copy()
    anchor[::2]=0.;req(np.linalg.norm(anchor)>1e-12,"odd-coordinate projected anchor vanishes")
    anchor=unit(anchor)
    stimuli={}
    for arm in ARMS:
        if arm=="static":
            # Same time-averaged pulse direction, renormalized so each
            # physical input has the identical norm and angle; 32 nonzeros
            # vs 8, not equal per-tick sparsity.
            pulse=np.repeat((np.ones((1,32))/np.sqrt(32)),4,axis=0)
        else:pulse=schedules[arm].astype(float)/np.sqrt(8)
        z=np.zeros((4,64));z[:,::2]=pulse
        x=np.cos(ANGLE)*anchor[None,:]+np.sin(ANGLE)*z
        req(np.allclose(np.linalg.norm(x,axis=1),1.,atol=1e-12),"matched norm")
        req(np.allclose(x@anchor,np.cos(ANGLE),atol=1e-12),"matched angle")
        stimuli[arm]=x.astype(np.float32)
    req(np.allclose(stimuli["AB"].sum(0),stimuli["BA"].sum(0),atol=1e-7),"AB BA static sum")
    req(np.array_equal(schedules["AB"].sum(0),schedules["BA"].sum(0)),"AB BA same elementary event multiset")
    return schedules,stimuli,anchor,bins

def pack(x):
    a=np.asarray(x,dtype="<f4")
    return dict(shape=list(a.shape),data=base64.b64encode(a.tobytes()).decode("ascii"),sha256=digest(a))

def unpack(x):
    a=np.frombuffer(base64.b64decode(x["data"]),dtype="<f4").reshape(x["shape"])
    req(digest(a)==x["sha256"],"array receipt corruption")
    return a.astype(float)

def tensor(x):
    if not isinstance(x,torch.Tensor):return None
    return x.detach().float().cpu().contiguous().numpy().copy()

def rng_pin():
    return sha256(torch.random.get_rng_state().numpy().tobytes()+pickle.dumps(random.getstate())+pickle.dumps(np.random.get_state())).hexdigest()

def source_bank(seed,ids,core):
    ids=np.asarray(ids,dtype=int);n=sum(n for _,n in SPLITS)*3
    req(ids.shape==(n,) and len(np.unique(ids))==n,"source IDs must be disjoint")
    table=compile_native_tokens(core.vsa_encoder,ids.tolist(),dtype=np.float64)
    vectors=unit(table.flat)
    req(len({v.tobytes() for v in table.bins})==n,"native SDR collision in source bank")
    geo=Geometry(seed+145)
    rows=[];cursor=0
    before=int(core.chemistry.tick)
    for split,k in SPLITS:
        for j in range(k):
            ix=np.arange(cursor,cursor+3);cursor+=3
            tok=ids[ix].tolist();frame=geo.frame(vectors[ix],"factorized")
            raw=core.compute_stimulus_vec64(tok).detach().float().cpu().numpy().reshape(64).astype(float)
            req(np.linalg.norm(raw)>1e-12,"actual HMT input vanishes")
            sched,stim,anchor,bins=construct(frame.h,unit(raw),seed*1000+cursor)
            rows.append(dict(split=split,source=j,tokens=tok,h_digest=frame.digest,h=frame.h.tolist(),
                             raw=raw.tolist(),anchor=anchor.tolist(),bins=bins.tolist(),
                             schedules={a:y.tolist() for a,y in sched.items()},stimuli={a:x.tolist() for a,x in stim.items()},
                             ab_ba_different=bool(not np.array_equal(sched["AB"],sched["BA"])),
                             tick_multiset_equal=bool(sorted(tuple(v) for v in sched["AB"])==sorted(tuple(v) for v in sched["BA"]))))
    req(int(core.chemistry.tick)==before,"source extraction advanced clock")
    return rows,digest(table.bins)

def native_run(seed,ids,assets):
    req(subprocess.check_output(["git","hash-object",str(Path(integrated.__file__))],text=True).strip()==INTEGRATED_BLOB,"HMT14 overlay mismatch")
    core=make_core(seed,assets);start=time.monotonic();ticks=0
    try:
        core.configure_online_learning(enabled=False)
        rows,native_hash=source_bank(seed,ids,core)
        snap=core.export_runtime_state();pin=data_sha256(snap)
        tstate=torch.random.get_rng_state().clone();py=random.getstate();nr=np.random.get_state();rpin=rng_pin()
        def restore():
            core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False)
            torch.random.set_rng_state(tstate);random.setstate(py);np.random.set_state(nr)
            req(data_sha256(core.export_runtime_state())==pin,"exact physical rollback failed")
            req(rng_pin()==rpin,"exact RNG rollback failed")
        result=dict(seed=seed,native_sdr_hash=native_hash,initial=pin,rng_initial=rpin,rows=rows,arms=list(ARMS),
                    integrated_blob=INTEGRATED_BLOB,scope="native physical transport, no token or native learning")
        rng=np.random.default_rng(seed+933)
        order_rows=rng.permutation(len(rows)).tolist()
        for i in order_rows:
            row=rows[i];row["actual"]={}
            for arm in rng.permutation(ARMS):
                arm=str(arm);restore();rec=[]
                for t,v in enumerate(row["stimuli"][arm]):
                    x=np.asarray(v,dtype=np.float32);b=int(core.chemistry.tick);c=int(core.moe_cortex.global_clock_tick)
                    ts=time.perf_counter_ns()
                    out=core._single_tick_cortical_step(torch.as_tensor(x,dtype=torch.float32),hippocampal_learning_override=False)
                    dt=time.perf_counter_ns()-ts
                    req(int(core.chemistry.tick)==b+1 and int(core.moe_cortex.global_clock_tick)==c+1,"not exactly one committed physical tick")
                    ticks+=1
                    spikes=tensor(out.zone_spikes);req(spikes is not None,"missing actual zone spikes")
                    mesh=tensor(out.mesh_activity);combined=tensor(out.combined_spikes);presented=tensor(out.presented_input)
                    req(np.isfinite(spikes).all(),"nonfinite physical spikes")
                    rec.append(dict(t=t,physical_tick=b+1,cortical_tick=c+1,latency_ns=dt,input_sha=hasharray(x),
                                    spikes=pack(spikes),spike_count=float(spikes.sum()),combined=pack(combined) if combined is not None else None,
                                    mesh=pack(mesh) if mesh is not None else None,presented=pack(presented) if presented is not None else None,
                                    atp=pack(tensor(core.chemistry.zone_atp)),ado=pack(tensor(core.chemistry.zone_ado))))
                row["actual"][arm]=dict(records=rec,post_owner=data_sha256(core.export_runtime_state()))
        restore();result.update(physical_ticks=ticks,rollback_count=len(rows)*len(ARMS)+1,rollback_exact=True,wall_seconds=time.monotonic()-start)
        req(ticks==len(rows)*len(ARMS)*4,"physical tick receipt cardinality")
        return result
    finally:core.close()

def array(row,arm,signal):
    seq=[x[signal] for x in row["actual"][arm]["records"]]
    if any(v is None for v in seq):return None
    return np.stack([unpack(v).reshape(-1) for v in seq])

def score(y,z):
    y=np.asarray(y,dtype=bool);z=np.asarray(z,dtype=float)
    req(y.shape==z.shape and y.shape[-1]==32,"offline label/read shape mismatch")
    pred=np.zeros_like(y);off=0
    for d in DIMS:
        chosen=np.argsort(-z[...,off:off+d],axis=-1,kind="stable")[...,:d//4]+off
        np.put_along_axis(pred,chosen,True,axis=-1);off+=d
    hit=np.sum(pred&y,axis=-1)
    out=dict(correct_events=int(hit.sum()),events=int(y.sum()),exact_ticks=int(np.sum(hit==8)),ticks=int(hit.size),
             exact_cycles=int(np.sum(np.all(hit.reshape(-1,4)==8,axis=1))) if hit.size%4==0 else None)
    if hit.size%4==0:
        yy=y.reshape(-1,4,32);zz=z.reshape(-1,4,32)
        req(np.all(yy.sum(1)==1),"phase labels must have one event per channel")
        phase=(yy.argmax(1)==zz.argmax(1))
        out.update(correct_phase_channels=int(phase.sum()),phase_channels=int(phase.size),
                   exact_phase_cycles=int(np.sum(phase.all(1))))
    return out

def fit_ridge(x,y,lam):
    mu=x.mean(0);v=y.mean(0);a=x-mu;b=y-v
    # Dual ridge: no clipping of labels or fitted held targets.
    w=a.T@np.linalg.solve(a@a.T+lam*np.eye(len(a)),b)
    return mu,v,w

def predict(model,x):
    mu,v,w=model
    return (x-mu)@w+v

def features(x,mode):
    if mode=="tick":return x
    if mode=="trajectory":return x.reshape(1,-1)
    if mode=="pool":return x.sum(0,keepdims=True)
    if mode=="final":return x[-1:]
    raise ValueError(mode)

def matrix(rows,arm_source,arm_labels,signal,mode,split):
    X=[];Y=[]
    for row in rows:
        if row["split"]!=split:continue
        for a,b in zip(arm_source,arm_labels):
            v=array(row,a,signal);req(v is not None,"missing measured signal")
            y=np.asarray(row["schedules"][b],dtype=float)
            X.append(features(v,mode));Y.append(y if mode=="tick" else y.reshape(1,-1))
    return np.concatenate(X),np.concatenate(Y)

def eval_model(rows,signal,mode,train_arms,label_arms):
    x,y=matrix(rows,train_arms,label_arms,signal,mode,"fit")
    xc,yc=matrix(rows,train_arms,label_arms,signal,mode,"cal")
    lam=max(RIDGES,key=lambda l:(score(yc.reshape(-1,32),predict(fit_ridge(x,y,l),xc).reshape(-1,32))["correct_events"],l))
    m=fit_ridge(x,y,lam)
    out={"lambda":lam,"fit":score(y.reshape(-1,32),predict(m,x).reshape(-1,32)),
         "cal":score(yc.reshape(-1,32),predict(m,xc).reshape(-1,32))}
    arms_sets={"matched":(train_arms,label_arms)}
    if train_arms==("AB","BA"):
        arms_sets.update(opposite_as_true=(("AB","BA"),("BA","AB")),
                         sham_as_true=(("sham_AB","sham_BA"),("AB","BA")),
                         static_as_true=(("static","static"),("AB","BA")),
                         sham_as_actual=(("sham_AB","sham_BA"),("sham_AB","sham_BA")))
    for name,(aa,bb) in arms_sets.items():
        xh,yh=matrix(rows,aa,bb,signal,mode,"held")
        yh=yh.reshape(-1,32);zh=predict(m,xh).reshape(-1,32)
        out[name]=score(yh,zh)
        # Intercept-only prior from FIT labels, no physical signal.
        out[name]["fit_prior"]=score(yh,np.broadcast_to(y.mean(0),yh.shape if mode=="tick" else (len(xh),128)).reshape(-1,32))
    return out

def analyze(result):
    rows=result["rows"];out={"distinction":{},"readout":{}}
    for signal in ("spikes","combined","mesh"):
        if any(array(r,"AB",signal) is None for r in rows):continue
        counts={m:0 for m in ("trajectory","pool","final","first")}
        diffs={m:[] for m in counts};held={m:0 for m in counts}
        for row in rows:
            a,b=array(row,"AB",signal),array(row,"BA",signal)
            for name,(u,v) in {"trajectory":(a,b),"pool":(a.sum(0),b.sum(0)),"final":(a[-1],b[-1]),"first":(a[0],b[0])}.items():
                d=float(np.sum(np.abs(u-v)));diffs[name].append(d)
                counts[name]+=int(d>1e-8)
                if row["split"]=="held":held[name]+=int(d>1e-8)
        out["distinction"][signal]=dict(all=counts,held=held,median_l1={k:float(np.median(v)) for k,v in diffs.items()})
        out["readout"][signal]={}
        for mode in ("tick","trajectory","pool","final"):
            out["readout"][signal][mode]=dict(true=eval_model(rows,signal,mode,("AB","BA"),("AB","BA")),
                sham_transport=eval_model(rows,signal,mode,("sham_AB","sham_BA"),("sham_AB","sham_BA")))
    out["input_contract"]={
        "ab_ba_static_sum_max_error":max(float(np.max(np.abs(np.asarray(r["stimuli"]["AB"]).sum(0)-np.asarray(r["stimuli"]["BA"]).sum(0)))) for r in rows),
        "max_norm_error":max(float(np.max(np.abs(np.linalg.norm(np.asarray(r["stimuli"][a]),axis=1)-1.))) for r in rows for a in ARMS),
        "max_angle_error":max(float(np.max(np.abs(np.arccos(np.clip(np.asarray(r["stimuli"][a])@np.asarray(r["anchor"]),-1.,1.))-ANGLE))) for r in rows for a in ARMS),
        "distinct_event_schedules":sum(r["ab_ba_different"] for r in rows),
        "same_whole_tick_vector_multiset":sum(r["tick_multiset_equal"] for r in rows),
    }
    out["spike_counts"]={a:sum(t["spike_count"] for r in rows for t in r["actual"][a]["records"]) for a in ARMS}
    out["eventful_ticks"]={a:sum(t["spike_count"]>0 for r in rows for t in r["actual"][a]["records"]) for a in ARMS}
    out["latency_ms"]={a:float(np.median([t["latency_ns"] for r in rows for t in r["actual"][a]["records"]])/1e6) for a in ARMS}
    out["chemistry"]={}
    for chem in ("atp","ado"):
        out["chemistry"][chem]={"arms":{a:dict(mean_final=float(np.mean([unpack(r["actual"][a]["records"][-1][chem]).mean() for r in rows]))) for a in ARMS},
                                 "ab_ba_final_distinct":sum(not np.array_equal(unpack(r["actual"]["AB"]["records"][-1][chem]),unpack(r["actual"]["BA"]["records"][-1][chem])) for r in rows),
                                 "median_final_ab_ba_l1":float(np.median([np.abs(unpack(r["actual"]["AB"]["records"][-1][chem])-unpack(r["actual"]["BA"]["records"][-1][chem])).sum() for r in rows]))}
    return out

def audit_existing(seed_result,assets):
    """Fixed 2-source (first FIT/HELD), all-arm instrumentation replay.

    No protocol change; verify actual cortical router input and primary spike
    hashes on exact initial physical/RNG state. Separate physical tick ledger.
    """
    seed=seed_result["seed"];core=make_core(seed,assets);ticks=0
    try:
        core.configure_online_learning(enabled=False)
        oldrows=seed_result["rows"]
        ids=[t for r in oldrows for t in r["tokens"]]
        rows,native_hash=source_bank(seed,ids,core)
        req(native_hash==seed_result["native_sdr_hash"],"audit native source mismatch")
        req(all(r["h_digest"]==o["h_digest"] and r["stimuli"]==o["stimuli"] for r,o in zip(rows,oldrows)),"audit source/pulse mismatch")
        snap=core.export_runtime_state();pin=data_sha256(snap);rpin=rng_pin()
        req(pin==seed_result["initial"] and rpin==seed_result["rng_initial"],"audit initial owner/RNG mismatch")
        tr=torch.random.get_rng_state().clone();py=random.getstate();nr=np.random.get_state()
        def restore():
            core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False)
            torch.random.set_rng_state(tr);random.setstate(py);np.random.set_state(nr)
            req(data_sha256(core.export_runtime_state())==pin and rng_pin()==rpin,"audit exact rollback")
        receipts=[]
        for split in ("fit","held"):
            r=next(z for z in oldrows if z["split"]==split)
            for arm in ARMS:
                restore()
                for j,v in enumerate(r["stimuli"][arm]):
                    x=np.asarray(v,dtype=np.float32);b=int(core.chemistry.tick);c=int(core.moe_cortex.global_clock_tick)
                    out=core._single_tick_cortical_step(torch.as_tensor(x,dtype=torch.float32),hippocampal_learning_override=False)
                    req(int(core.chemistry.tick)==b+1 and int(core.moe_cortex.global_clock_tick)==c+1,"audit actual tick")
                    ticks+=1
                    primary=r["actual"][arm]["records"][j]
                    frames=tuple(out.zone_event_frames)
                    req(len(frames)==1,"audit expected one cortical event frame")
                    router=tensor(frames[0].router_input)
                    req(router is not None and router.size==64,"audit missing actual router vector")
                    sp=pack(tensor(out.zone_spikes));co=pack(tensor(out.combined_spikes));me=pack(tensor(out.mesh_activity))
                    receipts.append(dict(split=split,arm=arm,t=j,physical_tick=b+1,
                                         input_sha=hasharray(x),router=pack(router),router_linf_error=float(np.max(np.abs(router.reshape(64)-x))),
                                         spike_parity=sp["sha256"]==primary["spikes"]["sha256"],
                                         combined_parity=co["sha256"]==primary["combined"]["sha256"],
                                         mesh_parity=me["sha256"]==primary["mesh"]["sha256"],
                                         atp_parity=pack(tensor(core.chemistry.zone_atp))["sha256"]==primary["atp"]["sha256"],
                                         ado_parity=pack(tensor(core.chemistry.zone_ado))["sha256"]==primary["ado"]["sha256"]))
        restore()
        return dict(seed=seed,physical_ticks=ticks,rollback_count=11,rollback_exact=True,records=receipts,
                    scope="instrumentation-only fixed 2-source all-arm exact replay")
    finally:core.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS));p.add_argument("--audit-existing",type=Path);p.add_argument("--reanalyze",type=Path);a=p.parse_args()
    req(subprocess.check_output(["git","hash-object",str(Path(integrated.__file__))],text=True).strip()==INTEGRATED_BLOB,"HMT14 overlay mismatch")
    if a.audit_existing:
        data=json.loads(lzma.open(a.audit_existing).read());out=[]
        for r in data:
            out.append(audit_existing(r,a.assets));a.out.write_bytes(lzma.compress(json.dumps(out,separators=(",",":"),allow_nan=False).encode(),preset=3))
            print("audit",r["seed"],out[-1]["physical_ticks"],flush=True)
        return
    if a.reanalyze:
        data=json.loads(lzma.open(a.reanalyze).read())
        out=[dict(seed=r["seed"],physical_ticks=r["physical_ticks"],analysis=analyze(r)) for r in data]
        a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
        return
    ids=np.random.default_rng(134000).choice(np.arange(32,50256),size=len(a.seeds)*sum(n for _,n in SPLITS)*3,replace=False).reshape(len(a.seeds),-1)
    results=[]
    for seed,bank in zip(a.seeds,ids):
        r=native_run(seed,bank,a.assets);r["analysis"]=analyze(r);results.append(r)
        a.out.write_bytes(lzma.compress(json.dumps(results,separators=(",",":"),allow_nan=False).encode(),preset=3))
        print(seed,r["physical_ticks"],r["analysis"]["distinction"],r["analysis"]["eventful_ticks"],flush=True)
if __name__=="__main__":main()
