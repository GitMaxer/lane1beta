"""Prospective native phase ingress intervention at actual cortical step.

Disposable owner-scoped instance hook, no production modifications. The original
public phase experiment is retained; this asks whether a matched angular
dose AFTER entry integration improves specific phase transport. No teacher,
token-target or native semantic learning. External readout only.
"""
from __future__ import annotations
import argparse,contextlib,json,lzma,time,subprocess
from functools import wraps
from pathlib import Path
import numpy as np
import torch
import ziwago.organism.integrated as integrated
import ziwago.organism.flat as flat
from ..blue_zone_activation.benchmark import make_core
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256,hasharray
from .native_chart_probe import weight_tensors,weight_changes
from .native_phasor_transport import (ANGLE,DIMS,SPLITS,RIDGES,INTEGRATED_BLOB,
    source_bank,pack,unpack,tensor,score,fit_ridge,predict,features,array,rng_pin)

FLAT_BLOB="7d4d69a8e5e44d7882ed2fc177b017af73b5f449"
SEEDS=(13511,13517)
ARMS=("pre_AB","pre_BA","post_AB","post_BA","post_sham_AB","post_sham_BA","post_static","stock_anchor")

def tangent(base,pulse,angle=ANGLE):
    x=np.asarray(base,dtype=float);z=np.asarray(pulse,dtype=float)
    if x.shape!=(64,) or z.shape!=(64,) or not np.isfinite(x).all() or not np.isfinite(z).all() or not np.isfinite(angle):
        raise ValueError("finite 64D boundary and pulse required")
    norm=np.linalg.norm(x)
    if norm<=1e-12:raise ValueError("zero base norm: no matched-angle intervention")
    u=x/norm;d=z-(z@u)*u;dn=np.linalg.norm(d)
    if dn<=1e-12:raise ValueError("no valid tangent pulse")
    y=norm*(np.cos(angle)*u+np.sin(angle)*d/dn)
    return y

def pulse_for(row,arm,t):
    z=np.zeros(64,dtype=float)
    if arm=="post_static":z[::2]=1./np.sqrt(32)
    else:
        label=arm.removeprefix("post_")
        z[::2]=np.asarray(row["schedules"][label][t],dtype=float)/np.sqrt(8)
    return z

def supplied_for(row,arm,t):
    if arm.startswith("pre_"):
        return np.asarray(row["stimuli"][arm.removeprefix("pre_")][t],dtype=np.float32)
    return np.asarray(row["anchor"],dtype=np.float32)

@contextlib.contextmanager
def scoped_cortical_boundary(core):
    """Only this exact disposable MoE owner, exactly one call per outer tick.

    The hook calls the real original step; it never creates spike outputs,
    bypasses clocks or changes learned weights. Raw relay is observed from
    the real call before constructing a tangent. All other args untouched.
    """
    owner=core.moe_cortex;original=owner.step
    # evaluation_context installs an instance read-only wrapper. Wrap that
    # exact callable, not the class implementation, and keep it in the call
    # chain. No production method or other instance is altered.
    had_instance="step" in vars(owner);previous=vars(owner).get("step")
    state={"armed":False,"pulse":None,"calls":0,"record":None}
    @wraps(original)
    def step(x_in,*args,**kwargs):
        req(core.moe_cortex is owner,"cortical owner replaced within scoped read")
        if not state["armed"]:
            return original(x_in,*args,**kwargs)
        req(state["calls"]==0,"multiple real cortical calls in one physical tick")
        state["calls"]+=1
        # The exact audited Integrated.tick invokes this with learn=plastic.
        req(kwargs.get("learn") is False,"cortical plasticity unexpectedly enabled")
        ctx=kwargs.get("organism_context")
        req(isinstance(ctx,dict) and ctx.get("learning_enabled") is False,"native chemical learning unexpectedly enabled")
        raw=tensor(x_in)
        req(raw is not None and raw.size==64 and np.isfinite(raw).all(),"actual relay missing/nonfinite")
        x=raw.reshape(64).astype(float);norm=float(np.linalg.norm(x))
        pulse=state["pulse"]
        if pulse is None:
            y=x.copy();sent=x_in
        else:
            y=tangent(x,pulse)
            sent=torch.as_tensor(y.reshape(raw.shape),dtype=x_in.dtype,device=x_in.device)
        sent_np=tensor(sent).reshape(64)
        out=original(sent,*args,**kwargs)
        fs=tuple(getattr(out,"zone_event_frames",()))
        req(len(fs)==1,"one actual cortical event frame expected")
        actual=tensor(fs[0].router_input)
        req(actual is not None and actual.size==64,"missing actual cortical router vector")
        actual=actual.reshape(64)
        req(np.array_equal(actual,sent_np),"requested cortical input not identical to actual frame.router_input")
        norm2=float(np.linalg.norm(actual.astype(float)))
        angle=float(np.arccos(np.clip(x@actual.astype(float)/max(norm*norm2,1e-300),-1.,1.))) if norm>0 and norm2>0 else None
        if pulse is not None:
            req(abs(norm2-norm)<=max(1e-8,2e-7*norm),"boundary norm mismatch")
            req(angle is not None and abs(angle-ANGLE)<2e-6,"boundary angle mismatch")
        state["record"]={"relay":pack(raw.reshape(64)),"router":pack(actual),
                         "relay_norm":norm,"router_norm":norm2,"actual_angle":angle,
                         "exact_router_pin":True,"pulse":None if pulse is None else pack(pulse)}
        return out
    owner.step=step
    try:yield state
    finally:
        if had_instance:owner.step=previous
        else:delattr(owner,"step")

def run_window(core,row,arm,state,on_commit=None):
    out=[]
    for t in range(4):
        x=supplied_for(row,arm,t)
        state.update(armed=True,pulse=pulse_for(row,arm,t) if arm.startswith("post_") else None,calls=0,record=None)
        before=int(core.chemistry.tick);c0=int(core.moe_cortex.global_clock_tick)
        try:
            t0=time.perf_counter_ns()
            v=core._single_tick_cortical_step(torch.as_tensor(x,dtype=torch.float32),hippocampal_learning_override=False)
            ns=time.perf_counter_ns()-t0
        finally:state["armed"]=False
        req(int(core.chemistry.tick)==before+1 and int(core.moe_cortex.global_clock_tick)==c0+1,"not exactly one actual committed tick")
        if on_commit is not None:on_commit(dict(arm=arm,t=t,physical_tick=before+1,cortical_tick=c0+1,hook_calls=state["calls"]))
        req(state["calls"]==1 and state["record"] is not None,"scoped cortical hook not invoked")
        zs=tensor(v.zone_spikes);co=tensor(v.combined_spikes);me=tensor(v.mesh_activity)
        req(zs is not None and co is not None and me is not None and all(np.isfinite(u).all() for u in (zs,co,me)),"incomplete actual measured signal")
        out.append(dict(t=t,physical_tick=before+1,cortical_tick=c0+1,input=pack(x),latency_ns=ns,
                        spikes=pack(zs),spike_count=float(zs.sum()),combined=pack(co),mesh=pack(me),
                        atp=pack(tensor(core.chemistry.zone_atp)),ado=pack(tensor(core.chemistry.zone_ado)),**state["record"]))
    return out

def replay_equal(x,y):
    # Timing excluded. Primary measured arrays and clock parity required.
    keys=("input","relay","router","spikes","combined","mesh","atp","ado")
    return len(x)==len(y) and all(a[k]["sha256"]==b[k]["sha256"] for a,b in zip(x,y) for k in keys) and all(a["physical_tick"]==b["physical_tick"] and a["cortical_tick"]==b["cortical_tick"] for a,b in zip(x,y))

def native_run(seed,ids,assets,checkpoint,full_verify_every=24):
    req(subprocess.check_output(["git","hash-object",str(Path(integrated.__file__))],text=True).strip()==INTEGRATED_BLOB,"HMT14 overlay mismatch")
    req(subprocess.check_output(["git","hash-object",str(Path(flat.__file__))],text=True).strip()==FLAT_BLOB,"Flat overlay mismatch")
    c=make_core(seed,assets);start=time.monotonic()
    d=dict(seed=seed,status="preflight",integrated_blob=INTEGRATED_BLOB,flat_blob=FLAT_BLOB,
           arms=list(ARMS),scope="nonplastic actual router phase transport; no generation or semantic target",
           physical_ticks=0,preflight_ticks=0,replay_ticks=0,primary_ticks=0,
           rollback=dict(dynamic_verified=0,full_verified=0,dynamic_weight_audits=0,full_weight_audits=0,replay_windows=0))
    def save():
        d["wall_seconds"]=time.monotonic()-start;checkpoint(d)
    try:
        c.configure_online_learning(enabled=False)
        rows,native_hash=source_bank(seed,ids,c);d["rows"]=rows;d["native_sdr_hash"]=native_hash
        outside=c.export_runtime_state();outside_pin=data_sha256(outside);d["outside_initial_sha"]=outside_pin
        with c.evaluation_context(strict_content=True):
            initial=c.export_runtime_state();pin=data_sha256(initial)
            dy=c.export_language_dynamic_state(include_synapse_matrices=True);dy_pin=data_sha256(dy)
            dw=weight_tensors(dy);fw=weight_tensors(initial)
            d["rollback"].update(initial_full_sha=pin,initial_dynamic_sha=dy_pin,initial_rng_sha=rng_pin(),
                                 weight_paths=[list(p) for p in fw],dynamic_weight_paths=[list(p) for p in dw])
            def restore(force_full=False):
                c.load_language_dynamic_state(dy)
                snap=c.export_language_dynamic_state(include_synapse_matrices=True)
                req(data_sha256(snap)==dy_pin,"exact dynamic/RNG rollback mismatch")
                req(rng_pin()==d["rollback"]["initial_rng_sha"],"global RNG rollback mismatch")
                d["rollback"]["dynamic_verified"]+=1
                if force_full:
                    req(data_sha256(c.export_runtime_state())==pin,"exact periodic full runtime rollback mismatch")
                    d["rollback"]["full_verified"]+=1
            def weights(full=False):
                a=c.export_language_dynamic_state(include_synapse_matrices=True)
                req(not weight_changes(dw,a),"named dynamic W changed")
                d["rollback"]["dynamic_weight_audits"]+=1
                if full:
                    req(not weight_changes(fw,c.export_runtime_state(reuse_tensors=True)),"named full W changed")
                    d["rollback"]["full_weight_audits"]+=1
            def account(kind):
                def callback(receipt):
                    d["physical_ticks"]+=1;d[kind+"_ticks"]+=1;d["last_commit"]=receipt
                return callback
            with scoped_cortical_boundary(c) as state:
                # Dynamic snapshot was qualified by another physical path;
                # direct single-tick path independently preflighted here.
                restore(True)
                q=run_window(c,rows[0],"stock_anchor",state,account("preflight"))
                weights(True);restore(True)
                d["preflight"]=dict(status="pass",stock_records=q)
                d["status"]="running";save()
                rng=np.random.default_rng(seed+1891);nwin=0
                for ii in rng.permutation(len(rows)):
                    row=rows[int(ii)];row["actual"]={}
                    for arm in rng.permutation(ARMS):
                        arm=str(arm);sample_full=(nwin%full_verify_every==0)
                        restore(sample_full)
                        r=run_window(c,row,arm,state,account("primary"))
                        nwin+=1
                        weights(sample_full)
                        row["actual"][arm]={"records":r}
                    if row["source"]==0 and row["split"] in ("fit","held"):
                        # Predeclared 2 windows per owner replay, no relabeling.
                        restore(True);r=run_window(c,row,"post_AB",state,account("replay"))
                        weights(True);req(replay_equal(r,row["actual"]["post_AB"]["records"]),"exact post replay parity failed")
                        d["rollback"]["replay_windows"]+=1
                    if nwin%64==0:save()
                restore(True)
                req(d["primary_ticks"]==len(rows)*len(ARMS)*4,"primary tick cardinality")
        req(data_sha256(c.export_runtime_state())==outside_pin,"outside full evaluation rollback mismatch")
        d["rollback"]["outside_exact"]=True;d["status"]="complete";save()
        return d
    except BaseException as e:
        d.update(status="refused",error=type(e).__name__+": "+str(e));save();raise
    finally:c.close()

def matrix(rows,arms,labels,signal,mode,split):
    X=[];Y=[]
    for row in rows:
        if row["split"]!=split:continue
        for arm,label in zip(arms,labels):
            v=array(row,arm,signal);req(v is not None,"missing native output")
            y=np.asarray(row["schedules"][label],dtype=float)
            X.append(features(v,mode));Y.append(y if mode=="tick" else y.reshape(1,-1))
    return np.concatenate(X),np.concatenate(Y)

def evaluate_model(rows,signal,mode,train_arms,label_arms,testsets):
    x,y=matrix(rows,train_arms,label_arms,signal,mode,"fit");xc,yc=matrix(rows,train_arms,label_arms,signal,mode,"cal")
    lam=max(RIDGES,key=lambda l:(score(yc.reshape(-1,32),predict(fit_ridge(x,y,l),xc).reshape(-1,32))["correct_events"],l))
    m=fit_ridge(x,y,lam);out=dict(lam=lam,fit=score(y.reshape(-1,32),predict(m,x).reshape(-1,32)),cal=score(yc.reshape(-1,32),predict(m,xc).reshape(-1,32)))
    for k,(arms,labels) in testsets.items():
        xh,yh=matrix(rows,arms,labels,signal,mode,"held")
        z=predict(m,xh);out[k]=score(yh.reshape(-1,32),z.reshape(-1,32))
        out[k]["fit_prior"]=score(yh.reshape(-1,32),np.broadcast_to(y.mean(0),yh.shape).reshape(-1,32))
    return out

def analyze(d):
    rows=d["rows"];out={"distinction":{},"readout":{},"router_pairs":[]}
    pairs={"pre":("pre_AB","pre_BA"),"post":("post_AB","post_BA"),"sham":("post_sham_AB","post_sham_BA")}
    for signal in ("spikes","combined","mesh"):
        out["distinction"][signal]={};out["readout"][signal]={}
        for path,(aa,bb) in pairs.items():
            n={m:0 for m in ("trajectory","pool","final","first")};h=n.copy();vs={m:[] for m in n}
            for r in rows:
                a,b=array(r,aa,signal),array(r,bb,signal)
                for k,(u,v) in {"trajectory":(a,b),"pool":(a.sum(0),b.sum(0)),"final":(a[-1],b[-1]),"first":(a[0],b[0])}.items():
                    x=float(np.sum(np.abs(u-v)));vs[k].append(x);n[k]+=int(x>1e-8)
                    if r["split"]=="held":h[k]+=int(x>1e-8)
            out["distinction"][signal][path]=dict(all=n,held=h,median_l1={k:float(np.median(v)) for k,v in vs.items()})
        pre=pairs["pre"];post=pairs["post"];sham=pairs["sham"];true=("AB","BA");opposite=("BA","AB");actual_sham=("sham_AB","sham_BA")
        common={"pre_as_true":(pre,true),"post_as_true":(post,true),"post_opposite":(post,opposite),
                "sham_as_true":(sham,true),"static_as_true":(("post_static","post_static"),true),
                "stock_as_true":(("stock_anchor","stock_anchor"),true)}
        for mode in ("tick","trajectory","pool","final"):
            out["readout"][signal][mode]={
                "pre":evaluate_model(rows,signal,mode,pre,true,dict(common,pre_opposite=(pre,opposite))),
                "post":evaluate_model(rows,signal,mode,post,true,common),
                "sham_transport":evaluate_model(rows,signal,mode,sham,actual_sham,{"actual":(sham,actual_sham)})}
    for r in rows:
        def signal(a,k):return np.stack([unpack(z[k]).reshape(64) for z in r["actual"][a]["records"]])
        preA,preB=signal("pre_AB","router"),signal("pre_BA","router")
        postA,postB=signal("post_AB","router"),signal("post_BA","router")
        stock=signal("stock_anchor","router")
        suppliedA,suppliedB=signal("pre_AB","input"),signal("pre_BA","input")
        dn=float(np.linalg.norm(suppliedA-suppliedB))
        pre=float(np.linalg.norm(preA-preB));post=float(np.linalg.norm(postA-postB))
        def angles(a,b):
            return np.arccos(np.clip(np.sum(a*b,1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-300),-1,1))
        out["router_pairs"].append(dict(split=r["split"],source=r["source"],supplied_delta=dn,
            pre_delta=pre,post_delta=post,pre_ratio=pre/max(dn,1e-300),post_ratio=post/max(dn,1e-300),
            post_pre_ratio=post/max(pre,1e-300),supplied_pooled_delta=float(np.linalg.norm(suppliedA.sum(0)-suppliedB.sum(0))),
            pre_pooled_delta=float(np.linalg.norm(preA.sum(0)-preB.sum(0))),post_pooled_delta=float(np.linalg.norm(postA.sum(0)-postB.sum(0))),
            pre_vs_stock_angle=angles(preA,stock).tolist(),post_vs_stock_angle=angles(postA,stock).tolist(),
            post_actual_angle=[z["actual_angle"] for z in r["actual"]["post_AB"]["records"]],
            post_norm_error=max(abs(z["router_norm"]-z["relay_norm"]) for a in ARMS if a.startswith("post_") for z in r["actual"][a]["records"])))
    out["eventful_ticks"]={a:[sum(r["actual"][a]["records"][t]["spike_count"]>0 for r in rows) for t in range(4)] for a in ARMS}
    out["spike_counts"]={a:sum(z["spike_count"] for r in rows for z in r["actual"][a]["records"]) for a in ARMS}
    out["median_latency_ms"]={a:float(np.median([z["latency_ns"] for r in rows for z in r["actual"][a]["records"]])/1e6) for a in ARMS}
    out["chemistry"]={k:{p:dict(distinct=sum(not np.array_equal(unpack(r["actual"][aa]["records"][-1][k]),unpack(r["actual"][bb]["records"][-1][k])) for r in rows),
                                median_l1=float(np.median([np.abs(unpack(r["actual"][aa]["records"][-1][k])-unpack(r["actual"][bb]["records"][-1][k])).sum() for r in rows]))) for p,(aa,bb) in pairs.items()} for k in ("atp","ado")}
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS));p.add_argument("--full-verify-every",type=int,default=24)
    p.add_argument("--reanalyze",type=Path);a=p.parse_args()
    if a.reanalyze:
        d=json.loads(lzma.open(a.reanalyze).read());a.out.write_text(json.dumps([dict(seed=r["seed"],analysis=analyze(r),physical_ticks=r["physical_ticks"]) for r in d],indent=2,allow_nan=False));return
    req(a.full_verify_every>=1,"invalid verification cadence")
    old=np.random.default_rng(134000).choice(np.arange(32,50256),size=264,replace=False)
    allowed=np.arange(32,50256);allowed=allowed[~np.isin(allowed,old)]
    ids=np.random.default_rng(135000).choice(allowed,size=len(a.seeds)*sum(n for _,n in SPLITS)*3,replace=False).reshape(len(a.seeds),-1)
    results=[]
    def save(current):
        v=results+[current];tmp=a.out.with_suffix(".tmp")
        tmp.write_bytes(lzma.compress(json.dumps(v,separators=(",",":"),allow_nan=False).encode(),preset=3));tmp.replace(a.out)
    for seed,bank in zip(a.seeds,ids):
        r=native_run(seed,bank,a.assets,save,a.full_verify_every)
        r["analysis"]=analyze(r);save(r);results.append(r)
        print(seed,r["primary_ticks"],r["physical_ticks"],{k:v for k,v in r["rollback"].items() if isinstance(v,(bool,int))},flush=True)
if __name__=="__main__":main()
