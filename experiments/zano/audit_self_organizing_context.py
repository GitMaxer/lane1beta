"""Wave49 native causal lifecycle benchmark. Replay known Wave48 failures,
new cold mixture, ordered prefix on random native marker wiring, legitimate
composite teacher signatures, blind ablation. All controller admissions
from actual recurrent state; only actual delivered credit after native learn.
"""
from collections import Counter
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter_ns

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from audit_contextual_engrams import (fixture as old_fixture,make_owner as old_owner,
                  evaluate as old_evaluate,marker,chemical,CLASSES,CUES,N,Z,K,POLICY)
from native_contextual_engrams import ContextualSession
from native_plasticity_credit import NATIVE_SOURCE_SHA256
from native_self_organizing_context import LifecycleSession,LIFE_MODES
from contextual_engrams import ContextPolicy,FALLBACK
from self_organizing_context import LifePolicy

KNOWN=(4801,4807,4813,4817,4831,4837)
NEW=(4903,4909,4919,4921,4931,4937)
REGIMES=("wave48_replay","cold_mixed","native_ordered","composite","blind")
MODES=("wave48",)+LIFE_MODES
LIFE=LifePolicy()


def make_owner(seed,regime):
    if regime!="native_ordered":return old_owner(seed)
    # No context-specific target rewiring: ordered pulses use the same
    # marker-source set with ORIGINAL random native target rows/recurrent
    # graph. Only cue/distractor rows retain the controlled class opportunity.
    o=CorticalSynapticMesh(Z,N,seed=seed,connections_per_source=K,
                            learning_rate=.035,base_retention=.70)
    o.zone_targets[:,:12]=torch.tensor(CLASSES).view(1,1,K)
    return o


def fixture(seed,regime):
    if regime=="wave48_replay":return old_fixture(seed,"ambiguous")
    if regime=="composite":
        rng=np.random.default_rng(seed)
        labels=[{} for _ in range(3)]
        for cue in CUES:
            targets=rng.permutation(K)[:3]
            for i,t in enumerate(targets):labels[i][cue]=int(t)
        pairs=[(ctx,i) for ctx in range(3) for i in CUES]
        eps=[]
        for _ in range(8):
            for j in rng.permutation(len(pairs)):
                ctx,cue=pairs[int(j)]
                delay=int(rng.integers(4,9))
                distractions=[(int(rng.integers(Z)),int(rng.integers(6,12)),
                               float(rng.uniform(.25,.75))) if rng.random()<.65 else None
                              for _ in range(delay)]
                eps.append(dict(context=ctx,cue=cue,target=labels[ctx][cue],
                    true_target=labels[ctx][cue],corrupted=False,
                    marker="mix" if ctx==2 else "clean",marker_amp=float(rng.uniform(.8,1.2)),
                    gap=int(rng.integers(2,5)),amp=float(rng.uniform(.8,1.2)),
                    distractions=distractions,da=float(rng.uniform(.2,.8)),nmda=float(rng.uniform(.6,1.6))))
        return labels,eps
    labels,eps=old_fixture(seed,"clean")
    rng=np.random.default_rng(seed+490_000)
    for i,e in enumerate(eps):
        if regime=="cold_mixed" and (i<8 or rng.random()<.16):e["marker"]="mix"
        elif regime=="native_ordered":e["marker"]="ordered"
        elif regime=="blind":e["marker"]="absent"
    return labels,eps


def prefix(ctx,kind,amp,heldout=False):
    if kind!="ordered":return (marker(ctx,kind,amp,heldout),)
    order=(12,13,14) if ctx==0 else (14,13,12)
    # Same input source set, different temporal order, no disjoint engineered
    # targets. Held-out waveform changes amplitudes, not source identity.
    values=(.42,.27,.93) if heldout else (.35,.35,1.)
    out=[]
    for src,f in zip(order,values):
        sp=torch.zeros(Z,1,N);sp[1,0,src]=amp*f;out.append(sp)
    return tuple(out)


def train(s,e):
    s.start_episode();w=torch.ones(Z)
    for sp in prefix(e["context"],e["marker"],e["marker_amp"]):
        s.step(sp,w,chemical(s.next_tick,e["da"],e["nmda"]))
    sp=torch.zeros(Z,1,N)
    for _ in range(e["gap"]):s.step(sp,w,chemical(s.next_tick,e["da"],e["nmda"]))
    d=s.bind_context()
    sp[0,0,e["cue"]]=e["amp"]
    c=chemical(s.next_tick,e["da"],e["nmda"]);s.step(sp,w,c)
    for event in e["distractions"]:
        sp.zero_()
        if event is not None:sp[event[0],0,event[1]]=event[2]
        c=chemical(s.next_tick,e["da"],e["nmda"]);s.step(sp,w,c)
    credit=torch.zeros(N);credit[list(CLASSES)]=-1./(K-1);credit[CLASSES[e["target"]]]=1.
    r=s.reward(credit,c.plasticity_at(c.tick_id))
    assert d==(r.base.context if hasattr(r,"base") else r.context)
    return r


def evaluate(s,labels,seed,regime,kind="primary",reps=2):
    if regime=="wave48_replay":
        return old_evaluate(s,labels,seed,"clean" if kind=="primary" else kind,reps)
    digest=s.memory_digest();before=(s.logical_steps,s.total_updates)
    rng=np.random.default_rng(seed+840_000)
    h=hashlib.sha256();scores=[];joints=[];same=[];routes=[];ticks=0
    for cue in CUES:
        for _ in range(reps):
            amp=float(rng.uniform(.65,1.35));ma=float(rng.uniform(.75,1.25));gap=int(rng.integers(2,6))
            outputs=[];correct=[]
            for ctx in range(len(labels)):
                o=s.eval_owner();w=torch.ones(Z)
                def drive(sp):
                    nonlocal ticks
                    tick=o.last_tick_id+1
                    f=o.integrate(sp,w,chemical(tick),tick)
                    ticks+=1;return f
                if kind=="primary":
                    pk=("ordered" if regime=="native_ordered" else "absent" if regime=="blind"
                        else "mix" if regime=="composite" and ctx==2 else "clean")
                else:pk=kind
                for sp in prefix(ctx,pk,ma,heldout=True):drive(sp)
                empty=torch.zeros(Z,1,N)
                for _ in range(gap):drive(empty)
                d=s.eval_bind(o);routes.append((ctx,d.bank,d.reason))
                sp=torch.zeros(Z,1,N);sp[0,0,cue]=amp
                a=drive(sp).activity[0,list(CLASSES)].numpy().copy()
                for _ in range(3):f=drive(empty)
                b=f.activity[0,list(CLASSES)].numpy().copy()
                h.update(a.tobytes());h.update(b.tobytes());outputs.append((a,b))
                target=labels[ctx][cue]
                vals=[];cs=[]
                for x in (a,b):
                    m=float(x[target]-np.max(np.delete(x,target)))
                    acc=float(x[target]==x.max())/int(np.count_nonzero(x==x.max()))
                    vals.extend((m,acc));cs.append(m>0)
                scores.append((ctx,*vals));correct.append(cs)
            joints.append(tuple(all(x[i] for x in correct) for i in (0,1)))
            same.append(all(all(np.array_equal(a.view(np.uint32),b.view(np.uint32))
                        for a,b in zip(outputs[0],v)) for v in outputs[1:]))
    v=np.asarray(scores,dtype=np.float64)
    keys=("cue_margin","cue_accuracy","recurrent_margin","recurrent_accuracy")
    result=dict(zip(keys,map(float,v[:,1:].mean(0))))
    for ctx in range(len(labels)):
        result["context_"+str(ctx)]=dict(zip(keys,map(float,v[v[:,0]==ctx,1:].mean(0))))
    result.update(joint_cue_accuracy=float(np.mean([x[0] for x in joints])),
                  joint_recurrent_accuracy=float(np.mean([x[1] for x in joints])),
                  paired_equal_rate=float(np.mean(same)),
                  fallback_rate=sum(k==FALLBACK for _,k,_ in routes)/len(routes),
                  route_counts={str(ctx):dict(Counter(str(k) for c,k,_ in routes if c==ctx))
                                for ctx in range(len(labels))},
                  reasons=dict(Counter(r for _,_,r in routes)),
                  output_sha256=h.hexdigest(),eval_ticks=ticks)
    assert s.memory_digest()==digest and (s.logical_steps,s.total_updates)==before
    return result


def experiment(seed,regime,mode,labels,eps):
    start=perf_counter_ns();p=replace(LIFE,slots=3 if regime=="composite" else 2)
    s=(ContextualSession(make_owner(seed,regime),"context_sparse",POLICY,ContextPolicy(max_contexts=p.slots))
       if mode=="wave48" else LifecycleSession(make_owner(seed,regime),mode,POLICY,p))
    life=mode!="wave48"
    checkpoints=tuple(range(0,len(eps)+1,len(eps)//4))
    points={"0":evaluate(s,labels,seed,regime)}
    receipts=[];peak=peak_archive=peak_atoms=peak_teacher=0
    for i,e in enumerate(eps,1):
        r=train(s,e);d=asdict(r)
        if life:
            d.update(d.pop("base"));peak_archive=max(peak_archive,d["archive_bytes"])
            peak_atoms=max(peak_atoms,d["atom_bytes"]);peak_teacher=max(peak_teacher,d["teacher_bytes"])
        d.update(d.pop("native"))
        assert d["proposed_mass"]<=POLICY.budget*(1+1e-10) and d["scale"]<=POLICY.max_scale
        receipts.append(d);peak=max(peak,s.store.retained_bytes)
        if i in checkpoints:points[str(i)]=evaluate(s,labels,seed,regime)
    negatives={k:evaluate(s,labels,seed,regime,k,reps=1) for k in ("absent","mix","unknown")}
    assert s.logical_steps==sum((3 if e["marker"]=="ordered" else 1)+e["gap"]+1+len(e["distractions"]) for e in eps)
    assert s.total_updates==sum(r["scale"]>0 for r in receipts)
    for v in negatives.values():assert v["paired_equal_rate"]==1. and v["joint_cue_accuracy"]==0.
    totals={k:sum(r[k] for r in receipts) for k in ("proposed_mass","actual_l1","recurrent_l1","installed_l1",
                "routing_ns","native_learn_ns","store_ns")}
    totals.update(peak_store_array_bytes=peak,final_store_array_bytes=s.store.retained_bytes,
        final_overlay_bytes=s.store.overlay_bytes,peak_archive_bytes=peak_archive,
        peak_atom_bytes=peak_atoms,peak_teacher_signature_bytes=peak_teacher,
        retained_router_array_bytes=s.native.router.retained_bytes,logical_ticks=s.logical_steps,
        native_updates=s.total_updates,native_integrate_ns=s.native.native_integrate_ns,
        all_routing_ns=s.native.routing_ns,all_store_ns=s.store_ns,
        lifecycle_ns=s.lifecycle_ns if life else 0,
        eval_ticks=sum(v["eval_ticks"] for v in points.values())+sum(v["eval_ticks"] for v in negatives.values()),
        elapsed_with_eval_ns=perf_counter_ns()-start)
    tele=dict(reasons=dict(Counter(r["context"]["reason"] for r in receipts)),
              active_count=len(s.contexts.active) if life else len(s.contexts.prototypes))
    if life:
        events=[e for r in receipts for e in r["context"]["events"]]
        transfers=[v for r in receipts for v in r["transfers"]]
        tele.update(events=dict(Counter(e["kind"] for e in events)),
             event_reasons=dict(Counter(e["reason"] for e in events)),
             transfers=dict(Counter(v["kind"] for v in transfers)),
             restored=sum(v["restored"] for v in transfers),
             quarantine_l1=sum(v["l1"] for v in transfers if v["kind"]=="quarantine"),
             lost_archive_l1=sum(v["l1"] for v in transfers if v["kind"] in ("archive_evict","archive_expire")),
             encodings=dict(Counter(r["encoding"] for r in receipts)),
             final_atoms=len(s.contexts.atoms),qualified_composite=sum(a.composite for a in s.contexts.atoms.values()),
             archives=len(s.store.archives))
        assert len(s.contexts.atoms)<=p.atoms and len(s.contexts.active)<=p.slots
        assert len(s.store.archives)<=p.archive_limit
    final=points[str(len(eps))]
    metrics={k:final[k] for k in ("cue_margin","cue_accuracy","recurrent_margin","recurrent_accuracy",
                                 "joint_cue_accuracy","joint_recurrent_accuracy","fallback_rate")}
    metrics["joint_cue_curve"]=statistics.mean(points[str(j)]["joint_cue_accuracy"] for j in checkpoints if j)
    metrics["joint_recurrent_curve"]=statistics.mean(points[str(j)]["joint_recurrent_accuracy"] for j in checkpoints if j)
    if len(labels)==3:
        metrics["composite_cue_accuracy"]=final["context_2"]["cue_accuracy"]
        metrics["composite_recurrent_accuracy"]=final["context_2"]["recurrent_accuracy"]
    return dict(seed=seed,regime=regime,mode=mode,points=points,negatives=negatives,metrics=metrics,
                telemetry=tele,totals=totals,receipts=receipts)


def exact_checks(rows):
    by={(r["regime"],r["seed"],r["mode"]):r for r in rows}
    pairs=updates=evals=0
    for reg,seed in sorted({(r["regime"],r["seed"]) for r in rows}):
        checks=[("life_hybrid","life_dense")]
        if reg=="blind":checks.append(("wave48","life_hybrid"))
        for m,n in checks:
            a,b=by[reg,seed,m],by[reg,seed,n]
            for x,y in zip(a["receipts"],b["receipts"]):
                for key in ("working_sha256","proposed_mass","actual_l1","actual_l2","installed_l1"):
                    assert x[key]==y[key],(reg,seed,m,n,key)
                if m=="life_hybrid":assert x["context"]==y["context"]
                updates+=1
            for name in ("points","negatives"):
                for k,v in a[name].items():
                    assert v["output_sha256"]==b[name][k]["output_sha256"],(reg,seed,m,n,k)
                    evals+=1
            pairs+=1
    return dict(paired_runs=pairs,weight_update_hash_pairs=updates,evaluation_hash_pairs=evals)


def summarize(rows):
    out={}
    for reg in REGIMES:
        groups={mode:[r for r in rows if r["regime"]==reg and r["mode"]==mode] for mode in MODES}
        if not groups["wave48"]:continue
        out[reg]={}
        for mode,rs in groups.items():
            baseline=groups["wave48"]
            metrics={}
            for key in rs[0]["metrics"]:
                x=[r["metrics"][key] for r in rs];dif=[a-b["metrics"][key] for a,b in zip(x,baseline)]
                metrics[key]=dict(mean=statistics.mean(x),paired_mean=statistics.mean(dif),
                    paired_min=min(dif),paired_max=max(dif),
                    paired_positive=sum(v>0 for v in dif),paired_negative=sum(v<0 for v in dif))
            out[reg][mode]=dict(metrics=metrics,mean_totals={key:statistics.mean(r["totals"][key] for r in rs)
                                     for key in rs[0]["totals"]})
    return out


def main():
    torch.set_num_threads(1);torch.manual_seed(0)
    smoke="--smoke" in sys.argv
    rows=[];fixtures=[]
    for reg in REGIMES[:1] if smoke else REGIMES:
        seeds=KNOWN if reg=="wave48_replay" else NEW
        for seed in seeds[:1] if smoke else seeds:
            labels,eps=fixture(seed,reg)
            fixtures.append(dict(regime=reg,seed=seed,labels=labels,episodes=eps,
                sha256=hashlib.sha256(json.dumps(eps,sort_keys=True).encode()).hexdigest()))
            for mode in MODES:rows.append(experiment(seed,reg,mode,labels,eps))
    print(json.dumps(dict(protocol="wave49-native-self-organizing-context-v1",
        smoke=smoke,native_source=NATIVE_SOURCE_SHA256,torch=torch.__version__,numpy=np.__version__,
        platform=platform.platform(),cpu_threads=torch.get_num_threads(),known_seeds=KNOWN,new_seeds=NEW,
        modes=MODES,life_policy=asdict(LIFE),credit_policy=asdict(POLICY),fixtures=fixtures,rows=rows,
        exact_checks=exact_checks(rows),summary=summarize(rows)),allow_nan=False,indent=2))


if __name__=="__main__":main()
