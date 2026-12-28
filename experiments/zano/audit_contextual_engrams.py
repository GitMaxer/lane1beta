"""Wave48 paired native learning: contradictory identical cues in interleaved
observable contexts. No task/target supplied to the router. Controlled marker
wiring and explicitly frozen context prefix; not organically learned context
encoding or language. Dense exact, sparse exact, capped and reward-trust modes.
"""
from collections import Counter
from dataclasses import asdict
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
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot
from native_plasticity_credit import NATIVE_SOURCE_SHA256
from plasticity_credit import CreditPolicy
from native_contextual_engrams import ContextualSession,MODES
from contextual_engrams import ContextPolicy,RewardPolicy,FALLBACK

SEEDS=(4801,4807,4813,4817,4831,4837)
REGIMES=("clean","noisy","ambiguous","blind")
N,Z,K=32,2,4
CLASSES=(16,17,18,19)
CUES=tuple(range(6))
EPISODES=96
POLICY=CreditPolicy()
CONTEXT=ContextPolicy()
TRUST=RewardPolicy()
ROW_CAP=12
CHECKPOINTS=(0,24,48,72,96)


def make_owner(seed):
    o=CorticalSynapticMesh(Z,N,seed=seed,connections_per_source=K,
                            learning_rate=.035,base_retention=.70)
    # Identical opportunities for all cue/distractor rows; independent
    # context markers reach distinct recurrent populations (controlled
    # topology, not discovered). Recurrent targets remain native random.
    o.zone_targets[:,:12]=torch.tensor(CLASSES).view(1,1,K)
    for source,dest in ((12,range(20,24)),(13,range(24,28)),
                        (14,range(20,24)),(15,range(24,28)),(28,range(28,32))):
        o.zone_targets[1,source]=torch.tensor(tuple(dest))
    # Alternate unseen marker source rows with different analog projection.
    o.zone_connection_weights[1,14]=torch.tensor([.28,.22,.27,.23])
    o.zone_connection_weights[1,15]=torch.tensor([.23,.27,.22,.28])
    return o


def fixture(seed,regime):
    rng=np.random.default_rng(seed)
    noise=np.random.default_rng(seed+480_000)
    ambiguity=np.random.default_rng(seed+481_000)
    labels=[{i:int(rng.integers(K)) for i in CUES},{}]
    labels[1]={i:(labels[0][i]+int(rng.integers(1,K)))%K for i in CUES}
    eps=[]
    pairs=[(ctx,i) for ctx in (0,1) for i in CUES]
    for _ in range(EPISODES//len(pairs)):
        for j in rng.permutation(len(pairs)):
            ctx,cue=pairs[int(j)]
            delay=int(rng.integers(4,9))
            distractions=[(int(rng.integers(Z)),int(rng.integers(6,12)),
                           float(rng.uniform(.25,.75))) if rng.random()<.65 else None
                          for _ in range(delay)]
            e=dict(context=ctx,cue=cue,target=labels[ctx][cue],
                true_target=labels[ctx][cue],corrupted=False,
                marker="clean",marker_amp=float(rng.uniform(.8,1.2)),
                gap=int(rng.integers(2,5)),amp=float(rng.uniform(.8,1.2)),
                distractions=distractions,da=float(rng.uniform(.2,.8)),
                nmda=float(rng.uniform(.6,1.6)))
            if regime=="noisy" and noise.random()<.15:
                e["target"]=(e["target"]+int(noise.integers(1,K)))%K
                e["corrupted"]=True
            if regime=="ambiguous":
                u=ambiguity.random()
                if u<.22:e["marker"]="mix"
                elif u<.35:e["marker"]="absent"
            if regime=="blind":e["marker"]="absent"
            eps.append(e)
    return labels,eps


def chemical(tick,da=.5,nmda=1.):
    return MeshChemicalSnapshot(tick,"awake",{"ach":.6,"p_release":1.,
                                "da_phasic":da,"nmda_gain":nmda},
                                torch.tensor([[.95,.015,.1],[.95,.015,.1]]))


def marker(ctx,kind,amp,heldout=False):
    sp=torch.zeros(Z,1,N)
    source=14 if heldout else 12
    if kind=="clean":sp[1,0,source+ctx]=amp
    elif kind=="mix":sp[1,0,source:source+2]=amp*.5
    elif kind=="unknown":sp[1,0,28]=amp
    elif kind!="absent":raise ValueError("marker")
    return sp


def train_episode(s,e):
    s.start_episode()
    w=torch.ones(Z)
    c=chemical(s.next_tick,e["da"],e["nmda"])
    s.step(marker(e["context"],e["marker"],e["marker_amp"]),w,c)
    sp=torch.zeros(Z,1,N)
    for _ in range(e["gap"]):
        c=chemical(s.next_tick,e["da"],e["nmda"])
        s.step(sp,w,c)
    d=s.bind_context() # no inputs/labels, native state after silent ticks only
    sp[0,0,e["cue"]]=e["amp"]
    c=chemical(s.next_tick,e["da"],e["nmda"])
    s.step(sp,w,c)
    for event in e["distractions"]:
        sp.zero_()
        if event is not None:sp[event[0],0,event[1]]=event[2]
        c=chemical(s.next_tick,e["da"],e["nmda"])
        s.step(sp,w,c)
    credit=torch.zeros(N)
    credit[list(CLASSES)]=-1./(K-1)
    credit[CLASSES[e["target"]]]=1.
    r=s.reward(credit,c.plasticity_at(c.tick_id))
    assert d==r.context
    return r


def _score(x,target):
    margin=float(x[target]-np.max(np.delete(x,target)))
    acc=float(x[target]==x.max())/int(np.count_nonzero(x==x.max()))
    return margin,acc,margin>0


def evaluate(s,labels,seed,kind,reps=2):
    # Same perturbation for both context labels; markers differ only in
    # clean condition. No cue labels or context tags cross eval_bind.
    start_digest=s.memory_digest()
    before=(s.logical_steps,s.total_updates)
    rng=np.random.default_rng(seed+840_000)
    h=hashlib.sha256()
    values=[];joints=[];routes=[];equal=[];ticks=0
    for cue in CUES:
        for _ in range(reps):
            amp=float(rng.uniform(.65,1.35));ma=float(rng.uniform(.75,1.25))
            gap=int(rng.integers(2,6))
            pair=[];scores=[];banks=[]
            for ctx in (0,1):
                o=s.eval_owner()
                w=torch.ones(Z)
                def drive(sp):
                    nonlocal ticks
                    tick=o.last_tick_id+1
                    f=o.integrate(sp,w,chemical(tick),tick)
                    ticks+=1
                    return f
                drive(marker(ctx,kind,ma,heldout=True))
                empty=torch.zeros(Z,1,N)
                for _ in range(gap):drive(empty)
                d=s.eval_bind(o)
                sp=torch.zeros(Z,1,N);sp[0,0,cue]=amp
                a=drive(sp).activity[0,list(CLASSES)].numpy().copy()
                for _ in range(3):f=drive(empty)
                b=f.activity[0,list(CLASSES)].numpy().copy()
                h.update(a.tobytes());h.update(b.tobytes())
                sm,sa,sc=_score(a,labels[ctx][cue])
                rm,ra,rc=_score(b,labels[ctx][cue])
                values.append((ctx,sm,sa,rm,ra))
                pair.append((a,b));scores.append((sc,rc));banks.append(d.bank)
                routes.append((ctx,d.bank,d.reason))
            joints.append((scores[0][0] and scores[1][0],scores[0][1] and scores[1][1]))
            equal.append(all(np.array_equal(a.view(np.uint32),b.view(np.uint32))
                             for a,b in zip(pair[0],pair[1])))
    v=np.asarray(values,dtype=np.float64)
    keys=("cue_margin","cue_accuracy","recurrent_margin","recurrent_accuracy")
    result=dict(zip(keys,map(float,v[:,1:].mean(0))))
    for ctx in (0,1):
        result["context_"+str(ctx)]=dict(zip(keys,map(float,v[v[:,0]==ctx,1:].mean(0))))
    result.update(joint_cue_accuracy=float(np.mean([x[0] for x in joints])),
                  joint_recurrent_accuracy=float(np.mean([x[1] for x in joints])),
                  paired_equal_rate=float(np.mean(equal)),
                  fallback_rate=sum(k==FALLBACK for _,k,_ in routes)/len(routes),
                  route_counts={str(ctx):dict(Counter(str(k) for c,k,_ in routes if c==ctx))
                                for ctx in (0,1)},
                  reasons=dict(Counter(r for _,_,r in routes)),
                  output_sha256=h.hexdigest(),eval_ticks=ticks)
    assert s.memory_digest()==start_digest and (s.logical_steps,s.total_updates)==before
    return result


def experiment(seed,regime,mode,labels,eps):
    start=perf_counter_ns()
    s=ContextualSession(make_owner(seed),mode,POLICY,CONTEXT,TRUST,ROW_CAP)
    kind="absent" if regime=="blind" else "clean"
    points={"0":evaluate(s,labels,seed,kind)}
    receipts=[];peak=0;peak_proto=0;peak_trust=0
    for i,e in enumerate(eps,1):
        r=train_episode(s,e)
        d=asdict(r);d.update(d.pop("native"))
        assert d["proposed_mass"]<=d["budget"]*(1+1e-10)
        assert d["budget"]<=POLICY.budget and d["scale"]<=POLICY.max_scale
        receipts.append(d)
        peak=max(peak,s.store.retained_bytes)
        peak_proto=max(peak_proto,s.contexts.retained_bytes)
        peak_trust=max(peak_trust,s.trust.retained_bytes)
        if i in CHECKPOINTS:points[str(i)]=evaluate(s,labels,seed,kind)
    negatives={k:evaluate(s,labels,seed,k,reps=1) for k in ("absent","mix","unknown")}
    assert s.logical_steps==sum(2+e["gap"]+len(e["distractions"]) for e in eps)
    assert s.total_updates==sum(r["scale"]>0 for r in receipts)
    assert len(s.store.banks)<=CONTEXT.max_contexts+1
    assert len(s.contexts.prototypes)<=CONTEXT.max_contexts
    if regime=="blind" and not mode.startswith("global"):
        assert not s.contexts.prototypes and all(r["context"]["bank"]==FALLBACK for r in receipts)
    if mode!="context_capped":assert all(not r["store"]["discarded_rows"] for r in receipts)
    # Recognition agreement only for observer-side diagnostics (arbitrary
    # prototype IDs). Neither mapping nor correctness enters the session.
    confusion=[[0]*CONTEXT.max_contexts for _ in (0,1)]
    clean=ambiguous=ambig_fallback=corrected=0
    for e,r in zip(eps,receipts):
        b=r["context"]["bank"]
        if e["marker"]=="clean":
            clean+=1
            if b!=FALLBACK:confusion[e["context"]][b]+=1
        else:
            ambiguous+=1;ambig_fallback+=b==FALLBACK
        corrected+=e["corrupted"] and r["authority"]<1.
    recognized=sum(map(sum,confusion))
    correct=max(confusion[0][0]+confusion[1][1],confusion[0][1]+confusion[1][0])
    telemetry=dict(confusion=confusion,clean_routes=clean,recognized_clean=recognized,
        best_permutation_correct=correct,ambiguous_routes=ambiguous,
        ambiguous_fallback=ambig_fallback,prototypes=len(s.contexts.prototypes),
        reasons=dict(Counter(r["context"]["reason"] for r in receipts)),
        trust=dict(Counter(r["trust"] for r in receipts)),
        corrupted_total=sum(e["corrupted"] for e in eps),
        corrupted_downweighted=corrected,
        clean_downweighted=sum(not e["corrupted"] and r["authority"]<1.
                               for e,r in zip(eps,receipts)),
        confirmed_wrong=sum(e["corrupted"] and r["trust"]=="confirmed_change"
                            for e,r in zip(eps,receipts)))
    totals={k:sum(r[k] for r in receipts) for k in
            ("proposed_mass","actual_l1","recurrent_l1","installed_l1","budget",
             "routing_ns","native_learn_ns","store_ns")}
    totals.update(discarded_l1=sum(r["store"]["discarded_l1"] for r in receipts),
        discarded_rows=sum(r["store"]["discarded_rows"] for r in receipts),
        peak_store_array_bytes=peak,final_overlay_bytes=s.store.overlay_bytes,
        final_base_bytes=s.store.base.nbytes,final_store_array_bytes=s.store.retained_bytes,
        peak_prototype_bytes=peak_proto,peak_reward_signature_bytes=peak_trust,
        retained_router_array_bytes=s.native.router.retained_bytes,
        logical_ticks=s.logical_steps,native_updates=s.total_updates,
        native_integrate_ns=s.native.native_integrate_ns,
        all_routing_ns=s.native.routing_ns,all_store_ns=s.store_ns,
        eval_ticks=sum(v["eval_ticks"] for v in points.values())+
                   sum(v["eval_ticks"] for v in negatives.values()),
        elapsed_with_eval_ns=perf_counter_ns()-start)
    metrics={k:points[str(EPISODES)][k] for k in
             ("cue_margin","cue_accuracy","recurrent_margin","recurrent_accuracy",
              "joint_cue_accuracy","joint_recurrent_accuracy","fallback_rate")}
    metrics["joint_cue_curve"]=statistics.mean(points[str(j)]["joint_cue_accuracy"]
                                             for j in CHECKPOINTS if j)
    metrics["joint_recurrent_curve"]=statistics.mean(points[str(j)]["joint_recurrent_accuracy"]
                                                   for j in CHECKPOINTS if j)
    metrics["joint_per_proposal_l1"]=metrics["joint_cue_accuracy"]/max(totals["proposed_mass"],1e-12)
    return dict(seed=seed,regime=regime,mode=mode,points=points,negatives=negatives,
                metrics=metrics,telemetry=telemetry,totals=totals,receipts=receipts)


def exact_checks(rows):
    by={(r["regime"],r["seed"],r["mode"]):r for r in rows}
    pairs=frames=updates=0
    for reg,seed in sorted({(r["regime"],r["seed"]) for r in rows}):
        checks=[("context_dense","context_sparse")]
        if reg=="blind":checks += [("global","context_sparse"),("global_reliable","context_reliable")]
        for m,n in checks:
            a,b=by[reg,seed,m],by[reg,seed,n]
            for x,y in zip(a["receipts"],b["receipts"]):
                for key in ("working_sha256","proposed_mass","actual_l1","actual_l2","installed_l1"):
                    assert x[key]==y[key],(reg,seed,m,n,key)
                if m=="context_dense":assert x["context"]==y["context"]
                updates+=1
            for name in ("points","negatives"):
                for k,v in a[name].items():
                    assert v["output_sha256"]==b[name][k]["output_sha256"],(reg,seed,m,n,k)
                    frames+=1
            pairs+=1
        # Identical absent and mixed evaluation inputs cannot select both
        # different true labels. Even a trained context router has no tag.
        for mode in MODES:
            r=by[reg,seed,mode]
            for k,v in r["negatives"].items():
                assert v["paired_equal_rate"]==1. and v["joint_cue_accuracy"]==0.
    return dict(paired_runs=pairs,weight_update_hash_pairs=updates,evaluation_hash_pairs=frames)


def summarize(rows):
    out={}
    for reg in REGIMES:
        groups={mode:[r for r in rows if r["regime"]==reg and r["mode"]==mode] for mode in MODES}
        if not groups["global"]:continue
        out[reg]={}
        for mode,rs in groups.items():
            baseline=groups["global"]
            metrics={}
            for key in rs[0]["metrics"]:
                x=[r["metrics"][key] for r in rs]
                dif=[a-b["metrics"][key] for a,b in zip(x,baseline)]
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
        for seed in SEEDS[:1] if smoke else SEEDS:
            labels,eps=fixture(seed,reg)
            fixtures.append(dict(regime=reg,seed=seed,labels=labels,episodes=eps,
                sha256=hashlib.sha256(json.dumps(eps,sort_keys=True).encode()).hexdigest()))
            for mode in MODES:rows.append(experiment(seed,reg,mode,labels,eps))
    checks=exact_checks(rows)
    print(json.dumps(dict(protocol="wave48-native-contextual-recurrent-engrams-v1",
        smoke=smoke,native_source=NATIVE_SOURCE_SHA256,torch=torch.__version__,
        numpy=np.__version__,platform=platform.platform(),cpu_threads=torch.get_num_threads(),
        seeds=list(SEEDS[:1] if smoke else SEEDS),modes=MODES,episodes=EPISODES,
        credit_policy=asdict(POLICY),context_policy=asdict(CONTEXT),
        reward_policy=asdict(TRUST),capped_rows=ROW_CAP,
        fixtures=fixtures,rows=rows,exact_checks=checks,summary=summarize(rows)),
        allow_nan=False,indent=2))


if __name__=="__main__":main()
