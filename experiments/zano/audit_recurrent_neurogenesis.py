"""Wave50: paired native delayed-association experiment; structural contact
birth/replacement, native weight learning, energy-starvation/recovery,
nonstationary teacher, indistinguishable-input negative control. No observer
labels or evaluation tapes enter growth. Native causal interventions replay
only subsequently delivered training episodes after a frozen nomination.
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
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from native_plasticity_credit import NATIVE_SOURCE_SHA256
from recurrent_neurogenesis import GrowthPolicy
from native_recurrent_neurogenesis import GrowthSession,Episode,digest

N,Z,K=24,2,4
SOURCES=tuple(range(4));CLASSES=tuple(range(16,20))
SEEDS=(5003,5009,5011,5021,5023,5039)
REGIMES=("vacancy","full","shift","blind","energy")
MODES=GrowthSession.MODES
CYCLES=6;BLOCK=12
POLICY=GrowthPolicy()


def make_owner(seed,regime):
    o=CorticalSynapticMesh(Z,N,seed=seed,connections_per_source=K,
                         learning_rate=.035,base_retention=.82)
    # Controlled direct sensory projection: one identity row per source.
    # Native random recurrent target rows remain untouched initially.
    # Birth fixtures reserve one slot per row; full fixtures cannot grow
    # without competitively replacing a real existing contact.
    o.zone_targets.copy_(torch.arange(N).view(1,N,1).expand(Z,N,K))
    if regime in ("vacancy","energy"):
        o.recurrent_connection_weights[:,0]=0
        o.recurrent_connection_weights[:,1:]=1/(K-1)
    return o


def episode(rng,i,source,target,regime,stage,heldout=False):
    # Identical shared source set, random held-out amplitudes/delay/distractor.
    # Association is not encoded by a direct input to the output populations.
    amp=float(rng.uniform(1.05,1.8) if heldout else rng.uniform(1.25,1.65))
    delay=int(rng.integers(2,5))
    p=[((0,0 if regime=="blind" else source,amp),)]
    for j in range(delay):
        y=((1,int(rng.integers(8,12)),float(rng.uniform(.15,.35))),) if j==0 and rng.random()<.5 else ()
        p.append(y)
    energy=.10 if regime=="energy" and stage<3 and not heldout else float(rng.uniform(.88,.98))
    ado=.35 if regime=="energy" and stage<3 and not heldout else .015
    credit=np.zeros(N,np.float32);credit[list(CLASSES)]=np.float32(-1/3);credit[target]=1
    return Episode(i,tuple(p),energy,ado,float(rng.uniform(.25,.75)),
                   float(rng.uniform(.75,1.25)),tuple(map(float,credit)))


def fixture(seed,regime):
    rng=np.random.default_rng(seed)
    old=tuple(map(int,rng.permutation(CLASSES)))
    new=old[1:]+old[:1] if regime=="shift" else old
    train=[]
    for cycle in range(CYCLES):
        mapping=old if cycle<3 else new
        for window in range(2):
            for _ in range(BLOCK//len(SOURCES)):
                # For blind, each four labels share literally identical
                # input/chemistry; only actual delivered credit differs.
                if regime=="blind":
                    exemplar=episode(rng,len(train),0,mapping[0],regime,cycle)
                    for j in rng.permutation(len(SOURCES)):
                        c=np.zeros(N,np.float32);c[list(CLASSES)]=np.float32(-1/3);c[mapping[j]]=1.
                        train.append(Episode(len(train),exemplar.pulses,exemplar.energy,exemplar.ado,
                            exemplar.da,exemplar.nmda,tuple(map(float,c))))
                else:
                    for j in rng.permutation(len(SOURCES)):
                        train.append(episode(rng,len(train),int(j),mapping[j],regime,cycle))
    # Independent held-out tape (never supplied to nominate or validate).
    r=np.random.default_rng(seed+50_000)
    probes=[]
    for rep in range(4):
        for j in SOURCES:
            if regime=="blind":
                if j==0:ex=episode(r,10000+len(probes),0,old[0],regime,0,heldout=True)
                c=np.zeros(N,np.float32);c[list(CLASSES)]=np.float32(-1/3);c[old[j]]=1.
                probes.append(Episode(10000+len(probes),ex.pulses,ex.energy,ex.ado,ex.da,ex.nmda,tuple(map(float,c))))
            else:probes.append(episode(r,10000+len(probes),j,old[j],regime,0,heldout=True))
    shifted=[]
    for e in probes:
        c=np.asarray(e.credit,np.float32).copy();j=old.index(int(np.argmax(c)))
        c[list(CLASSES)]=np.float32(-1/3);c[new[j]]=1.
        shifted.append(Episode(e.episode_id,e.pulses,e.energy,e.ado,e.da,e.nmda,tuple(map(float,c))))
    return train,probes,shifted,old,new


def evaluate(s,tape,regime):
    a=s.eval(tape);margins=[];acc=[];utils=[];h=hashlib.sha256();joint=[]
    rows=[]
    for (x,u),e in zip(a,tape):
        t=int(np.argmax(e.credit));y=x[list(CLASSES)];i=CLASSES.index(t)
        m=float(y[i]-np.max(np.delete(y,i)))
        margins.append(m);acc.append(float(m>0));utils.append(u)
        h.update(x.tobytes());rows.append(tuple(map(float,x)))
    if regime=="blind":
        for i in range(0,len(a),4):
            assert all(np.array_equal(a[i][0].view(np.uint32),a[j][0].view(np.uint32)) for j in range(i+1,i+4))
            joint.append(all(acc[i:i+4]))
        assert not any(joint)
    return dict(strict_accuracy=statistics.mean(acc),margin=statistics.mean(margins),
        utility=statistics.mean(utils),hash=h.hexdigest(),activity=rows,
        blind_joint_accuracy=statistics.mean(joint) if joint else None)


def graph(s):
    t,w,g=s.graph()
    return dict(targets=t.tolist(),weights=w.tolist(),generations=g.tolist(),
                sha256=digest(s.owner,g),active=int(np.count_nonzero(w)))


def experiment(seed,regime,mode,train,probes,shifted,old,new):
    start=perf_counter_ns()
    orig=make_owner(seed,regime)
    s=GrowthSession(orig,mode,POLICY,seed+550_000)
    start_graph=graph(s);records=[];cycles=[]
    checkpoints=[dict(old=evaluate(s,probes,regime),new=evaluate(s,shifted,regime),graph=start_graph)]
    for c in range(CYCLES):
        for i in range(BLOCK):
            q=s.train(train[(2*c)*BLOCK+i],nomination_window=True)
            q["native"]=asdict(q["native"]);records.append(q)
        nomination,ranking=s.nominate();nom_graph=graph(s)
        for i in range(BLOCK):
            q=s.train(train[(2*c+1)*BLOCK+i],nomination_window=False)
            q["native"]=asdict(q["native"]);records.append(q)
        pre=graph(s)
        q=s.validate()
        for k in ("nomination","edit","verdict"):
            if q[k] is not None:q[k]=asdict(q[k])
        post=graph(s)
        cycles.append(dict(cycle=c,ranking=[asdict(n) for n in ranking],
            nom_graph=nom_graph,pre_graph=pre,post_graph=post,receipt=q))
        assert s.budget.edits<=POLICY.max_edits
        assert s.budget.probe_ticks<=POLICY.max_probe_ticks
        assert post["active"]==start_graph["active"]+sum(
            e.nomination.kind=="birth" for e in s.events)
        if regime in ("full","shift","blind"):assert post["active"]==start_graph["active"]
        if regime=="energy" and c<3:assert not s.events
        if mode=="fixed":assert not s.events and s.budget.probe_ticks==0
        if q["before_sha256"]!=q["after_sha256"]:
            assert q["edit"] is not None and (mode=="demand_only" or q["verdict"]["accepted"])
        checkpoints.append(dict(old=evaluate(s,probes,regime),new=evaluate(s,shifted,regime),graph=post))
    assert orig.total_steps==orig.total_updates==0
    assert s.owner.total_steps==sum(len(e.pulses) for e in train)
    assert s.owner.total_updates==sum(r["native"]["scale"]>0 for r in records)
    for r in records:assert r["native"]["proposed_mass"]<=s.native.router.policy.budget*(1+1e-10)
    s.budget.check()
    final=checkpoints[-1]
    result=dict(seed=seed,regime=regime,mode=mode,records=records,cycles=cycles,
        checkpoints=checkpoints,metrics=dict(initial_accuracy=checkpoints[0]["new"]["strict_accuracy"],
            final_accuracy=final["new"]["strict_accuracy"],final_old_accuracy=final["old"]["strict_accuracy"],
            final_margin=final["new"]["margin"],final_utility=final["new"]["utility"],
            curve=statistics.mean(v["new"]["strict_accuracy"] for v in checkpoints[1:]),
            pre_shift_old_accuracy=checkpoints[3]["old"]["strict_accuracy"]),
        costs=dict(logical_ticks=s.owner.total_steps,native_updates=s.owner.total_updates,
            probe_ticks=s.budget.probe_ticks,edits=s.budget.edits,births=sum(e.nomination.kind=="birth" for e in s.events),
            replacements=sum(e.nomination.kind=="replace" for e in s.events),earned=s.budget.earned,
            clipped=s.budget.clipped,tokens=s.budget.tokens,ledger_evictions=s.ledger.evictions,
            native_train_ns=s.train_ns,probe_ns=s.probe_ns,controller_ns=s.controller_ns,
            elapsed_ns=perf_counter_ns()-start),
        reasons=dict(Counter(v["receipt"]["reason"] for v in cycles)),
        actual_recurrent_l1=sum(r["native"]["recurrent_l1"] for r in records))
    return result


def summarize(rows):
    out={}
    for reg in REGIMES:
        baseline=[r for r in rows if r["regime"]==reg and r["mode"]=="fixed"]
        if not baseline:continue
        out[reg]={}
        for m in MODES:
            rs=[r for r in rows if r["regime"]==reg and r["mode"]==m]
            metrics={}
            for k in rs[0]["metrics"]:
                vals=[r["metrics"][k] for r in rs];d=[v-r["metrics"][k] for v,r in zip(vals,baseline)]
                metrics[k]=dict(mean=statistics.mean(vals),paired_mean=statistics.mean(d),
                    minimum=min(d),maximum=max(d),positive=sum(x>0 for x in d),negative=sum(x<0 for x in d))
            out[reg][m]=dict(metrics=metrics,costs={k:statistics.mean(r["costs"][k] for r in rs) for k in rs[0]["costs"]})
    return out


if __name__=="__main__":
    torch.set_num_threads(1);torch.manual_seed(0)
    smoke="--smoke" in sys.argv
    rows=[];fixtures=[]
    for regime in REGIMES[:1] if smoke else REGIMES:
        for seed in SEEDS[:1] if smoke else SEEDS:
            train,probes,shifted,old,new=fixture(seed,regime)
            f=dict(seed=seed,regime=regime,train=[asdict(e) for e in train],
                probes=[asdict(e) for e in probes],shifted=[asdict(e) for e in shifted],
                observer_old=old,observer_new=new)
            f["sha256"]=hashlib.sha256(json.dumps(f,sort_keys=True).encode()).hexdigest()
            fixtures.append(f)
            for mode in MODES:rows.append(experiment(seed,regime,mode,train,probes,shifted,old,new))
    print(json.dumps(dict(protocol="wave50-native-recurrent-neurogenesis-v1",
        smoke=smoke,native_source=NATIVE_SOURCE_SHA256,torch=torch.__version__,numpy=np.__version__,
        platform=platform.platform(),policy=asdict(POLICY),seeds=SEEDS,modes=MODES,
        fixtures=fixtures,rows=rows,summary=summarize(rows)),indent=2,allow_nan=False))
