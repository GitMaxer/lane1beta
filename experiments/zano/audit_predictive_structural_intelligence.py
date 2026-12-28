"""Wave51: strict paired exact-screen equivalence, then predictive opportunity
auction and protected replay on new seeds. Development replay uses Wave50
fixtures unchanged. No evaluation data enters nomination, calibration,
proof or retention. Native source and Wave50 credit budget are unchanged.
"""
from collections import Counter
from dataclasses import asdict,is_dataclass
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
from native_plasticity_credit import NATIVE_SOURCE_SHA256
from recurrent_neurogenesis import GrowthPolicy
from native_recurrent_neurogenesis import GrowthSession,Episode
from native_predictive_structural_intelligence import PredictiveSession
from predictive_structural_intelligence import PredictivePolicy
from audit_recurrent_neurogenesis import (fixture as prior_fixture,episode,
    make_owner,evaluate,graph,SEEDS as KNOWN,N,CLASSES,SOURCES,CYCLES,BLOCK)

NEW=(5101,5107,5113,5119,5147,5153)
REGIMES=("vacancy","full","shift","blind","energy","distinct","context")
MODES=("wave50","screen","auction","protected")
GROWTH=GrowthPolicy();PRED=PredictivePolicy()


def extended(seed,regime):
    if regime not in ("distinct","context"):return prior_fixture(seed,regime)
    rng=np.random.default_rng(seed)
    old=tuple(map(int,rng.permutation(CLASSES)));new=old[1:]+old[:1]
    def make(r,i,j,stage,heldout=False):
        mapping=new if stage else old
        s=j+4 if stage and regime=="distinct" else j
        e=episode(r,i,s,mapping[j],"full",stage,heldout=heldout)
        if regime=="context":
            # Actual distinct physical cue support, not a task ID passed to
            # controller. The marker reaches the original random recurrent
            # graph; no context-specific target wiring or oracle routing.
            pulses=(e.pulses[0]+((1,12+stage,.55),),)+e.pulses[1:]
            e=Episode(e.episode_id,pulses,e.energy,e.ado,e.da,e.nmda,e.credit)
        return e
    train=[]
    for cycle in range(CYCLES):
        for window in range(2):
            for _ in range(BLOCK//len(SOURCES)):
                for j in rng.permutation(len(SOURCES)):
                    train.append(make(rng,len(train),int(j),int(cycle>=3)))
    a=[];b=[];r=np.random.default_rng(seed+51_000)
    for k in range(4):
        for j in SOURCES:
            e=make(r,10000+len(a),j,0,heldout=True);a.append(e)
            # Same held-out waveform: change only the physically observable
            # cue or marker and delivered observer-side credit.
            if regime=="distinct":
                z,s,amp=e.pulses[0][0];p=(((z,s+4,amp),),)+e.pulses[1:]
            else:
                z,s,amp=e.pulses[0][1];p=((e.pulses[0][0],(z,s+1,amp)),)+e.pulses[1:]
            c=np.asarray(e.credit,np.float32).copy();c[list(CLASSES)]=np.float32(-1/3);c[new[j]]=1.
            b.append(Episode(e.episode_id,p,e.energy,e.ado,e.da,e.nmda,tuple(map(float,c))))
    return train,a,b,old,new


def support_hash(s):
    h=hashlib.sha256()
    h.update(s.owner.zone_targets.numpy().tobytes())
    h.update((s.owner.zone_connection_weights.numpy()>0).tobytes())
    return h.hexdigest()


def experiment(seed,split,regime,mode,train,probes,shifted):
    start=perf_counter_ns()
    orig=make_owner(seed,regime)
    s=(GrowthSession(orig,"causal",GROWTH,seed+550_000) if mode=="wave50"
       else PredictiveSession(orig,mode,GROWTH,PRED,seed+550_000))
    start_graph=graph(s);records=[];cycles=[]
    zsupport=dict(targets=s.owner.zone_targets.numpy().tolist(),
        mask=(s.owner.zone_connection_weights.numpy()>0).tolist(),sha256=support_hash(s))
    checkpoints=[dict(old=evaluate(s,probes,regime),new=evaluate(s,shifted,regime),graph=start_graph)]
    for c in range(CYCLES):
        for i in range(BLOCK):
            q=s.train(train[(2*c)*BLOCK+i],nomination_window=True)
            q["native"]=asdict(q["native"]);records.append(q)
        nomination,ranking=s.nominate();nom_graph=graph(s)
        for i in range(BLOCK):
            q=s.train(train[(2*c+1)*BLOCK+i],nomination_window=False)
            q["native"]=asdict(q["native"]);records.append(q)
        pre=graph(s);q=s.validate();post=graph(s)
        cycles.append(dict(cycle=c,ranking=ranking,nom_graph=nom_graph,pre_graph=pre,post_graph=post,receipt=q))
        assert s.budget.edits<=GROWTH.max_edits and s.budget.probe_ticks<=GROWTH.max_probe_ticks
        assert support_hash(s)==zsupport["sha256"]
        assert post["active"]==start_graph["active"]+sum(e.nomination.kind=="birth" for e in s.events)
        if regime not in ("vacancy","energy"):assert post["active"]==start_graph["active"]
        if regime=="energy" and c<3:assert not s.events
        if regime=="blind":assert not s.events
        if q["before_sha256"]!=q["after_sha256"]:
            assert q["edit"] is not None and q["verdict"].accepted
            assert not q.get("retention_veto",False)
        if mode!="wave50":
            assert q["actual_probe_ticks"]<=q["probe_ticks"]
        checkpoints.append(dict(old=evaluate(s,probes,regime),new=evaluate(s,shifted,regime),graph=post))
    assert orig.total_steps==orig.total_updates==0
    assert s.owner.total_steps==sum(len(e.pulses) for e in train)
    assert s.owner.total_updates==sum(r["native"]["scale"]>0 for r in records)
    for r in records:assert r["native"]["proposed_mass"]<=s.native.router.policy.budget*(1+1e-10)
    s.budget.check()
    final=checkpoints[-1]
    actual=s.budget.probe_ticks if mode=="wave50" else s.actual_probe_ticks
    return dict(seed=seed,split=split,regime=regime,mode=mode,records=records,cycles=cycles,
        checkpoints=checkpoints,zonal_support=zsupport,
        metrics=dict(initial_accuracy=checkpoints[0]["new"]["strict_accuracy"],
            final_accuracy=final["new"]["strict_accuracy"],final_old_accuracy=final["old"]["strict_accuracy"],
            final_margin=final["new"]["margin"],final_utility=final["new"]["utility"],
            final_old_margin=final["old"]["margin"],curve=statistics.mean(v["new"]["strict_accuracy"] for v in checkpoints[1:]),
            pre_shift_old_accuracy=checkpoints[3]["old"]["strict_accuracy"]),
        costs=dict(logical_ticks=s.owner.total_steps,native_updates=s.owner.total_updates,
            reserved_probe_ticks=s.budget.probe_ticks,actual_probe_ticks=actual,
            nominal_probe_ticks=s.budget.probe_ticks if mode=="wave50" else s.nominal_probe_ticks,
            retention_nominal_ticks=getattr(s,"retention_nominal_ticks",0),
            proofs=getattr(s,"proofs",0),retention_proofs=getattr(s,"retention_proofs",0),
            retention_pairs=getattr(s,"retention_pairs",0),edits=s.budget.edits,
            births=sum(e.nomination.kind=="birth" for e in s.events),
            replacements=sum(e.nomination.kind=="replace" for e in s.events),
            earned=s.budget.earned,clipped=s.budget.clipped,tokens=s.budget.tokens,
            native_train_ns=s.train_ns,probe_ns=s.probe_ns,controller_ns=s.controller_ns,
            cone_ns=getattr(s,"cone_ns",0),forecast_ns=getattr(s,"forecast_ns",0),
            elapsed_ns=perf_counter_ns()-start),
        reasons=dict(Counter(v["receipt"]["reason"] for v in cycles)))


def parity(a,b):
    # Both compatibility arms must have literally identical learning,
    # routing, edits and detached evaluation outputs. The only difference is
    # proven-zero pairs not physically executed by screen.
    assert a["mode"]=="wave50" and b["mode"]=="screen"
    for x,y in zip(a["records"],b["records"]):
        assert x["graph_sha256"]==y["graph_sha256"] and x["tokens"]==y["tokens"]
        assert x["activity"]==y["activity"] and x["pre"]==y["pre"]
        for key in ("scale","proposed_mass","actual_l1","actual_l2","recurrent_l1"):
            assert x["native"][key]==y["native"][key]
    proof=probes=0
    for x,y in zip(a["cycles"],b["cycles"]):
        r,s=x["receipt"],y["receipt"]
        for key in ("nomination","edit","reason","verdict","before_sha256","after_sha256",
                    "probe_ticks","tokens_before","tokens_after","ids"):
            assert r[key]==s[key],(a["split"],a["regime"],a["seed"],x["cycle"],key,r[key],s[key])
        if r["verdict"] is not None:
            for u,v,aa,bb,c in zip(r["off"],r["on"],s["off"],s["on"],s["certificates"]):
                if c.no_credit_influence:
                    assert u==v and aa is None and bb is None;proof+=1
                else:assert u==aa and v==bb;probes+=1
    for x,y in zip(a["checkpoints"],b["checkpoints"]):
        assert x["old"]["hash"]==y["old"]["hash"] and x["new"]["hash"]==y["new"]["hash"]
    return dict(episodes=len(a["records"]),cycles=len(a["cycles"]),checkpoints=2*len(a["checkpoints"]),
                proven_zero=proof,executed_match=probes,
                baseline_ticks=a["costs"]["actual_probe_ticks"],screen_ticks=b["costs"]["actual_probe_ticks"])


def summarize(rows):
    out={}
    for split in ("development","new"):
        out[split]={}
        for reg in REGIMES:
            base=[r for r in rows if r["split"]==split and r["regime"]==reg and r["mode"]=="wave50"]
            if not base:continue
            out[split][reg]={}
            for m in MODES:
                rs=[r for r in rows if r["split"]==split and r["regime"]==reg and r["mode"]==m]
                if not rs:continue
                met={}
                for k in rs[0]["metrics"]:
                    v=[r["metrics"][k] for r in rs];d=[x-r["metrics"][k] for x,r in zip(v,base)]
                    met[k]=dict(mean=statistics.mean(v),paired_mean=statistics.mean(d),min=min(d),max=max(d),
                        positive=sum(x>0 for x in d),negative=sum(x<0 for x in d))
                out[split][reg][m]=dict(metrics=met,costs={k:statistics.mean(r["costs"][k] for r in rs)
                    for k in rs[0]["costs"]},reasons=dict(Counter(x["receipt"]["reason"] for r in rs for x in r["cycles"])))
    return out


if __name__=="__main__":
    torch.set_num_threads(1);torch.manual_seed(0)
    smoke="--smoke" in sys.argv
    rows=[];fixtures=[];pairs=[]
    for split,seeds,regimes,modes in (
        ("development",KNOWN,REGIMES[:5],MODES[:2]),
        ("new",NEW,REGIMES,MODES)):
        for reg in regimes[:1] if smoke else regimes:
            for seed in seeds[:1] if smoke else seeds:
                train,probes,shifted,old,new=extended(seed,reg)
                f=dict(split=split,seed=seed,regime=reg,train=[asdict(e) for e in train],
                    probes=[asdict(e) for e in probes],shifted=[asdict(e) for e in shifted],
                    observer_old=old,observer_new=new)
                f["sha256"]=hashlib.sha256(json.dumps(f,sort_keys=True).encode()).hexdigest()
                fixtures.append(f);rs=[]
                for mode in modes:rs.append(experiment(seed,split,reg,mode,train,probes,shifted))
                pairs.append(dict(split=split,regime=reg,seed=seed,**parity(rs[0],rs[1])))
                rows.extend(rs)
    print(json.dumps(dict(protocol="wave51-predictive-structural-intelligence-v1",
        smoke=smoke,native_source=NATIVE_SOURCE_SHA256,torch=torch.__version__,numpy=np.__version__,
        platform=platform.platform(),growth_policy=asdict(GROWTH),predictive_policy=asdict(PRED),
        known_seeds=KNOWN,new_seeds=NEW,fixtures=fixtures,rows=rows,parity=pairs,summary=summarize(rows)),
        default=lambda x:asdict(x) if is_dataclass(x) else TypeError(type(x)),indent=2,allow_nan=False))
