"""Wave52 prospective paired native benchmark. Same cue classes may require
contradictory delayed answers depending on an observed recurrent prefix.
No observer context label enters native session. One owner, same input tape,
same per-episode learn cap and global structural budget in all growth arms.
"""
from collections import Counter
from dataclasses import asdict,is_dataclass,replace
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
from native_recurrent_neurogenesis import Episode
from self_organizing_context import LifePolicy
from native_contextual_topological_engrams import TopologicalSession,Trial
from contextual_topological_engrams import image_digest

N,Z,K=24,2,4
CUES=tuple(range(4));CLASSES=tuple(range(16,20))
SEEDS=(5209,5211,5227,5231,5233,5237)
REGIMES=("switch","interleaved","cold_mixed","ordered","shared","blind")
MODES=TopologicalSession.MODES
LIFE=LifePolicy();GROWTH=replace(GrowthPolicy(),max_edits=16,max_probe_ticks=2400)
BLOCK=8;EPISODES=192


def owner(seed,regime):
    o=CorticalSynapticMesh(Z,N,seed=seed,connections_per_source=K,
                         learning_rate=.035,base_retention=.82)
    # Sensory identity projection, native random RECURRENT targets.
    # No direct class projection in the cue, and no context-specific graph
    # engineered into initial topology. Shared regime permits true birth.
    o.zone_targets.copy_(torch.arange(N).view(1,N,1).expand(Z,N,K))
    if regime=="shared":
        o.recurrent_connection_weights[:,0]=0
        o.recurrent_connection_weights[:,1:]=1/(K-1)
    return o


def prefix(ctx,kind,amp,gap,heldout=False):
    if kind=="ordered":
        order=(12,13,14) if ctx==0 else (14,13,12)
        scale=(.39,.30,.94) if heldout else (.35,.35,1.)
        p=tuple(((1,s,amp*a),) for s,a in zip(order,scale))
    elif kind=="absent":p=((),)
    elif kind=="mix":p=(((1,12,amp*.5),(1,13,amp*.5)),)
    elif kind=="unknown":p=(((1,15,amp),),)
    elif kind=="clean":p=(((1,12+ctx,amp),),)
    else:raise ValueError("prefix kind")
    return p+((),)*gap


def trial(rng,i,ctx,cue,target,kind,heldout=False):
    amp=float(rng.uniform(1.05,1.8) if heldout else rng.uniform(1.25,1.65))
    ma=float(rng.uniform(.75,1.25) if heldout else rng.uniform(.9,1.1))
    gap=int(rng.integers(2,5));delay=int(rng.integers(2,5))
    p=[((0,cue,amp),)]
    for j in range(delay):
        y=((1,int(rng.integers(8,12)),float(rng.uniform(.15,.35))),) if j==0 and rng.random()<.5 else ()
        p.append(y)
    c=np.zeros(N,np.float32);c[list(CLASSES)]=np.float32(-1/3);c[target]=1
    e=Episode(i,tuple(p),float(rng.uniform(.88,.98)),.015,float(rng.uniform(.25,.75)),
              float(rng.uniform(.75,1.25)),tuple(map(float,c)))
    return Trial(prefix(ctx,kind,ma,gap,heldout),e)


def fixture(seed,regime):
    rng=np.random.default_rng(seed)
    old=tuple(map(int,rng.permutation(CLASSES)))
    new=old[:2]+(old[3],old[2]) if regime=="shared" else old[1:]+old[:1]
    labels=(old,new);tape=[];observer=[]
    if regime=="switch":
        pairs=[(ctx,int(j)) for ctx in (0,1) for _ in range(EPISODES//8) for j in rng.permutation(4)]
    else:
        raw=[(ctx,j) for ctx in (0,1) for j in CUES]
        pairs=[raw[int(j)] for _ in range(EPISODES//8) for j in rng.permutation(8)]
    extra=np.random.default_rng(seed+520_000)
    for i,(ctx,cue) in enumerate(pairs):
        pk=("absent" if regime=="blind" else "ordered" if regime=="ordered" else
            "mix" if regime=="cold_mixed" and (i<8 or extra.random()<.12) else "clean")
        tape.append(trial(rng,i,ctx,cue,labels[ctx][cue],pk));observer.append(dict(context=ctx,cue=cue,kind=pk))
    assert len(tape)==EPISODES
    # Paired held-out tests: physically identical cue waveform/chemistry,
    # different prefix only; repeated conflict cannot be solved in blind.
    evalrng=np.random.default_rng(seed+521_000);tests=[];neg=[]
    for rep in range(3):
        for cue in CUES:
            kind="absent" if regime=="blind" else "ordered" if regime=="ordered" else "clean"
            x=trial(evalrng,10000+len(tests),0,cue,old[cue],kind,True)
            pulse=x.prefix[0];gap=len(x.prefix)-(3 if kind=="ordered" else 1)
            amp=(pulse[0][2]/.39 if kind=="ordered" else pulse[0][2] if pulse else 1.)
            c=np.asarray(x.suffix.credit,np.float32).copy();c[list(CLASSES)]=np.float32(-1/3);c[new[cue]]=1
            y=Trial(prefix(1,kind,amp,gap,True),replace(x.suffix,episode_id=x.suffix.episode_id+1,credit=tuple(map(float,c))))
            # For ordered, reconstruct source order with exactly the same
            # observed amplitude values (avoid arithmetic round-trip noise).
            if kind=="ordered":
                order=(14,13,12);y=Trial(tuple(((1,j,x.prefix[i][0][2]),) for i,j in enumerate(order))+((),)*gap,y.suffix)
            tests.extend((x,y))
            # Different teacher, identical physical inputs: no paired success
            # on contradictory labels is allowed on ambiguous no-marker tape.
            neg.extend((Trial(prefix(0,"absent",1.,gap,True),x.suffix),
                        Trial(prefix(1,"absent",1.,gap,True),y.suffix)))
    return tape,tests,neg,labels,observer


def evaluate(s,tests,labels,blind=False):
    h=hashlib.sha256();a=[];b=[];m=[];u=[];routes=[];joint=[];conflict=[];act=[];eqs=0
    before=s.contexts.digest()
    for i,x in enumerate(tests):
        y,q,d,uid=s.evaluate(x);h.update(y.tobytes());act.append(tuple(map(float,y)))
        k=int(np.argmax(x.suffix.credit))-CLASSES[0];z=y[list(CLASSES)]
        margin=float(z[k]-np.max(np.delete(z,k)));m.append(margin);u.append(q)
        (a if i%2==0 else b).append(float(margin>0))
        routes.append(dict(uid=uid,bank=d.bank,reason=d.reason))
        if i%2:
            j=bool(a[-1] and b[-1]);joint.append(j)
            same_label=np.argmax(tests[i-1].suffix.credit)==np.argmax(x.suffix.credit)
            if not same_label:conflict.append(j)
            equal=np.array_equal(np.asarray(act[-2],np.float32).view(np.uint32),y.view(np.uint32))
            eqs+=equal
            if blind:
                assert equal
                if not same_label:assert not j
    assert before==s.contexts.digest()
    return dict(old_accuracy=statistics.mean(a),new_accuracy=statistics.mean(b),
        joint_accuracy=statistics.mean(joint),conflict_joint=statistics.mean(conflict) if conflict else None,
        margin=statistics.mean(m),utility=statistics.mean(u),paired_equal=eqs/len(joint),
        fallback_rate=sum(x["uid"]==-1 for x in routes)/len(routes),activity=act,routes=routes,hash=h.hexdigest())


def experiment(seed,regime,mode,tape,tests,neg,labels):
    start=perf_counter_ns();orig=owner(seed,regime)
    s=TopologicalSession(orig,mode,LIFE,GROWTH,BLOCK)
    base=s.store.base
    start_image=dict(targets=base[0].tolist(),weights=base[1].tolist(),generations=base[2].tolist(),
                     signed=base[3].tolist(),importance=base[4].tolist(),sha256=image_digest(base))
    records=[];points=[evaluate(s,tests,labels,regime=="blind")]
    for i,e in enumerate(tape,1):
        q=s.train(e);records.append(q)
        if i%48==0:points.append(evaluate(s,tests,labels,regime=="blind"))
    negative=evaluate(s,neg,labels,True)
    assert orig.total_steps==orig.total_updates==0
    assert s.logical_steps==sum(len(e.prefix)+len(e.suffix.pulses) for e in tape)
    assert s.total_updates==sum(r["native"].scale>0 for r in records)
    for r in records:assert r["native"].proposed_mass<=s.native.router.policy.budget*(1+1e-10)
    if mode=="context_weights":assert s.edits==0
    if mode!="global_growth":
        assert all(r["structure"] is None for r in records if r["uid"]==-1)
    if regime!="shared":assert s.births==0
    s.budget.check()
    if mode=="topology_dense":
        assert s.verified_proofs==s.proofs and s.proof_audit_ticks==s.nominal_ticks-s.probe_ticks
    final=points[-1]
    counts=Counter(r["structure"]["reason"] for r in records if r["structure"] and r["structure"]["kind"]=="validate")
    transfers=Counter(x.kind for r in records for x in r["transfers"])
    return dict(seed=seed,regime=regime,mode=mode,base=start_image,records=records,points=points,negative=negative,
        metrics=dict(old_accuracy=final["old_accuracy"],new_accuracy=final["new_accuracy"],
            joint_accuracy=final["joint_accuracy"],conflict_joint=final["conflict_joint"],
            before_switch_old=points[2]["old_accuracy"],margin=final["margin"],utility=final["utility"],
            curve=statistics.mean(x["joint_accuracy"] for x in points[1:]),fallback=final["fallback_rate"]),
        costs=dict(logical_ticks=s.logical_steps,prefix_ticks=s.prefix_ticks,suffix_ticks=s.suffix_ticks,
            native_updates=s.total_updates,probe_ticks=s.probe_ticks,nominal_ticks=s.nominal_ticks,proofs=s.proofs,
            verified_proofs=s.verified_proofs,proof_audit_ticks=s.proof_audit_ticks,
            edits=s.edits,births=s.births,replacements=s.replacements,donor_edits=s.donor_edits,
            tokens=s.budget.tokens,earned=s.budget.earned,clipped=s.budget.clipped,
            final_store_bytes=s.store.retained_bytes,peak_store_bytes=max(r["retained_bytes"] for r in records),
            final_numeric_bytes=s.store.numeric_bytes,final_index_bytes=s.store.index_bytes,
            final_shared_rows=s.store.shared_rows,base_bytes=s.store.base_bytes,switches=s.switches,
            atom_bytes=s.contexts.retained_bytes,teacher_bytes=s.contexts.ledger.signature_bytes,
            working_router_bytes=s.native.router.retained_bytes,controller_ns=s.controller_ns,
            probe_ns=s.probe_ns,store_ns=s.store_ns,train_ns=s.train_ns,elapsed_ns=perf_counter_ns()-start),
        reasons=dict(counts),transfers=dict(transfers))


def parity(a,b):
    # Sparse/shared row pool vs independent dense images: exact forwarding,
    # learning, lifecycle, graph/storage round-trip and growth decisions.
    assert a["mode"]=="topology_sparse" and b["mode"]=="topology_dense"
    for r,s in zip(a["records"],b["records"]):
        for key in ("decision","transfers","uid","feature","cue_key","pre","activity","structure","before_sha256",
                    "after_sha256","store_sha256","tokens","active","archived"):
            assert r[key]==s[key],(a["regime"],a["seed"],r["episode_id"],key)
        for key in ("scale","proposed_mass","actual_l1","actual_l2","recurrent_l1","opposed_mass"):
            assert getattr(r["native"],key)==getattr(s["native"],key)
    for r,s in zip(a["points"],b["points"]):assert r["hash"]==s["hash"] and r["routes"]==s["routes"]
    assert a["negative"]["hash"]==b["negative"]["hash"]
    return dict(episodes=len(a["records"]),eval_hashes=len(a["points"])+1,
                structural_rounds=sum(r["structure"] is not None for r in a["records"]))


def summarize(rows):
    out={}
    for reg in REGIMES:
        bas=[r for r in rows if r["regime"]==reg and r["mode"]=="global_growth"]
        if not bas:continue
        out[reg]={}
        for mode in MODES:
            rs=[r for r in rows if r["regime"]==reg and r["mode"]==mode]
            met={}
            for k in rs[0]["metrics"]:
                v=[r["metrics"][k] for r in rs]
                if v[0] is None:continue
                d=[x-r["metrics"][k] for x,r in zip(v,bas)]
                met[k]=dict(mean=statistics.mean(v),paired_mean=statistics.mean(d),min=min(d),max=max(d),
                        positive=sum(x>0 for x in d),negative=sum(x<0 for x in d))
            out[reg][mode]=dict(metrics=met,costs={k:statistics.mean(r["costs"][k] for r in rs) for k in rs[0]["costs"]},
                reasons=dict(Counter(x["structure"]["reason"] for r in rs for x in r["records"]
                                    if x["structure"] and x["structure"]["kind"]=="validate")))
    return out


if __name__=="__main__":
    torch.set_num_threads(1);torch.manual_seed(0)
    smoke="--smoke" in sys.argv
    rows=[];fixtures=[];pairs=[]
    for reg in REGIMES[:1] if smoke else REGIMES:
        for seed in SEEDS[:1] if smoke else SEEDS:
            tape,tests,neg,labels,observer=fixture(seed,reg)
            f=dict(seed=seed,regime=reg,train=[asdict(x) for x in tape],tests=[asdict(x) for x in tests],
                   negative=[asdict(x) for x in neg],observer_labels=labels,observer=observer)
            f["sha256"]=hashlib.sha256(json.dumps(f,sort_keys=True).encode()).hexdigest();fixtures.append(f)
            rs=[experiment(seed,reg,m,tape,tests,neg,labels) for m in MODES]
            pairs.append(dict(seed=seed,regime=reg,**parity(rs[2],rs[3])));rows.extend(rs)
    print(json.dumps(dict(protocol="wave52-contextual-topological-engrams-v1",smoke=smoke,
        native_source=NATIVE_SOURCE_SHA256,torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),
        life_policy=asdict(LIFE),growth_policy=asdict(GROWTH),block=BLOCK,seeds=SEEDS,modes=MODES,
        fixtures=fixtures,rows=rows,parity=pairs,summary=summarize(rows)),
        default=lambda x:asdict(x) if is_dataclass(x) else TypeError(type(x)),indent=2,allow_nan=False))
