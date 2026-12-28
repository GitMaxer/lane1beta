"""Wave53 prospective native cohort audit on fresh seeds.
Three independently recognized recurrent contexts; two established donors,
then a previously unseen recipient. No observer labels enter the session.
All arms share the same actual physical tape, growth budget, native learn
contract. Short-window control distinguishes generic faster scheduling
from specifically consolidated contact evidence.
"""
from collections import Counter
from dataclasses import asdict,is_dataclass,replace
import hashlib,json,platform,statistics,sys
from pathlib import Path
from time import perf_counter_ns

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from native_plasticity_credit import NATIVE_SOURCE_SHA256
from recurrent_neurogenesis import GrowthPolicy
from native_recurrent_neurogenesis import Episode
from self_organizing_context import LifePolicy
from native_contextual_topological_engrams import Trial
from contextual_topological_engrams import image_digest
from native_adaptive_connectome_consolidation import ConsolidationSession

N,Z,K=24,2,4
CUES=tuple(range(4));CLASSES=tuple(range(16,22))
SEEDS=(5303,5309,5311,5323,5333,5347)
REGIMES=("reuse","partial","conflict","ordered","blind")
MODES=ConsolidationSession.MODES53
LIFE=LifePolicy(slots=3);GROWTH=replace(GrowthPolicy(),max_edits=24,max_probe_ticks=3500)
BLOCK=8;FAST=4;FAST_MAX=3
PHASE=96;EPISODES=3*PHASE
POINTS=(0,48,96,144,192,200,208,224,240,288)


def owner(seed):
    o=CorticalSynapticMesh(Z,N,seed=seed,connections_per_source=K,
                         learning_rate=.035,base_retention=.82)
    o.zone_targets.copy_(torch.arange(N).view(1,N,1).expand(Z,N,K))
    # One real vacant slot each recurrent row, random remaining targets.
    o.recurrent_connection_weights[:,0]=0
    o.recurrent_connection_weights[:,1:]=1/(K-1)
    return o


def prefix(ctx,gap,amp,reg):
    if reg=="blind":p=((),)
    elif reg=="ordered":
        order=((13,14,12),(14,12,13),(12,13,14))[ctx]
        p=tuple(((1,s,amp*a),) for s,a in zip(order,(.34,.34,1.)))
    else:p=(((1,12+ctx,amp),),)
    return p+((),)*gap


def credit(target):
    c=np.zeros(N,np.float32);c[list(CLASSES)]=np.float32(-1/(len(CLASSES)-1));c[target]=1
    return tuple(map(float,c))


def trial(rng,i,ctx,cue,target,reg,heldout=False):
    amp=float(rng.uniform(1.05,1.8) if heldout else rng.uniform(1.25,1.65))
    ma=float(rng.uniform(.75,1.25) if heldout else rng.uniform(.9,1.1))
    gap=int(rng.integers(2,5));delay=int(rng.integers(2,5))
    p=[((0,cue,amp),)]
    for j in range(delay):
        y=((1,int(rng.integers(8,12)),float(rng.uniform(.12,.32))),) if j==0 and rng.random()<.5 else ()
        p.append(y)
    e=Episode(i,tuple(p),float(rng.uniform(.88,.98)),.015,float(rng.uniform(.25,.75)),
              float(rng.uniform(.75,1.25)),credit(target))
    return Trial(prefix(ctx,gap,ma,reg),e)


def fixture(seed,reg):
    rng=np.random.default_rng(seed);labels=tuple(map(int,rng.permutation(CLASSES)))
    a=labels[:4];b=a # independent donors, same cue associations, different observed contexts
    if reg in ("reuse","ordered"):c=a
    elif reg=="partial":c=a[:2]+labels[4:6]
    else:c=(a[1],a[2],a[3],a[0])
    teachers=(a,b,c);tape=[];observer=[]
    for ctx in range(3):
        for _ in range(PHASE//len(CUES)):
            for cue in map(int,rng.permutation(CUES)):
                i=len(tape);tape.append(trial(rng,i,ctx,cue,teachers[ctx][cue],reg))
                observer.append(dict(context=ctx,cue=cue))
    evalrng=np.random.default_rng(seed+530_000);tests=[];neg=[]
    for rep in range(3):
        for cue in CUES:
            x=trial(evalrng,10000+len(tests),0,cue,a[cue],reg,True)
            gap=len(x.prefix)-(3 if reg=="ordered" else 1)
            for ctx in range(3):
                e=replace(x.suffix,episode_id=x.suffix.episode_id+ctx,credit=credit(teachers[ctx][cue]))
                if reg=="ordered":
                    order=((13,14,12),(14,12,13),(12,13,14))[ctx]
                    pre=tuple(((1,j,x.prefix[i][0][2]),) for i,j in enumerate(order))+((),)*gap
                else:
                    amp=x.prefix[0][0][2] if x.prefix[0] else 1.
                    pre=prefix(ctx,gap,amp,reg)
                tests.append(Trial(pre,e));neg.append(Trial(prefix(ctx,gap,1.,"blind"),e))
    return tape,tests,neg,teachers,observer


def evaluate(s,tests,blind=False):
    acts=[];routes=[];margins=[];utils=[];acc=[[],[],[]];joint=[];conflict=[];equal=0
    h=hashlib.sha256();before=s.contexts.digest()
    for i,x in enumerate(tests):
        y,u,d,uid=s.evaluate(x);h.update(y.tobytes());acts.append(tuple(map(float,y)))
        k=int(np.argmax(x.suffix.credit))-CLASSES[0];z=y[list(CLASSES)]
        m=float(z[k]-np.max(np.delete(z,k)));margins.append(m);utils.append(u)
        acc[i%3].append(bool(m>0));routes.append(dict(uid=uid,bank=d.bank,reason=d.reason))
        if i%3==2:
            j=all(v[-1] for v in acc);joint.append(j)
            same_class=np.argmax(tests[i-2].suffix.credit)==np.argmax(x.suffix.credit)
            if not same_class:conflict.append(j)
            same_act=all(np.array_equal(np.asarray(acts[i-k],np.float32).view(np.uint32),y.view(np.uint32)) for k in (1,2))
            equal+=int(same_act)
            if blind:
                assert same_act
                if not same_class:assert not j
    assert before==s.contexts.digest()
    return dict(donor0_accuracy=statistics.mean(acc[0]),donor1_accuracy=statistics.mean(acc[1]),
        recipient_accuracy=statistics.mean(acc[2]),joint_accuracy=statistics.mean(joint),
        conflict_joint=statistics.mean(conflict) if conflict else None,
        margin=statistics.mean(margins),utility=statistics.mean(utils),triple_equal=equal/len(joint),
        fallback_rate=sum(x["uid"]==-1 for x in routes)/len(routes),activity=acts,routes=routes,hash=h.hexdigest())


def experiment(seed,reg,mode,tape,tests,neg):
    start=perf_counter_ns();orig=owner(seed);s=ConsolidationSession(orig,mode,LIFE,GROWTH,BLOCK,FAST,FAST_MAX)
    base=s.store.base
    start_image=dict(targets=base[0].tolist(),weights=base[1].tolist(),generations=base[2].tolist(),
                     signed=base[3].tolist(),importance=base[4].tolist(),sha256=image_digest(base))
    records=[];points={0:evaluate(s,tests,reg=="blind")}
    for i,e in enumerate(tape,1):
        q=s.train(e);records.append(q)
        if i in POINTS:points[i]=evaluate(s,tests,reg=="blind")
    negative=evaluate(s,neg,True)
    assert orig.total_steps==orig.total_updates==0
    assert s.logical_steps==sum(len(e.prefix)+len(e.suffix.pulses) for e in tape)
    assert s.total_updates==sum(r["native"].scale>0 for r in records)
    for r in records:
        assert r["native"].proposed_mass<=s.native.router.policy.budget*(1+1e-10)
        if r["uid"]==-1:assert r["structure"] is None
    if reg=="blind":assert s.edits==0 and s.fast_nominations==0
    s.budget.check()
    if hasattr(s.store,"portable_groups"):s.store.portable_groups()
    final=points[288];donor_before=statistics.mean(points[192][k] for k in ("donor0_accuracy","donor1_accuracy"))
    donor_after=statistics.mean(final[k] for k in ("donor0_accuracy","donor1_accuracy"))
    cnt=Counter(r["structure"]["reason"] for r in records if r["structure"] and r["structure"]["kind"]=="validate")
    fast_rec=[r for r in records if r["structure"] and r["structure"].get("accelerated")]
    recipient_rec=records[2*PHASE:]
    recipient_cost=sum(x["structure"]["actual_ticks"] for x in recipient_rec if x["structure"] and x["structure"]["kind"]=="validate")
    recipient_fast_edits=sum(bool(x["structure"].get("verdict") and x["structure"]["verdict"].accepted)
                            for x in recipient_rec if x["structure"] and x["structure"].get("accelerated"))
    return dict(seed=seed,regime=reg,mode=mode,base=start_image,records=records,points=points,negative=negative,
        metrics=dict(donor_accuracy_before=donor_before,donor_accuracy_after=donor_after,
            donor_change=donor_after-donor_before,recipient_accuracy=final["recipient_accuracy"],
            joint_accuracy=final["joint_accuracy"],conflict_joint=final["conflict_joint"],
            recipient_8=points[200]["recipient_accuracy"],recipient_16=points[208]["recipient_accuracy"],
            recipient_32=points[224]["recipient_accuracy"],recipient_48=points[240]["recipient_accuracy"],
            recipient_curve=statistics.mean(points[i]["recipient_accuracy"] for i in (200,208,224,240,288)),
            margin=final["margin"],utility=final["utility"],fallback=final["fallback_rate"]),
        costs=dict(logical_ticks=s.logical_steps,prefix_ticks=s.prefix_ticks,suffix_ticks=s.suffix_ticks,
            native_updates=s.total_updates,probe_ticks=s.probe_ticks,nominal_ticks=s.nominal_ticks,proofs=s.proofs,
            recipient_probe_ticks=recipient_cost,edits=s.edits,births=s.births,replacements=s.replacements,donor_edits=s.donor_edits,
            fast_nominations=s.fast_nominations,fast_validations=s.fast_validations,fast_edits=s.fast_edits,
            recipient_fast_edits=recipient_fast_edits,fast_expired=s.fast_expired,
            fast_probe_ticks=sum(x["structure"].get("actual_ticks",0) for x in fast_rec),
            tokens=s.budget.tokens,earned=s.budget.earned,clipped=s.budget.clipped,
            final_motifs=len(records[-1]["motifs"]),peak_motifs=max(len(r["motifs"]) for r in records),
            final_consensus_bytes=records[-1]["consensus_bytes"],
            final_store_bytes=records[-1]["retained_bytes"],final_portable_store_bytes=records[-1]["portable_store_bytes"],
            peak_portable_store_bytes=max(r["portable_store_bytes"] for r in records),
            final_numeric_bytes=records[-1]["numeric_bytes"],final_index_bytes=records[-1]["index_bytes"],
            shared_structure_refs=records[-1]["shared_structure_refs"],
            shared_component_bytes=records[-1]["shared_component_bytes"],base_bytes=s.store.base_bytes,
            atom_bytes=s.contexts.retained_bytes,teacher_bytes=s.contexts.ledger.signature_bytes,
            working_router_bytes=s.native.router.retained_bytes,controller_ns=s.controller_ns,consensus_ns=s.consensus_ns,
            probe_ns=s.probe_ns,store_ns=s.store_ns,train_ns=s.train_ns,elapsed_ns=perf_counter_ns()-start),
        reasons=dict(cnt))


def parity(a,b):
    assert a["mode"]=="wave52" and b["mode"]=="factorized"
    for r,s in zip(a["records"],b["records"]):
        for k in ("decision","transfers","uid","feature","cue_key","pre","activity","structure","witness","motifs",
                  "before_sha256","after_sha256","store_sha256","tokens","active","archived"):
            assert r[k]==s[k],(a["regime"],a["seed"],r["episode_id"],k)
        for k in ("scale","proposed_mass","actual_l1","actual_l2","recurrent_l1","opposed_mass"):
            assert getattr(r["native"],k)==getattr(s["native"],k)
    for r,s in zip(a["points"].values(),b["points"].values()):
        assert r["hash"]==s["hash"] and r["routes"]==s["routes"]
    assert a["negative"]["hash"]==b["negative"]["hash"]
    return dict(episodes=len(a["records"]),eval_hashes=len(a["points"])+1,
                structural_rounds=sum(r["structure"] is not None for r in a["records"]))


def summarize(rows):
    out={}
    for reg in REGIMES:
        bas=[r for r in rows if r["regime"]==reg and r["mode"]=="wave52"]
        if not bas:continue
        out[reg]={}
        for mode in MODES:
            rs=[r for r in rows if r["regime"]==reg and r["mode"]==mode];met={}
            for k in rs[0]["metrics"]:
                v=[r["metrics"][k] for r in rs]
                if v[0] is None:continue
                delta=[x-r["metrics"][k] for x,r in zip(v,bas)]
                met[k]=dict(mean=statistics.mean(v),paired_mean=statistics.mean(delta),
                            min=min(delta),max=max(delta),positive=sum(x>0 for x in delta),negative=sum(x<0 for x in delta))
            out[reg][mode]=dict(metrics=met,costs={k:statistics.mean(r["costs"][k] for r in rs) for k in rs[0]["costs"]},
                reasons=dict(sum((Counter(r["reasons"]) for r in rs),Counter())))
    return out


if __name__=="__main__":
    torch.set_num_threads(1);torch.manual_seed(0)
    smoke="--smoke" in sys.argv;rows=[];fixtures=[];pairs=[]
    for reg in REGIMES[:1] if smoke else REGIMES:
        for seed in SEEDS[:1] if smoke else SEEDS:
            tape,tests,neg,labels,observer=fixture(seed,reg)
            f=dict(seed=seed,regime=reg,train=[asdict(x) for x in tape],tests=[asdict(x) for x in tests],
                   negative=[asdict(x) for x in neg],observer_labels=labels,observer=observer)
            f["sha256"]=hashlib.sha256(json.dumps(f,sort_keys=True).encode()).hexdigest();fixtures.append(f)
            rs=[experiment(seed,reg,m,tape,tests,neg) for m in MODES]
            pairs.append(dict(seed=seed,regime=reg,**parity(rs[0],rs[1])));rows.extend(rs)
    print(json.dumps(dict(protocol="wave53-adaptive-connectome-consolidation-v1",smoke=smoke,
        native_source=NATIVE_SOURCE_SHA256,torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),
        life_policy=asdict(LIFE),growth_policy=asdict(GROWTH),block=BLOCK,fast=FAST,fast_max=FAST_MAX,
        phase=PHASE,points=POINTS,seeds=SEEDS,modes=MODES,
        fixtures=fixtures,rows=rows,parity=pairs,summary=summarize(rows)),
        default=lambda x:asdict(x) if is_dataclass(x) else TypeError(type(x)),indent=2,allow_nan=False))
