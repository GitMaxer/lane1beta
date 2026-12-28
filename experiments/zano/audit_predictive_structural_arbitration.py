"""Wave55 prospective five-arm ablation: exact shadow parity, predictive
rank only, predictive rank+early gate. Fresh seeds, matched physical tapes
including nonstationary opportunity/chemistry/tempo; no future leakage.
"""
from collections import Counter
from dataclasses import asdict,is_dataclass,replace
import hashlib,json,platform,statistics,sys,math
from pathlib import Path
from time import perf_counter_ns

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from audit_adaptive_connectome_consolidation import (owner,fixture as fixture53,trial,evaluate,
                                                     LIFE,GROWTH,PHASE,EPISODES,BLOCK,FAST,FAST_MAX)
from native_plasticity_credit import NATIVE_SOURCE_SHA256
from native_evidence_adaptive_plasticity import EvidenceSession
from native_predictive_structural_arbitration import PredictionSession
from predictive_structural_arbitration import ArbitrationPolicy
from audit_evidence_adaptive_plasticity import fixture as fixture54
from evidence_adaptive_plasticity import EvidencePolicy
from contextual_topological_engrams import image_digest

SEEDS=(5501,5503,5519,5521)
REGIMES=("reuse","partial","conflict","rare","shift","blind")
MODES=("coverage","shadow","consensus_coverage","predictive_rank","predictive_full")
POINTS=(0,96,192,200,208,224,240,288)
COVERAGE=EvidencePolicy(4,16)
ARBITRATION=ArbitrationPolicy()


def fixture(seed,reg):
    tape,tests,neg,teachers,observer=fixture54(seed,"reuse" if reg=="shift" else reg)
    if reg=="shift":
        # Joint opportunity/tempo/chemical state changes after admission.
        # Balanced held-out trials; no regime indicator passed to controller.
        rng=np.random.default_rng(seed+550_013);i=2*PHASE
        for block in range(PHASE//8):
            low=(block//3)%2==1
            cues=[3,3,3,3,2,2,1,0] if low else [0,0,0,0,1,1,2,3]
            for cue in map(int,rng.permutation(cues)):
                t=trial(rng,i,2,cue,teachers[2][cue],"reuse")
                ep=t.suffix
                if low:ep=replace(ep,energy=.55,ado=.12,pulses=ep.pulses+((),(),()))
                else:ep=replace(ep,energy=.95,ado=.015)
                tape[i]=replace(t,suffix=ep);observer[i]=dict(context=2,cue=cue);i+=1
    return tape,tests,neg,teachers,observer


def forecast_metrics(records,tape):
    # Prequential state error for prior predictions on each admitted episode;
    # candidate probabilities scored only on terminal, fully observed event.
    state=[r["state_prediction"] for r in records if r.get("state_prediction")]
    v=[r["structure"] for r in records if r["structure"] and r["structure"]["kind"]=="validate"
       and r["structure"].get("prediction") and r["structure"].get("coverage")]
    out=dict(state_count=len(state),candidate_count=len(v))
    for k,target in (("minted","actual_minted"),("suffix_ticks","actual_ticks")):
        for mode in ("local","global_prior"):
            out[k+"_"+mode+"_abs"]=math.fsum(abs(getattr(x[mode],k)-x[target]) for x in state)
    for k in ("p_next","p8","p_maximum"):
        def event(r):
            c=r["coverage"]
            if k=="p_next":return int(c["samples"][0].opportunity)
            if k=="p8":return int(c["status"]=="covered" and len(r["ids"])<=8)
            return int(c["status"]=="covered")
        out[k+"_brier_sum"]=math.fsum((getattr(r["prediction"],k)-event(r))**2 for r in v)
        # Fixed Beta(1,3) prior, same event horizon, not fitted on fresh cases.
        from predictive_structural_arbitration import tail_probability
        base=.25 if k=="p_next" else tail_probability(1,3,8 if k=="p8" else COVERAGE.maximum,GROWTH.min_positive)
        out[k+"_prior_brier_sum"]=math.fsum((base-event(r))**2 for r in v)
    lengths={e.suffix.episode_id:len(e.suffix.pulses) for e in tape}
    out["span_abs"]=math.fsum(abs(r["prediction"].expected_span-len(r["ids"])) for r in v)
    out["nominal_ticks_abs"]=math.fsum(abs(r["prediction"].nominal_ticks-2*sum(lengths[i] for i in r["ids"])) for r in v)
    out["covered_count"]=sum(r["coverage"]["status"]=="covered" for r in v)
    return out


def experiment(seed,reg,mode,tape,tests,neg):
    start=perf_counter_ns();orig=owner(seed)
    s=(PredictionSession(orig,mode,LIFE,GROWTH,BLOCK,FAST,FAST_MAX,COVERAGE,ARBITRATION)
       if mode in PredictionSession.MODES55 else EvidenceSession(orig,mode,LIFE,GROWTH,BLOCK,FAST,FAST_MAX,COVERAGE))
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
    s.budget.check();s.store.portable_groups()
    final=points[288];donor_before=statistics.mean(points[192][k] for k in ("donor0_accuracy","donor1_accuracy"))
    donor_after=statistics.mean(final[k] for k in ("donor0_accuracy","donor1_accuracy"))
    vs=[r["structure"] for r in records if r["structure"] and r["structure"]["kind"]=="validate"]
    fast=[v for v in vs if v.get("accelerated")]
    covers=[v for v in vs if v.get("coverage")]
    recipient_rec=records[2*PHASE:]
    recipient_cost=sum(x["structure"]["actual_ticks"] for x in recipient_rec if x["structure"] and x["structure"]["kind"]=="validate")
    recipient_fast_edits=sum(bool(x["structure"].get("verdict") and x["structure"]["verdict"].accepted)
                            for x in recipient_rec if x["structure"] and x["structure"].get("accelerated"))
    for v in covers:
        c=v["coverage"];assert len(c["samples"])==v["validation_span"]==len(v["ids"])
        assert tuple(x.episode_id for x in c["samples"])==v["ids"]
        assert c["hits"]==sum(x.opportunity for x in c["samples"])
        if v["reason"]=="coverage_timeout":assert v["actual_ticks"]==0 and v["verdict"] is None
        elif v["verdict"] is not None:
            assert c["status"]=="covered" and c["hits"]>=GROWTH.min_positive and len(v["certificates"])==len(v["ids"])
    return dict(seed=seed,regime=reg,mode=mode,base=start_image,records=records,points=points,negative=negative,forecasts=forecast_metrics(records,tape),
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
            fast_probe_ticks=sum(v["actual_ticks"] for v in fast),
            coverage_resolved=s.coverage_resolved,coverage_timeouts=s.coverage_timeouts,coverage_hits=s.coverage_hits,
            coverage_accepted=sum(bool(v["verdict"] and v["verdict"].accepted) for v in covers),
            validation_episodes=sum(len(v["ids"]) for v in vs),
            direct_contact_reads=getattr(s.store,"contact_reads",0),
            tokens=s.budget.tokens,earned=s.budget.earned,clipped=s.budget.clipped,
            final_motifs=len(records[-1]["motifs"]),final_consensus_bytes=records[-1]["consensus_bytes"],
            final_portable_store_bytes=records[-1]["portable_store_bytes"],
            peak_portable_store_bytes=max(r["portable_store_bytes"] for r in records),
            final_numeric_bytes=records[-1]["numeric_bytes"],final_index_bytes=records[-1]["index_bytes"],
            shared_structure_refs=records[-1]["shared_structure_refs"],
            shared_component_bytes=records[-1]["shared_component_bytes"],base_bytes=s.store.base_bytes,
            atom_bytes=s.contexts.retained_bytes,teacher_bytes=s.contexts.ledger.signature_bytes,
            working_router_bytes=s.native.router.retained_bytes,controller_ns=s.controller_ns,consensus_ns=s.consensus_ns,
            prediction_ns=getattr(s,"prediction_ns",0),early_deferrals=getattr(s,"early_deferrals",0),
            rank_changes=getattr(s,"rank_changes",0),fair_turns=getattr(s,"fair_turns",0),
            final_prediction_bytes=getattr(s,"predictive_bytes",0),peak_prediction_bytes=max(r.get("prediction_bytes",0) for r in records),
            probe_ns=s.probe_ns,store_ns=s.store_ns,train_ns=s.train_ns,elapsed_ns=perf_counter_ns()-start),
        reasons=dict(Counter(v["reason"] for v in vs)))


def parity(a,b):
    assert a["mode"]=="coverage" and b["mode"]=="shadow"
    for r,s in zip(a["records"],b["records"]):
        for k in ("decision","transfers","uid","feature","cue_key","pre","activity","witness","motifs",
                  "before_sha256","after_sha256","store_sha256","tokens","active","archived","portable_store_bytes"):
            assert r[k]==s[k],(a["regime"],a["seed"],r["episode_id"],k)
        assert r["structure"]==({k:v for k,v in s["structure"].items() if k!="prediction"} if s["structure"] else None)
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
        bas=[r for r in rows if r["regime"]==reg and r["mode"]=="coverage"]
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
        for seed in SEEDS[:1] if smoke or reg=="blind" else SEEDS:
            tape,tests,neg,labels,observer=fixture(seed,reg)
            f=dict(seed=seed,regime=reg,train=[asdict(x) for x in tape],tests=[asdict(x) for x in tests],
                   negative=[asdict(x) for x in neg],observer_labels=labels,observer=observer)
            f["sha256"]=hashlib.sha256(json.dumps(f,sort_keys=True).encode()).hexdigest();fixtures.append(f)
            rs=[experiment(seed,reg,m,tape,tests,neg) for m in MODES]
            pairs.append(dict(seed=seed,regime=reg,**parity(rs[0],rs[1])));rows.extend(rs)
            print(f"completed {reg} {seed}: {len(rows)} runs",file=sys.stderr,flush=True)
    print(json.dumps(dict(protocol="wave55-predictive-structural-arbitration-v1",smoke=smoke,
        native_source=NATIVE_SOURCE_SHA256,torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),
        life_policy=asdict(LIFE),growth_policy=asdict(GROWTH),coverage_policy=asdict(COVERAGE),arbitration_policy=asdict(ARBITRATION),block=BLOCK,fast=FAST,fast_max=FAST_MAX,
        phase=PHASE,points=POINTS,seeds=SEEDS,modes=MODES,
        fixtures=fixtures,rows=rows,parity=pairs,summary=summarize(rows)),
        default=lambda x:asdict(x) if is_dataclass(x) else TypeError(type(x)),indent=2,allow_nan=False))
