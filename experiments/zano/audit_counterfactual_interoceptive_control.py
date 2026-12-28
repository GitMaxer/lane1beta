"""Wave57 prospective six-arm test plus independently forced same-prefix
native forks. Future tape used only by audit, never by online adapter.
"""
from collections import Counter
from dataclasses import asdict,is_dataclass,replace
import hashlib,json,platform,statistics,sys,math
from pathlib import Path
from time import perf_counter_ns

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from audit_predictive_interoceptive_dynamics import (owner,fixture as fixture56,trial,evaluate,
    LIFE,GROWTH,PHASE,EPISODES,BLOCK,FAST,FAST_MAX,POINTS,COVERAGE,ARBITRATION,INTERO,
    forecast_metrics,intero_metrics)
from native_plasticity_credit import NATIVE_SOURCE_SHA256
from native_evidence_adaptive_plasticity import EvidenceSession
from native_predictive_structural_arbitration import PredictionSession
from native_predictive_interoceptive_dynamics import InteroceptiveSession
from native_counterfactual_interoceptive_control import ControlSession
from counterfactual_interoceptive_control import ControlPolicy
from contextual_topological_engrams import image_digest

SEEDS=(5701,5711,5737)
REGIMES=("reuse","conflict","rare","shift","decoupled","pressure","blind")
MODES=("coverage","predictive_full","renewal_early","control_shadow","control_nominal","control_robust")
CONTROL=ControlPolicy()

def encode(x):
    return json.dumps(x,default=lambda y:asdict(y) if is_dataclass(y) else TypeError(type(y)),sort_keys=True,allow_nan=False).encode()

def fixture(seed,reg):
    tape,tests,neg,teachers,observer=fixture56(seed,"reuse" if reg=="pressure" else reg)
    if reg=="pressure":
        # Coupled abrupt scarce-mint/high-work intervals, interspersed with
        # short high-availability intervals; no regime flag in adapter.
        for i in range(2*PHASE,3*PHASE):
            t=tape[i];ep=t.suffix;low=((i-2*PHASE)//16)%3!=2
            ep=replace(ep,energy=.42 if low else .95,ado=.18 if low else .015,
                       pulses=ep.pulses+((),(),(),()) if low else ep.pulses)
            tape[i]=replace(t,suffix=ep)
    return tape,tests,neg,teachers,observer

def realized(s,plan):
    # Score the actual first resolved action cycle. Actual work, not nominal,
    # full outcome only; not a new edit permission. Censored beyond horizon.
    if s is None or s["elapsed"]>plan["horizon"]:return None
    h=plan["horizon"];g=GROWTH
    return (s["accepted"]*(h-s["elapsed"]+1)/h
        -CONTROL.work_weight*s["actual_ticks"]/g.token_cap
        -CONTROL.reserve_weight*max(0.,CONTROL.reserve_fraction*g.token_cap-s["tokens"])/g.token_cap)

def control_metrics(records):
    out=Counter();decisions={}
    for q in records:
        d=q.get("control_decision");s=q.get("control_settlement")
        if d:
            decisions[d["cutoff"]]=d;out["decisions"]+=1;out["action_"+d["action"]]+=1
            out["changed"]+=(d["action"]=="early")!=bool(d["baseline"])
        if not s:continue
        d=decisions[s["cutoff"]];assert d["action"]==s["action"]
        p=s["forecast"];assert p==d["plan"][s["action"]]
        for group in ("all",s["action"])+(("same",) if s["same_candidate"] else ()):
            z=group+"_";out[z+"settled"]+=1
            if s["elapsed"]>d["plan"]["horizon"]:out[z+"beyond"]+=1;continue
            out[z+"scored"]+=1
            for key,actual in (("covered",s["covered"]),("funded",s["paid"]),("accepted",s["accepted"])):
                out[z+key+"_brier"]+=(p[key]-actual)**2
            for key,actual in (("span",s["elapsed"]),("work",s["actual_ticks"]),("terminal_tokens",s["tokens"])):
                out[z+key+"_abs"]+=abs(p[key]-actual)
            actual=realized(s,d["plan"])
            out[z+"score_abs"]+=abs(p["score"]-actual);out[z+"realized"]+=actual
            out[z+"predicted"]+=p["score"]
    return dict(out)

def experiment(seed,reg,mode,tape,tests,neg):
    start=perf_counter_ns();orig=owner(seed)
    s=(ControlSession(orig,mode,LIFE,GROWTH,BLOCK,FAST,FAST_MAX,COVERAGE,ARBITRATION,INTERO,CONTROL)
       if mode in ControlSession.MODES57 else (InteroceptiveSession(orig,mode,LIFE,GROWTH,BLOCK,FAST,FAST_MAX,COVERAGE,ARBITRATION,INTERO)
       if mode in InteroceptiveSession.MODES56 else (PredictionSession(orig,mode,LIFE,GROWTH,BLOCK,FAST,FAST_MAX,COVERAGE,ARBITRATION)
       if mode in PredictionSession.MODES55 else EvidenceSession(orig,mode,LIFE,GROWTH,BLOCK,FAST,FAST_MAX,COVERAGE))))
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
    if isinstance(s,ControlSession):
        assert s.control_decisions==s.control_settled+s.control_censored+len(s.open_controls)
        assert s.control_early==s.fast_nominations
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
    return dict(seed=seed,regime=reg,mode=mode,base=start_image,records=records,points=points,negative=negative,forecasts=forecast_metrics(records,tape),interoception=intero_metrics(records,tape),control=control_metrics(records),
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
            intero_ns=getattr(s,"intero_ns",0),intero_bytes=getattr(s,"intero_payload",0),
            peak_intero_bytes=max(r.get("intero_bytes",0) for r in records),
            early_deferrals56=getattr(s,"early_deferrals56",0),confidence_deferrals=getattr(s,"confidence_deferrals",0),regime_deferrals=getattr(s,"regime_deferrals",0),
            control_ns=getattr(s,"control_ns",0),control_bytes=getattr(s,"control_payload",0),
            peak_control_bytes=max(r.get("control_bytes",0) for r in records),
            control_decisions=getattr(s,"control_decisions",0),control_early=getattr(s,"control_early",0),
            control_changed=getattr(s,"control_changed",0),control_settled=getattr(s,"control_settled",0),
            control_censored=getattr(s,"control_censored",0),control_open=len(getattr(s,"open_controls",{})),
            probe_ns=s.probe_ns,store_ns=s.store_ns,train_ns=s.train_ns,elapsed_ns=perf_counter_ns()-start),
        reasons=dict(Counter(v["reason"] for v in vs)))


PHYSICAL=("decision","transfers","uid","feature","cue_key","pre","activity","witness","motifs",
          "before_sha256","after_sha256","store_sha256","tokens","active","archived","portable_store_bytes",
          "pending_coverage","structure","intero_state","intero_early","state_prediction")
def physical(q):
    z={k:q[k] for k in PHYSICAL}
    z["native"]={k:v for k,v in asdict(q["native"]).items() if k not in ("routing_ns","native_learn_ns")}
    return z

def parity(a,b):
    assert a["mode"]=="renewal_early" and b["mode"]=="control_shadow"
    for r,s in zip(a["records"],b["records"]):
        assert physical(r)==physical(s),(a["seed"],a["regime"],r["episode_id"])
    for r,s in zip(a["points"].values(),b["points"].values()):
        assert r["hash"]==s["hash"] and r["routes"]==s["routes"]
    assert a["negative"]["hash"]==b["negative"]["hash"]
    return dict(episodes=len(a["records"]),eval_hashes=len(a["points"])+1)

class ForkAuditSession(ControlSession):
    """External audit only: one forced alternative timing choice.
    All subsequent decisions run original Wave56 timing. Never trained on
    either branch outcome; no force entry point in online adapter.
    """
    def __init__(self,*args,cutoff,action,**kw):
        super().__init__(*args,**kw);self.cutoff=cutoff;self.action=action;self.forced=0
    def _choose(self,baseline,candidate,plan):
        if self.last_id==self.cutoff and candidate:
            self.forced+=1;return self.action=="early"
        return super()._choose(baseline,candidate,plan)

def fork_audit(base,tape,tests,neg):
    # First candidate-bearing choice, selected without looking at outcomes.
    decisions=[q["control_decision"] for q in base["records"] if q["control_decision"]]
    if not decisions:return dict(status="no_candidate",seed=base["seed"],regime=base["regime"])
    d=decisions[0];cut=d["cutoff"];alternative="wait" if d["action"]=="early" else "early"
    s=ForkAuditSession(owner(base["seed"]),"control_shadow",LIFE,GROWTH,BLOCK,FAST,FAST_MAX,
                       COVERAGE,ARBITRATION,INTERO,CONTROL,cutoff=cut,action=alternative)
    prefix=hashlib.sha256();tail=[];base_settle=None;alt_settle=None
    for e,r in zip(tape,base["records"]):
        q=s.train(e);i=q["episode_id"]
        if i<cut:
            for k in PHYSICAL+("control_decision","control_settlement","control_bytes"):
                assert q[k]==r[k],(base["seed"],base["regime"],i,k)
            assert physical(q)==physical(r)
            prefix.update(encode(physical(q)))
        else:
            tail.append(q)
            if i==cut:
                alt=q["control_decision"]
                assert alt and alt["action"]==alternative
                for k in ("nomination","local_rate","global_rate","rate_scope","plan","baseline","uid"):
                    assert alt[k]==d[k]
                for k in ("before_sha256","pre","activity","tokens","feature","decision"):
                    assert q[k]==r[k]
                assert physical(q)["native"]==physical(r)["native"]
            if r["control_settlement"] and r["control_settlement"]["cutoff"]==cut:base_settle=r["control_settlement"]
            if q["control_settlement"] and q["control_settlement"]["cutoff"]==cut:alt_settle=q["control_settlement"]
    assert s.forced==1;s.budget.check()
    final=evaluate(s,tests,base["regime"]=="blind");negative=evaluate(s,neg,True)
    by_action={d["action"]:base_settle,alternative:alt_settle}
    values={a:realized(x,d["plan"]) for a,x in by_action.items()}
    difference=(values["early"]-values["wait"] if None not in values.values() else None)
    return dict(status="paired" if difference is not None else "censored",seed=base["seed"],regime=base["regime"],
        cutoff=cut,uid=d["uid"],baseline_action=d["action"],alternative=alternative,plan=d["plan"],
        prefix_sha256=prefix.hexdigest(),prefix_episodes=cut,tail=tail,settlements=by_action,
        realized=values,realized_advantage=difference,final=final,negative=negative,
        base_final=base["points"][288],base_probe_ticks=base["costs"]["probe_ticks"],
        alternate_probe_ticks=s.probe_ticks,base_edits=base["costs"]["edits"],alternate_edits=s.edits)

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
            # Counter addition discards nonpositive intermediate totals.
            # Realized/predicted scores are signed, so retain every contribution.
            controls=Counter()
            for r in rs:controls.update(r["control"])
            out[reg][mode]=dict(metrics=met,costs={k:statistics.mean(r["costs"][k] for r in rs) for k in rs[0]["costs"]},
                control=dict(controls),
                reasons=dict(sum((Counter(r["reasons"]) for r in rs),Counter())))
    return out

if __name__=="__main__":
    torch.set_num_threads(1);torch.manual_seed(0)
    smoke="--smoke" in sys.argv;rows=[];fixtures=[];pairs=[];forks=[]
    for reg in REGIMES[:1] if smoke else REGIMES:
        for seed in SEEDS[:1] if smoke or reg=="blind" else SEEDS:
            tape,tests,neg,labels,observer=fixture(seed,reg)
            f=dict(seed=seed,regime=reg,train=[asdict(x) for x in tape],tests=[asdict(x) for x in tests],
                   negative=[asdict(x) for x in neg],observer_labels=labels,observer=observer)
            f["sha256"]=hashlib.sha256(json.dumps(f,sort_keys=True).encode()).hexdigest();fixtures.append(f)
            rs=[experiment(seed,reg,m,tape,tests,neg) for m in MODES]
            pairs.append(dict(seed=seed,regime=reg,**parity(rs[2],rs[3])));rows.extend(rs)
            forks.append(fork_audit(rs[3],tape,tests,neg))
            print(f"completed {reg} {seed}: {len(rows)} runs, fork {forks[-1]['status']}",file=sys.stderr,flush=True)
    print(json.dumps(dict(protocol="wave57-counterfactual-interoceptive-control-v1",smoke=smoke,
        native_source=NATIVE_SOURCE_SHA256,torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),
        life_policy=asdict(LIFE),growth_policy=asdict(GROWTH),coverage_policy=asdict(COVERAGE),
        arbitration_policy=asdict(ARBITRATION),interoception_policy=asdict(INTERO),control_policy=asdict(CONTROL),
        block=BLOCK,fast=FAST,fast_max=FAST_MAX,phase=PHASE,points=POINTS,seeds=SEEDS,modes=MODES,
        fixtures=fixtures,rows=rows,parity=pairs,forks=forks,summary=summarize(rows)),
        default=lambda x:asdict(x) if is_dataclass(x) else TypeError(type(x)),indent=2,allow_nan=False))
