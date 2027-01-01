"""Recompute exact physical receipts, fit/calibration and held predictions.
Strict same-environment evaluation; native source authenticity/receiver
projection and operation ordering require the actual CI campaign.
"""
import argparse,json,hashlib,sys,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.multidimensional_knowledge.hmt12_graded_resonance.verify_receipt import plan
from experiments.multidimensional_knowledge.hmt13_adaptive_resonance.verify_receipt import arm,observation,require,_metric_equal,_check_evaluation
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import core as c
from experiments.multidimensional_knowledge.hmt14_predictive_horizon.contracts import _validate_baseline,verify_physical
from experiments.multidimensional_knowledge.hmt14_predictive_horizon.audit import SEEDS,OFFSETS,TARGET


def source(raw):
    x=dict(raw);x["form"]=tuple(x["form"]);return c.Snapshot(**x)


def stored_ticket(raw):
    q=dict(raw);k=q.pop("calendar");q["calendar"]=c.Calendar(tuple(k["early"]),tuple(k["aligned"]),k["confidence"])
    q["probabilities"]=c.h._array(q["probabilities"],(c.H,3))
    return c.Forecast(**q)


def _derived_metrics_equal(a,b,portable,path=()):
    if type(a) is not type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(_derived_metrics_equal(a[k],b[k],portable,path+(k,)) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(_derived_metrics_equal(x,y,portable,path+(str(i),)) for i,(x,y) in enumerate(zip(a,b)))
    # Cancellation in a ratio of two near-zero log-odd components can amplify
    # last-bit libm differences. Only these factor diagnostics get the wider
    # absolute tolerance; all physical fields and status/hash comparisons stay exact.
    if portable and isinstance(a,float) and ("early_factor" in path or "aligned_factor" in path) and ("relative_residual" in path or "directional_share" in path):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=1e-12,abs_tol=2e-12)
    return _metric_equal(a,b,portable)


def _check_physical_evaluation(o,ev,original,target,portable):
    if not portable:return _check_evaluation(o,ev,original,target,False)
    stored=dict(original);claimed=stored.pop("evidence_sha")
    computed=c.t._json_data(ev);actual=computed.pop("evidence_sha")
    args=(o.identity,target,stored["integrity"])
    if o.schedule.status=="ready":args+=(stored["contrasts"],stored["coherence"],stored["status"])
    require(claimed==c.h._digest(*args),"stored evidence digest mismatch")
    require(_derived_metrics_equal(computed,stored,True),"derived physical metric mismatch")
    return claimed,actual==claimed


def verify(d,*,portable=False):
    require(d["origin"]=="native" and d["target"]==TARGET and d["qualified_skills"]==0 and not d["production_enabled"],"scope mismatch")
    groups={(g["split"],g["seed"]):g for g in d["groups"]}
    require(set(groups)=={(k,v) for k,seeds in SEEDS.items() for v in seeds},"owner group mismatch")
    require(len({g["weight_sha"] for g in groups.values()})==len(groups),"weight collision")
    rows={}
    for key,g in groups.items():
        require(g["rollback"] and g["qualified_skills"]==0,"rollback or unexpected skill")
        for r in g["rows"]:
            require((r["form"][1]-r["form"][0])%8 in OFFSETS[key[0]],"source form split overlap")
            if r["preflight"]=="ready":rows[(key,r["tick"])]=r
    panels={k:[] for k in SEEDS};records=[];seen=set();count=0
    for raw in d["raw_records"]:
        k=(raw["split"],raw["seed"]);group=groups[k];e=raw["example"];b=raw["boundary"];p=plan(raw["plan"]);src=source(e["source"])
        r=rows[(k,src.tick)];key=(k,src.tick);require(key not in seen,"duplicate source");seen.add(key)
        boundary=SimpleNamespace(initial=SimpleNamespace(cue=np.array(b["initial"]["cue"],dtype=np.float64)),
            post=SimpleNamespace(tick=b["post"]["tick"]),frame=c.h.EventFrame(**b["frame"]),anchor=b["anchor"],
            vocabulary=tuple(b["vocabulary"]),eos=b["eos"])
        require(src.owner==group["owner"] and src.weight_sha==group["weight_sha"] and src.tick==boundary.post.tick
                and src.form==tuple(r["form"])==(b["previous"]["token"],b["initial"]["token"]) and src.plan_sha==p.identity,"unmatched source provenance")
        w=raw["connectome"];conn=c.m.Connectome(np.array(w["targets"],dtype=np.int64),np.array(w["weights"],dtype=np.float32));base=arm(raw["base"])
        _validate_baseline(conn,boundary,base)
        ex=c.Example(src,c.labels_from_arm(p,base),base.identity)
        require(c.t._json_data(ex)==e and ex.identity==r["example_sha"] and list(ex.labels)==r["labels"],"source label changed")
        panels[k[0]].append(ex);records.append((raw,r,ex,boundary,p,conn,base))
    require(seen==set(rows),"incomplete raw source records")
    model=c.fit(panels["fit"]);cal=c.calibrate(model,panels["calibration"])
    if "model_parameters" in d:
        require(_metric_equal(dict(prior=model.prior.tolist(),scale=model.scale.tolist()),d["model_parameters"],portable),"stored fit parameters mismatch")
    # We never waive the model/calibration digest, even for portable mode:
    # older receipts may not contain the individual coefficient arrays.
    require(model.identity==d["model_sha"] and cal.identity==d["calibration_sha"],"fit or calibration hash changed")
    require({k:len(v) for k,v in panels.items()}==d["split_counts"],"incomplete panel")
    checked=0;signed=0;issued=matched=admitted=admitted_matched=0;exact_tickets=exact_evals=0
    prior_issued=prior_matched=fixed_matched=oracle_ready=0;briers=[];prior_briers=[]
    for raw,r,ex,b,p,conn,base in records:
        if raw["split"]=="held":
            computed=c.forecast(model,cal,ex.source);v=stored_ticket(raw["ticket"])
            require(raw["ticket"]==r["ticket"] and v.identity==r["ticket_sha"],"stored ticket digest changed")
            require(_metric_equal(c.t._json_data(computed),raw["ticket"],portable),"prediction not derived from source-only fit")
            exact_tickets+=int(computed.identity==v.identity)
            observed=c.matched(v.calendar,ex.labels)
            require(observed==r["matched"],"calendar result changed")
            prior,_=c.probabilities(model,ex.source,prior_only=True);prior_calendar=c.choose(prior,v.threshold)
            fixed=c.Calendar(c.g.PULSES[0],c.g.PULSES[1],0.)
            ocal=c.m.rendezvous(base,p.plane.action.zone,p.threshold)
            require(c.t._json_data(prior_calendar)==r["prior_calendar"] and c.t._json_data(ocal)==r["oracle_calendar"]
                and c.matched(prior_calendar,ex.labels)==r["prior_match"] and c.matched(fixed,ex.labels)==r["fixed_match"],"comparison schedule changed")
            bri,pri=c.brier(computed.probabilities,ex.labels),c.brier(prior,ex.labels)
            require(_metric_equal(bri,r["brier"],portable) and _metric_equal(pri,r["prior_brier"],portable),"Brier comparison mismatch")
            prior_issued+=int(bool(prior_calendar.aligned));prior_matched+=int(r["prior_match"]);fixed_matched+=int(r["fixed_match"])
            oracle_ready+=int(ocal.status=="ready");briers.append(bri);prior_briers.append(pri)
            issued+=int(bool(v.calendar.aligned));matched+=int(observed);admitted+=int(v.admitted);admitted_matched+=int(v.admitted and observed)
            checked+=1
            if raw["observation"] is not None:
                o=observation(raw["observation"]);require(o.baseline.identity==base.identity and o.connectome.identity==conn.identity,"detached signed witness")
                integrity=verify_physical(b,p,ex.source,v,o);ev=c.m._evaluate(p,o,TARGET,integrity)
                require(raw["evaluation"]==r["evaluation"] and raw["credit"]==r["credit"],"stored result mismatch")
                original_sha,equal=_check_physical_evaluation(o,ev,raw["evaluation"],TARGET,portable);exact_evals+=int(equal)
                q=c.reserve_credit(o,ev,p,ex.source,v,target=TARGET)
                qv=c.t._json_data(q);actual=qv.pop("evidence_sha");stored=dict(raw["credit"]);claimed=stored.pop("evidence_sha")
                expected=c.h._digest(v.identity,o.identity,original_sha,TARGET,stored["status"],stored["max_reserve_loss"],stored["minimum_availability"],stored["protected_margin_gain"])
                require(claimed==expected and _metric_equal(qv,stored,portable) and (portable or actual==claimed),"physical credit mismatch")
                require(r["diagnostic_signed"] and r["work_ticks"]==o.physical_ticks,"signed work mismatch");count+=o.physical_ticks;signed+=1
            else:
                require(not r["diagnostic_signed"] and r["work_ticks"]==c.H,"unexpected held witness work");count+=c.H
        else:
            require(raw["ticket"] is None and raw["observation"] is None and r["work_ticks"]==c.H,"fit/calibration may only witness")
            count+=c.H
    require(count==sum(g["probe_ticks"] for g in groups.values()),"aggregate physical work mismatch")
    z=d["held_metrics"];require((checked,issued,matched,admitted,admitted_matched,signed)==(z["examples"],z["shadow_issued"],z["shadow_matched"],z["admitted"],z["admitted_matched"],z["signed"]),"held summary mismatch")
    require((prior_issued,prior_matched,fixed_matched,oracle_ready)==(z["prior_issued"],z["prior_matched"],z["fixed_matched"],z["oracle_ready"])
        and _metric_equal(float(np.mean(briers)),z["mean_brier"],portable) and _metric_equal(float(np.mean(prior_briers)),z["mean_prior_brier"],portable),
        "aggregate baseline comparison mismatch")
    return dict(verified_sources=len(records),verified_physical_frames=count,held_predictions=checked,signed=signed,strict=not portable,exact_tickets=exact_tickets,exact_derived_evaluations=exact_evals,
        limitation="Raw source/physical consistency and deterministic re-fit only; cannot establish independent owner construction or temporal operation sequence from file alone.")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("receipt",type=Path);p.add_argument("--portable",action="store_true");args=p.parse_args()
    buf=args.receipt.read_bytes();print(json.dumps(dict(receipt_sha256=hashlib.sha256(buf).hexdigest(),**verify(json.loads(buf),portable=args.portable)),indent=2))
