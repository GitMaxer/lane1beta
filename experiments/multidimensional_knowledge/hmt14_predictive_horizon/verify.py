"""Recompute exact physical receipts, fit/calibration and held predictions.
Strict same-environment evaluation; native source authenticity/receiver
projection and operation ordering require the actual CI campaign.
"""
import argparse,json,hashlib,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.multidimensional_knowledge.hmt12_graded_resonance.verify_receipt import plan
from experiments.multidimensional_knowledge.hmt13_adaptive_resonance.verify_receipt import arm,observation,require
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import core as c
from experiments.multidimensional_knowledge.hmt14_predictive_horizon.contracts import _validate_baseline,verify_physical
from experiments.multidimensional_knowledge.hmt14_predictive_horizon.audit import SEEDS,OFFSETS,TARGET


def source(raw):
    x=dict(raw);x["form"]=tuple(x["form"]);return c.Snapshot(**x)


def verify(d):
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
    require(model.identity==d["model_sha"] and cal.identity==d["calibration_sha"],"fit or calibration hash changed")
    require({k:len(v) for k,v in panels.items()}==d["split_counts"],"incomplete panel")
    checked=0;signed=0;issued=matched=admitted=admitted_matched=0
    for raw,r,ex,b,p,conn,base in records:
        if raw["split"]=="held":
            v=c.forecast(model,cal,ex.source)
            require(c.t._json_data(v)==raw["ticket"]==r["ticket"] and v.identity==r["ticket_sha"],"prediction not derived from source-only fit")
            observed=c.matched(v.calendar,ex.labels)
            require(observed==r["matched"],"calendar result changed")
            issued+=int(bool(v.calendar.aligned));matched+=int(observed);admitted+=int(v.admitted);admitted_matched+=int(v.admitted and observed)
            checked+=1
            if raw["observation"] is not None:
                o=observation(raw["observation"]);require(o.baseline.identity==base.identity and o.connectome.identity==conn.identity,"detached signed witness")
                integrity=verify_physical(b,p,ex.source,v,o);ev=c.m._evaluate(p,o,TARGET,integrity)
                q=c.reserve_credit(o,ev,p,ex.source,v,target=TARGET)
                require(c.t._json_data(ev)==raw["evaluation"]==r["evaluation"] and c.t._json_data(q)==raw["credit"]==r["credit"],"physical evaluation/credit mismatch")
                require(r["diagnostic_signed"] and r["work_ticks"]==o.physical_ticks,"signed work mismatch");count+=o.physical_ticks;signed+=1
            else:
                require(not r["diagnostic_signed"] and r["work_ticks"]==c.H,"unexpected held witness work");count+=c.H
        else:
            require(raw["ticket"] is None and raw["observation"] is None and r["work_ticks"]==c.H,"fit/calibration may only witness")
            count+=c.H
    require(count==sum(g["probe_ticks"] for g in groups.values()),"aggregate physical work mismatch")
    z=d["held_metrics"];require((checked,issued,matched,admitted,admitted_matched,signed)==(z["examples"],z["shadow_issued"],z["shadow_matched"],z["admitted"],z["admitted_matched"],z["signed"]),"held summary mismatch")
    return dict(verified_sources=len(records),verified_physical_frames=count,held_predictions=checked,signed=signed,strict=True,
        limitation="Raw source/physical consistency and deterministic re-fit only; cannot establish independent owner construction or temporal operation sequence from file alone.")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("receipt",type=Path);args=p.parse_args()
    buf=args.receipt.read_bytes();print(json.dumps(dict(receipt_sha256=hashlib.sha256(buf).hexdigest(),**verify(json.loads(buf))),indent=2))
