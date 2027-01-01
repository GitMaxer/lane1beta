"""Offline raw-frame/metric requalification: no model rerun or source authentication."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.multidimensional_knowledge.hmt12_graded_resonance.verify_receipt import plan,pulse
from experiments.multidimensional_knowledge.hmt13_adaptive_resonance import core as c


def arm(raw):
    return c.Arm(pulse(raw["pulse"]),raw["connectome_sha"],
        tuple(c.FactorTick(v["frame_sha"],np.array(v["projected"],dtype=np.float32),np.array(v["ne_gain"],dtype=np.float32)) for v in raw["factors"]))


def observation(raw):
    w=raw["connectome"]
    conn=c.Connectome(np.array(w["targets"],dtype=np.int64),np.array(w["weights"],dtype=np.float32))
    cal=raw["schedule"]
    sched=c.Schedule(cal["status"],*(tuple(cal[k]) for k in ("local_events","early","aligned","baseline_chemistry_refusals")))
    phases=tuple(c.Phase(tuple(v["pulses"]),tuple(c.Signed(l["fraction"],arm(l["plus"]),arm(l["minus"])) for l in v["levels"])) for v in raw["phases"])
    return c.Observation(raw["origin"],raw["mode"],raw["plan_sha"],conn,arm(raw["baseline"]),arm(raw["sham"]),
                         sched,phases,raw["physical_ticks"])


def require(ok,why):
    if not ok:raise ValueError(why)


def _metric_equal(a,b,portable):
    # Raw physical arrays / digests remain exact. Only independently
    # recomputed *derived FP64 scalars* may differ by last bits across BLAS.
    if type(a) is not type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(_metric_equal(a[k],b[k],portable) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(_metric_equal(x,y,portable) for x,y in zip(a,b))
    if portable and isinstance(a,float):return math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14)
    return a==b


def _check_evaluation(o,ev,stored,target,portable):
    received=dict(stored);claimed=received.pop("evidence_sha")
    computed=c.t._json_data(ev);actual=computed.pop("evidence_sha")
    # Verify the original report's stored hash exactly even in portable mode.
    args=(o.identity,target,received["integrity"])
    if o.schedule.status=="ready":args+= (received["contrasts"],received["coherence"],received["status"])
    require(claimed==c.h._digest(*args),"stored evidence digest mismatch")
    require(_metric_equal(computed,received,portable),"derived metric mismatch")
    if not portable:require(actual==claimed,"recomputed evidence digest mismatch")
    return claimed,actual==claimed


def verify(d,*,portable=False):
    require(d["origin"]=="native" and d["target"]==7 and d["production_enabled"] is False
            and d["legacy_parity"]["exact"] is True,"unexpected campaign scope")
    require(len(d["groups"])==len(d["raw_groups"])==3,"incomplete campaign groups")
    total=0;rows=[];derived_digest_exact=0
    for group,raw_group in zip(d["groups"],d["raw_groups"]):
        require(group["rotation"]==raw_group["rotation"] and group["rollback"] and group["qualified_skills"]==0,"campaign scope mismatch")
        pairs=[v for v in group["rows"] if v["status"]=="paired"]
        require(len(pairs)==len(raw_group["records"])==group["launched"],"incomplete paired receipt")
        for summary,raw in zip(pairs,raw_group["records"]):
            b=raw["boundary"];p=plan(raw["plan"]);target=d["target"]
            boundary=SimpleNamespace(initial=SimpleNamespace(cue=np.array(b["initial"]["cue"],dtype=np.float64)),
                post=SimpleNamespace(tick=b["post"]["tick"]),frame=c.h.EventFrame(**b["frame"]),anchor=b["anchor"],
                vocabulary=tuple(b["vocabulary"]),eos=b["eos"])
            require(summary["tick"]==boundary.post.tick and summary["form"]==[b["previous"]["token"],b["initial"]["token"]]
                    and target in boundary.vocabulary and target!=boundary.eos,"source summary mismatch")
            row=dict(rotation=group["rotation"],tick=summary["tick"])
            controls=[]
            for mode in ("fixed","adaptive"):
                o=observation(raw[mode])
                require(o.mode==mode and o.origin=="native","origin or mode mismatch")
                integrity=c._validate_physical(boundary,p,o);ev=c._evaluate(p,o,target,integrity)
                stored=raw[mode+"_evaluation"]
                sha,exact=_check_evaluation(o,ev,stored,target,portable)
                derived_digest_exact+=int(exact)
                require(summary[mode]["evidence_sha"]==sha and summary[mode]["observation_sha"]==o.identity
                        and summary[mode]["work_ticks"]==integrity.physical_ticks
                        and all(summary[mode][k]==stored[k] for k in ("status","integrity","contrasts","coherence"))
                        and summary[mode]["schedule"]==c.t._json_data(o.schedule),"summary hash/work mismatch")
                controls.append(o.baseline.identity);total+=integrity.physical_ticks
                row[mode]=dict(status=ev.status,work_ticks=integrity.physical_ticks,sha=sha)
            require(controls[0]==controls[1],"paired frozen control mismatch");rows.append(row)
    require(total==sum(d[mode]["work_ticks"] for mode in ("fixed","adaptive")),"aggregate work mismatch")
    return dict(verified_pairs=len(rows),verified_physical_frames=total,portable=portable,derived_digest_exact=derived_digest_exact,rows=rows,
                limitation="Raw-frame and metric consistency only; no receiver reprojection or model rerun.")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("receipt",type=Path);p.add_argument("--portable",action="store_true");args=p.parse_args()
    buf=args.receipt.read_bytes();data=verify(json.loads(buf),portable=args.portable)
    print(json.dumps(dict(receipt_sha256=hashlib.sha256(buf).hexdigest(),**data),indent=2))
