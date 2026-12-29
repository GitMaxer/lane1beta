"""RFC21 archive-based held document / entity pair / continual candidate audit."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from blue_archive import load,PINS,ANCHOR
from trajectory import Plasticity,require

SUMMARY_SHA="437a61bb9cd3751c3b19e8d866f0933d041925f1cf8da9e6b13ce328ffa68b4b"

def summary_preflight(root):
    p=Path(root)/"summary.json"
    b=p.read_bytes()
    require(hashlib.sha256(b).hexdigest()==SUMMARY_SHA,"summary pin")
    r=json.loads(b);require(r["paired_anchor"] is True and set(r["arms"])==set(PINS),"paired summary")
    out={}
    for mode,s in r["arms"].items():
        cases={**s["results"]["train"]["cases"],**s["results"]["heldout"]["cases"]}
        require(s["status"]=="COMPLETE" and s["anchor"]==ANCHOR and s["raw_sha256"]==PINS[mode][1]
                and s["terminal"]["final_owner"]==PINS[mode][2] and len(cases)==48
                and all(v["authority"] and v["unique_trace"] and v["ticks"]>=5 for v in cases.values())
                and len(s["negative"])==4 and not any(v["authority"] for v in s["negative"].values()),"summary cohort")
        out[mode]={"native_cases":len(cases),"native_physical_ticks_post_A":sum(v["ticks"] for v in cases.values()),
                   "all_cases_have_five_ticks":True,"native_held_exact":s["results"]["heldout"]["exact"],
                   "native_train_exact":s["results"]["train"]["exact"],"source_authority":sum(v["authority"] for v in cases.values()),
                   "first_five_pairs_expected":192}
    return {"scope":"actual pinned aggregate summary, NOT raw frames or fitted operators","summary_sha256":SUMMARY_SHA,
            "anchor":ANCHOR,"arms":out}

def _small(result):
    # Keep aggregate scores and per-document receipt metrics in full artifact.
    return result

def run_arm(episodes,checkpoint_dir=None,mode="fixture"):
    by=lambda t,g=None:tuple(e for e in episodes if e.template==t and (g is None or e.group==g))
    groups=sorted({e.group for e in episodes})
    require(len(groups)==2,"two entity-pair cohorts")
    entries={}
    def cf(name,bank,held,safe=False):
        result=bank.hold(held,disjoint_entities=safe)
        cp=bank.checkpoint(); replay=Plasticity.replay(cp,cp["sha256"])
        replay_result=replay.hold(held,disjoint_entities=safe)
        require(replay_result==result and replay.version==bank.version,"detached replay mismatch")
        if checkpoint_dir:
            checkpoint_dir.mkdir(parents=True,exist_ok=True)
            (checkpoint_dir/f"{mode}-{name}.json").write_text(json.dumps(cp,separators=(",",":"),allow_nan=False))
        return {"fit_docs":len(bank.fit),"cal_docs":len(bank.cal),"hold_docs":len(held),
                "calibration":bank.admission,"hold":result,"version":bank.version,
                "checkpoint_sha256":cp["sha256"],"replay_exact":True}
    entries["wrapper"]=cf("wrapper",Plasticity(by(0),by(1)),by(2))
    for i,g in enumerate(groups):
        # Both endpoints of the entity pair remain entirely absent from fit/cal.
        held=by(2,groups[1-i])
        entries[f"entity_fold{i}"]=cf(f"entity_fold{i}",Plasticity(by(0,g),by(1,g)),held,True)
    p=Plasticity(by(0,groups[0]),by(1,groups[0]))
    update=p.update(by(0,groups[1]),by(1,groups[1]))
    entries["continual"]=cf("continual",p,by(2))|{"transaction":update}
    return entries

def run(root,checkpoint_dir=None):
    pre=summary_preflight(root)
    out={"scope":"actual pinned archived native physical mesh transitions, detached operator fit; no new native run, no native write",
         "preflight":pre,"arms":{}}
    for mode in PINS:
        episodes,source=load(root,mode)
        out["arms"][mode]={"source":source,"experiments":run_arm(episodes,checkpoint_dir,mode)}
    # Promotion is reported, not equated with integrity failure. The archive
    # native first-five measurement may have zero or irreducible dynamics.
    out["integrity_pass"]=True
    out["native_promotion_gate"]="review fresh native owner, independent seed/source and live lease; never auto-promote"
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--blue-root",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--checkpoint-dir",type=Path);p.add_argument("--summary-only",action="store_true")
    a=p.parse_args()
    res=summary_preflight(a.blue_root) if a.summary_only else run(a.blue_root,a.checkpoint_dir)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(res,indent=2,allow_nan=False))
    if a.summary_only:print(json.dumps(res,indent=2))
    else:
        for mode,arm in res["arms"].items():
            print(mode,arm["source"])
            for name,r in arm["experiments"].items():
                h=r["hold"]; print(name,h["admitted"],h["coverage"],"shadow",h["metrics"]["source"]["roll"],"effective",h["effective"]["roll"],
                    "persistence",h["metrics"]["persistence"]["roll"],"coefficients",h["coefficients"])
