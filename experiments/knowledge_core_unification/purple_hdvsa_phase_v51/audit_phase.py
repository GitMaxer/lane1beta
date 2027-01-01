"""Read-only phase/content qualification for archived independent native audits.

Posthoc scoring only. No imports from runtime; no inference input or writer.
"""
from collections import Counter
import argparse
import hashlib
import json
import math
from pathlib import Path

ARMS = ("slack_capped", "phase_capped", "sham_capped")
PHASES = ("ONSET", "STOP")
EOS = 50256
PIN = {
    3679: ("b30c3bef69de1131c0f250715fdd94b846248352", "62b599c43e1828de481b2fd7d68e3fe636dad29b6e14b353a613473e452d9bb0"),
    3681: ("d76ce02f21ab54aac9d0824f525f587cfcfbd093", "8ac190e2c0b625bee488bd5f7f38ed12ed4c47cf72e9ca92791aabaa4ca9ba1c"),
}

def require(condition, msg):
    if not condition: raise ValueError(msg)

def load_pinned(path):
    body = Path(path).read_bytes()
    doc = json.loads(body)
    require(doc["seed"] in PIN, "unsupported archived seed")
    require(hashlib.sha256(body).hexdigest() == PIN[doc["seed"]][1], "receipt hash mismatch")
    return doc

def classify(row, old_labels, new_labels):
    event, first = row["first_eventful"], row["first"]
    exact, eos = row["exact"], row["learned_eos"]
    require(type(event) is bool and type(eos) is bool, "bad availability/termination")
    require(event == (first is not None), "eventful/winner inconsistent")
    require(first is None or (type(first) is int and 0 <= first <= EOS), "vocabulary")
    if row["tag"] == "negative":
        require(exact is None and row["expected"] is None, "unknown has no semantic target")
        if not event:
            require(not eos, "eventless cannot be learned EOS")
            return "unavailable"
        if first == EOS:
            require(eos, "immediate EOS must be learned")
            return "immediate_eos"
        return "unsupported_content_first"
    expected = row["expected"]
    require(isinstance(expected,list) and len(expected)==2 and expected[1]==EOS and expected[0]!=EOS, "unsupported label protocol")
    require(type(exact) is bool, "positive exact flag")
    require(not exact or (event and first==expected[0] and eos), "invalid exact receipt")
    if not event:
        require(not eos, "eventless cannot be learned EOS")
        return "unavailable"
    if first==EOS:
        require(eos and not exact, "inconsistent immediate EOS")
        return "immediate_eos"
    if first==expected[0]:
        return "exact" if exact else "correct_first_incomplete"
    prefix = "wrong_old_label" if first in old_labels else ("wrong_new_label" if first in new_labels else "wrong_other")
    return prefix + ("_then_eos" if eos else "_no_eos")

def index(rows):
    out={}
    for r in rows:
        key=(r["tag"],r["key"])
        require(key not in out, "duplicate case")
        out[key]=r
    return out

def inventory(rows):
    return {k:(r["split"],r["expected"]) for k,r in rows.items()}

def counts(rows, states):
    return dict(sorted(Counter(states[k] for k in rows).items()))

def audit(doc):
    require(doc["seed"] in PIN, "unsupported archive")
    terminal=doc["terminal"]
    require(terminal["status"]=="COMPLETE" and terminal["exact_same_owner"] and terminal["all_doses_qualified"] and doc["equal_dose_qualified"], "unqualified native experiment")
    acquired=doc["acquisition_checkpoints"][-1]
    require(acquired["full_24"] and acquired["exact"]==24 and acquired["owner"]==terminal["final_owner"], "A owner not restored or qualified")
    baseline=[p for p in doc["baseline"].values() if p["n"]==24 and p["exact"]==24 and len({r["owner"] for r in p["cases"]})==1 and p["cases"][0]["owner"]==acquired["owner"]]
    require(len(baseline)==1, "unique acquired A baseline")
    old={r["expected"][0] for r in baseline[0]["cases"]}
    joined={a:index(doc["arms"][a]["case_results"]) for a in ARMS}
    ref=inventory(joined[ARMS[0]])
    require(all(inventory(x)==ref for x in joined.values()), "unmatched cohort")
    require(Counter((k[0],v[0]) for k,v in ref.items())==Counter({("final-A","train"):16,("final-A","heldout"):8,("final-B","train"):16,("final-B","heldout"):8,("negative","negative"):3}), "coverage")
    old_ref = {r["key"]:(r["split"],r["expected"]) for r in baseline[0]["cases"]}
    require({k[1]:v for k,v in ref.items() if k[0]=="final-A"}==old_ref, "old A case mismatch")
    new={v[1][0] for k,v in ref.items() if k[0]=="final-B"}
    require(not(old & new) and len(old)==len(new)==4, "ambiguous old/new label sets")
    before=doc["baseline"]["B-before-B"]
    require(before["n"]==8 and before["exact"]==0 and len(before["cases"])==8 and
            all(r["owner"]==acquired["owner"] and r["exact"] is False for r in before["cases"]),
            "B held baseline not clean")
    require({r["key"]:(r["split"],r["expected"]) for r in before["cases"]}==
            {k[1]:v for k,v in ref.items() if k[0]=="final-B" and v[0]=="heldout"},
            "B held baseline unmatched")
    phases={a:doc["arms"][a]["actual"] for a in ARMS}
    for a in ARMS:
        arm=doc["arms"][a];t=arm["terminal"]
        require(arm["status"]==t["status"]=="COMPLETE" and arm["dose_qualified"] and t["dose_qualified"],"unqualified arm")
        require(t["final_owner"]==terminal["outcomes"][a]["final_owner"] and all(r["owner"]==t["final_owner"] for r in joined[a].values()),"arm owner mismatch")
        require(t["clock"]-acquired["clock"]==960,"unmatched B clock")
        require(set(phases[a])==set(PHASES),"phase missing")
        require(all(math.isfinite(phases[a][p]) and 0<=phases[a][p] <= doc["common_target"][p] for p in PHASES),"nonfinite or overbudget phase")
        require(all(abs(phases[a][p]-t["dose_per_phase"][p])<1e-10 for p in PHASES),"terminal phase mismatch")
        require(abs(sum(phases[a].values())-t["dose_total"])<1e-10,"dose sum mismatch")
        require(all(0 <= arm["event_counts"][p]["nonzero"] <= arm["event_counts"][p]["eventful"] <=96 for p in PHASES),"event counts")
    spread={p:max(x[p] for x in phases.values())-min(x[p] for x in phases.values()) for p in PHASES}
    require(all(v<=1e-6 for v in spread.values()),"phase W path unmatched")
    state={a:{k:classify(r,old,new) for k,r in rows.items()} for a,rows in joined.items()}
    result={"seed":doc["seed"],"scope":"archived audited cases; not a new experiment or runtime admission","A_acquired_lessons":acquired["lessons"],"actual_phase_spread":spread,"arms":{},"paired_B":{}}
    for a in ARMS:
        r=joined[a];s=state[a];arm=doc["arms"][a]
        summary={}
        for tag in ("final-A","final-B","negative"):
            summary[tag]={}
            for split in ("all","train","heldout") if tag!="negative" else ("all",):
                cases={k:v for k,v in r.items() if k[0]==tag and (split=="all" or v["split"]==split)}
                summary[tag][split]=counts(cases,s)
        for tag in ("final-A","final-B"):
            exact=summary[tag]["all"].get("exact",0);held=summary[tag]["heldout"].get("exact",0)
            p=tag[-1]
            require((exact,held)==(arm["terminal"][p+"_exact"],arm["terminal"][p+"_held"]),"aggregate count mismatch")
        coverage={str(l):sum(1 for k,v in r.items() if k[0]=="final-B" and v["expected"][0]==l and s[k]=="exact") for l in sorted(new)}
        result["arms"][a]={"panels":summary,"B_exact_by_label":coverage,"B_teacher_event_counts":arm["event_counts"],"actual_phase_W_path":phases[a],
             "strict_behavioral_joint":summary["final-A"]["all"].get("exact",0)==24 and summary["final-B"]["all"].get("exact",0)==24 and summary["negative"]["all"]=={"immediate_eos":3}}
    for compare in ("slack_capped","sham_capped"):
        keys=[k for k in ref if k[0]=="final-B"]
        result["paired_B"][compare]={split:dict(sorted(Counter(state[compare][k]+" -> "+state["phase_capped"][k] for k in keys if split=="all" or ref[k][0]==split).items())) for split in ("all","train","heldout")}
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit",nargs="+",help="exact pinned audit-final.json files")
    args=parser.parse_args()
    print(json.dumps([audit(load_pinned(p)) for p in args.audit],indent=2,sort_keys=True,allow_nan=False))

if __name__=="__main__": main()
