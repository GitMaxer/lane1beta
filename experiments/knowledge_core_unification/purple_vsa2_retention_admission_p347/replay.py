"""Replay saved actual native outcomes; no new native ticks or held tuning."""
from pathlib import Path
import json
from hashlib import sha256
from .gate import Plan, assess, digest

def load(root,d,f):
    p=root/d/f
    b=p.read_bytes()
    return json.loads(b),sha256(b).hexdigest()

def grouped(rows):
    out={}
    for r in rows:out.setdefault(r["group"],[]).append(r)
    return out

def run(root):
    p341="purple_vsa2_old_margin_state_p341"
    base,bsha=load(root,p341,"initial-rows.json")
    # These are receipt dataset identifiers, NOT independently authenticated runtime owner/state hashes.
    # Fixture records lack direct checkpoint binding in each row.
    owner=digest(["historical-replay",11867])
    plan=Plan.issue(owner,bsha,grouped(base),required_counts={"old":6,"oldfresh":6})
    result={"scope":"historical native receipt replay; dataset hashes only; no new physical ticks"}
    result["owner11867"]={}
    for f in ("wave4-rows.json","wave8-rows.json"):
        rows,sha=load(root,p341,f)
        result["owner11867"][f]=assess(plan,owner,sha,grouped(rows),expected_plan=plan.sha)
    p335="purple_vsa2_independent_online_p335"
    a,asha=load(root,p335,"eval-0-wave0.json")
    b,bsha=load(root,p335,"eval-1-wave0.json")
    rows,sha=load(root,p335,"eval-5-wave6.json")
    owner=digest(["historical-replay",12047])
    plan=Plan.issue(owner,digest([asha,bsha]),{"old":a["old"],"oldfresh":b["oldfresh"]},required_counts={"old":6,"oldfresh":6})
    r=assess(plan,owner,sha,{g:rows[g] for g in ("old","oldfresh")},expected_plan=plan.sha)
    r["new_behavior"]={g:sum(x["actual"]==x["target"] and x["eos"] and x["finish"]=="learned_eos" for x in rows[g]) for g in ("new","held","fresh")}
    r["negative_empty_eos_no_adapter"]=sum(not x["actual"] and x["eos"] and x["finish"]=="learned_eos" and not any(s["active"] for s in x["score"]) for x in rows["negative"])
    result["owner12047"]=r
    return result

if __name__=="__main__":
    import sys
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
    print(json.dumps(run(root),sort_keys=True,indent=2))
