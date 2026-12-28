"""Audit aggregate Frontier 02.4 log structure (not underlying neural state).

Use the original GitHub Actions log or the local aggregate causal.log.
No raw tensor material is required. This independently checks denominator,
observed-crossing labels and endpoint admission arithmetic.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


MARKER = "FRONTIER024 {"
ARMS = ("stock", "hippocampus_off", "recovery_1")


def parse(lines):
    rows = []
    for line in lines:
        at = line.find(MARKER)
        if at >= 0:
            row = json.loads(line[at+len(MARKER)-1:].strip())
            if not isinstance(row, dict) or not isinstance(row.get("stage"), str):
                raise ValueError("invalid causal record")
            rows.append(row)
    return rows


def _one(rows, stage):
    found = [r for r in rows if r["stage"] == stage]
    if len(found) != 1:
        raise ValueError(f"{stage}: expected one aggregate record, observed {len(found)}")
    return found[0]


def _ratio(d):
    if type(d.get("available")) is not bool:
        raise ValueError("invalid availability flag")
    if not d["available"]:
        if d.get("ratio") is not None:
            raise ValueError("unavailable observation has numeric drift")
        return None
    r = d.get("ratio")
    if type(r) not in (int,float) or not math.isfinite(r) or r < 0:
        raise ValueError("invalid aggregate drift")
    return r


def audit(rows):
    # A fixture precedes the full run in a complete CI log; select the
    # actual full native run at its explicit start. Never fill gaps.
    starts = [i for i,r in enumerate(rows) if r["stage"]=="start"]
    if len(starts)!=1:
        return {"status":"full_start_unavailable","observed_records":len(rows)}
    rows=rows[starts[0]:]
    start=rows[0]
    summaries=[r for r in rows if r["stage"]=="summary"]
    if len(summaries)!=1 or summaries[0].get("status")!="actual_native_causal_diagnostic_complete":
        return {"status":"full_run_incomplete_or_abstained",
                "last_stage":rows[-1]["stage"],"summary":summaries[-1] if summaries else None,
                "observed_records":len(rows)}
    summary=summaries[0]
    if summary.get("pre_B_exact_restore") is not True or summary.get("arms")!=3:
        raise ValueError("terminal rollback or denominator not verified")
    declared=start.get("declared_cuts")
    cuts=[r for r in rows if r["stage"]=="cut"]
    if (not isinstance(declared,list) or len(declared)!=23
            or len(set(declared))!=len(declared)
            or [r.get("name") for r in cuts]!=declared):
        raise ValueError("cut identities/order/denominator differ")
    ticks=[r.get("tick") for r in cuts if r.get("verified") is True]
    if any(type(x) is not int or x<0 for x in ticks) or ticks!=sorted(ticks):
        raise ValueError("invalid physical cut clocks")
    last_stable=None
    missing=[]
    first=None
    for cut in cuts:
        ratio=_ratio(cut["drift"]) if cut.get("verified") is True else None
        if ratio is None:
            missing.append(cut["name"])
        elif ratio>1:
            first=cut["name"]
            break
        else:
            last_stable=cut["name"]
    l=_one(rows,"localization")
    captures=[r for r in rows if r["stage"]=="captured"]
    if ([r.get("cut") for r in captures] != [r["name"] for r in cuts if r.get("verified") is True]
            or l.get("captured")!=len(ticks) or l.get("declared")!=len(declared)
            or [r.get("tick") for r in captures]!=ticks):
        raise ValueError("captured and verified snapshot denominator differs")
    if _ratio(cuts[0]["drift"])!=0 or cuts[0].get("verified") is not True:
        raise ValueError("pre-B control is not exact")
    gate=_one(rows,"A_gate")
    if gate.get("exact")!=8 or gate.get("total")!=8 or not gate.get("new_heldout"):
        raise ValueError("complete run lacks A acquisition qualification")
    stat=("crossing_with_gap" if missing else "observed_crossing") if first else (
        "unresolved_missing" if missing else "no_observed_crossing")
    expected=(first,last_stable,missing,stat,
              bool(first and not missing and last_stable is not None))
    actual=(l.get("first_violated"),l.get("last_verified_stable"),
            l.get("missing_before"),l.get("status"),l.get("contiguous"))
    if expected!=actual:
        raise ValueError("localization verdict conflicts with recorded cuts")
    endpoints=[r for r in rows if r["stage"]=="endpoint"]
    admissions=[r for r in rows if r["stage"]=="admission"]
    if tuple(r.get("arm") for r in endpoints)!=ARMS or tuple(r.get("arm") for r in admissions)!=ARMS:
        raise ValueError("arm denominator/order differs")
    pre=_one(rows,"pre_B_new_teacher")["roles"]["roles"]
    arms=[]
    for e,a in zip(endpoints,admissions):
        panel=[r for r in rows if r["stage"]=="free" and r.get("panel")==e["arm"]]
        for family in ("A","B"):
            subset=[r for r in panel if r.get("case","").startswith(family+"-")]
            if (len(subset)!=8 or len({r["case"] for r in subset})!=8
                    or any(type(r.get("exact")) is not bool for r in subset)
                    or sum(r["exact"] for r in subset)!=e["exact_"+family]):
                raise ValueError("free panel denominator or exact count differs")
        if a.get("owner_restored") is not True or a.get("candidate_never_committed") is not True:
            raise ValueError("missing exact rollback or no-commit assertion")
        ratio=_ratio(e["old"])
        if e["arm"]=="stock" and ratio!=_ratio(cuts[-1]["drift"]):
            raise ValueError("stock terminal cut differs from endpoint")
        if ratio!=_ratio(a["old"]):
            raise ValueError("endpoint drift does not equal admission drift")
        credit=e["training_credit"]["roles"]
        post=e["new_teacher"]["roles"]
        comparable=(len(pre)==len(post)==2 and all(r.get("eventful") is True for r in pre+post)
                    and not set(a.get("reasons",())) & {"invalid_role_panel","role_or_scope_mismatch"})
        gain=sum(x["loss"]-y["loss"] for x,y in zip(pre,post)) if comparable else None
        if a.get("new_gain")!=gain:
            raise ValueError("teacher gain differs from captured role NLLs")
        # A reject may also be caused by role/scope mismatch. Only verify
        # that no accepted endpoint breaks any independent numerical gate.
        physical=len(credit)==2 and all(r.get("eventful") is True for r in credit)
        nonregressing=comparable and all(x["loss"]>=y["loss"] for x,y in zip(pre,post))
        eligible=ratio is not None and ratio<=1 and physical and nonregressing and gain>=1e-6
        if a.get("status")=="accepted_research_candidate" and (not eligible or a.get("reasons")):
            raise ValueError("accepted arm violates independent numeric gate")
        if a.get("status") not in {"accepted_research_candidate","rejected"}:
            raise ValueError("unknown admission status")
        arms.append({"arm":e["arm"],"ticks":e["ticks"],"old_ratio":ratio,
                     "physical_roles":sum(r.get("eventful") is True for r in credit),
                     "new_gain":gain,"exact_A":e["exact_A"],"exact_B":e["exact_B"],
                     "admission":a["status"],"reasons":a["reasons"],
                     "measured_path_gate":(
                         ("stable_on_declared_cuts" if first is None and not missing
                          else "violated_or_unavailable")
                         if e["arm"]=="stock" else "not_traced")})
    return {"status":"aggregate_contract_verified","cuts":len(cuts),
            "verified_cuts":len(ticks),"available_cuts":sum(
                r.get("verified") is True and _ratio(r["drift"]) is not None for r in cuts),
            "first_crossing":first,"last_stable":last_stable,
            "missing_before":missing,"localization":stat,"arms":arms,
            "limitation":"aggregate structure/arithmetic only; does not authenticate state"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("log",type=Path)
    args=p.parse_args()
    with args.log.open(encoding="utf-8") as f:
        print(json.dumps(audit(parse(f)),indent=2,sort_keys=True,allow_nan=False))

if __name__=="__main__":
    main()
