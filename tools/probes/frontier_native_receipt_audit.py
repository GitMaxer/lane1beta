"""Retrospective audit of checksum-pinned *observed* native onset receipts.

No inferred or replayed physical state; no learned parameters; no new native
intervention. These old data cannot test the actual candidate admission path.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

SOURCE = "957a2c3456c72c6abe417599009a95598287c3d1"
CREDIT_SHA = "f9a9451625b47d6409f47679463741f5233be1fe14901027a90f5cc1ccc5be7e"
SUMMARY_SHA = "fdb417d740ff7f3759b8e8790fc25dbf7f6bc25790aece874d92acc4258418d7"
NATIVE_SHA = "c1536b0b3bc84822ecdfcca8265ac843f05faa806ee4b0ce00f72e30ca3c4a44"
READ_NORM_TOL = .10
MARGIN_TOL = .10
ARMS = ("control", "projection", "support", "both")
DOSES = (120, 240, 360)
COORD_TOL = .025
CUE_NORM_TOL = .10
SELECTED = "A-train-0-black"


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"source digest mismatch: {path}")
    return data


def distance(a,b,width=64):
    if len(a)!=len(b) or len(a)!=width or not all(math.isfinite(x) for x in (*a,*b)):
        raise ValueError("unqualified vector")
    d=[x-y for x,y in zip(a,b)]
    return {"linf":max(map(abs,d)),"l2":math.sqrt(sum(x*x for x in d))}


def audit(credit_path,summary_path,native_path=None):
    data=checked(credit_path,CREDIT_SHA)
    summary=json.loads(checked(summary_path,SUMMARY_SHA))["1885"]
    records=[json.loads(line) for line in gzip.decompress(data).splitlines()]
    def index(stage):
        rows=[r for r in records if r["stage"]==stage]
        out={(r["arm"],r["label"],r["case"]):r for r in rows}
        if len(out)!=len(rows): raise ValueError("duplicate receipt identity")
        return out
    cues,sources=index("cue_receipt"),index("source_receipt")
    if len(cues)!=288 or set(cues)!=set(sources) or not summary["A_gate"]["passed"]:
        raise ValueError("incomplete original experiment")
    A=sorted(c for arm,label,c in cues if arm=="control" and label=="after_A360" and c.startswith("A-"))
    if len(A)!=8 or sum("-train-" in c for c in A)!=4 or SELECTED not in A:
        raise ValueError("A panel changed")
    for arm in ARMS:
        for case in A:
            base=cues["control","after_A360",case]
            repeated=cues[arm,"preB_repeat",case]
            if (not base["qualified"] or not repeated["qualified"]
                    or base["sources"]!=repeated["sources"] or base["mesh_state"]!=repeated["mesh_state"]
                    or not sources["control","after_A360",case]["eventful"]
                    or not sources[arm,"preB_repeat",case]["eventful"]):
                raise ValueError("old source pre-B repeat mismatch")
    native=None
    native_n=None
    if native_path is not None:
        native_records=[json.loads(line) for line in gzip.decompress(checked(native_path,NATIVE_SHA)).splitlines()]
        native_n=len(native_records)
        free_rows=[r for r in native_records if r["stage"]=="free"]
        native={(r["arm"],r["label"],r["case"]):r["row"] for r in free_rows}
        if len(native)!=len(free_rows) or set(native)!=set(cues):
            raise ValueError("unmatched raw free panel")
        for arm in ARMS:
            for case in A:
                if native["control","after_A360",case]!=native[arm,"preB_repeat",case]:
                    raise ValueError("raw same-owner repeat mismatch")

    def raw_role(row,pos,target):
        distributions=row["distributions"]; ranks=row["full_rank"]
        if len(distributions)!=len(ranks) or len(ranks)<=pos:
            return None
        d,m=distributions[pos],ranks[pos]
        if (d["position"]!=pos or m["position"]!=pos or d["prefix"]!=m["prefix"]
                or not d["eventful"] or not m["eventful"]
                or m["target"]!=target or m["margin"] is None
                or m["full_vocabulary_count"]!=50257
                or d["read"]["sha"]!=m["feature_sha256"]):
            return None
        return d,m

    def raw_roles(base,post):
        data={}
        for pos,target,role in ((0,base["target"],"CONTINUE"),(1,50256,"STOP")):
            b=raw_role(base,pos,target); q=raw_role(post,pos,target)
            if not (b and q) or b[0]["prefix"]!=q[0]["prefix"]:
                data[role]={"status":"unavailable_matching_role"}
                continue
            drift=distance(b[0]["read"]["values"],q[0]["read"]["values"],516)["l2"]
            delta=abs(q[1]["margin"]-b[1]["margin"])
            data[role]={"status":"matched_eventful_role","mesh_read_l2":drift,
                "absolute_margin_drift":delta,"margin_before":b[1]["margin"],
                "margin_after":q[1]["margin"],"read_violation":drift>READ_NORM_TOL,
                "margin_violation":delta>MARGIN_TOL}
        return data

    output=[]
    for arm in ARMS:
        for dose in DOSES:
            rows=[]
            endpoint=summary["arms"][arm][str(dose)]["families"]["A"]
            decisions={r["case"]:r for r in endpoint["decisions"]}
            for case in A:
                base=cues["control","after_A360",case]
                post=cues[arm,"after_B"+str(dose),case]
                sb=sources["control","after_A360",case]
                sp=sources[arm,"after_B"+str(dose),case]
                if not all(r["qualified"] for r in (base,post,sb,sp)) or not (sb["eventful"] and sp["eventful"]):
                    raise ValueError("unavailable old onset receipt")
                report={}
                for name in ("readout_context","tdr_context"):
                    v=distance(base["sources"][name]["values"],post["sources"][name]["values"])
                    v["ratio"]=max(v["linf"]/COORD_TOL,v["l2"]/CUE_NORM_TOL)
                    report[name]=v
                ratio=max(z["ratio"] for z in report.values())
                status=decisions[case]
                details={}
                if native is not None:
                    old=native["control","after_A360",case]
                    new=native[arm,"after_B"+str(dose),case]
                    if (new["decision_ids"]!=status["output"] or new["exact_eos"]!=status["exact"]
                            or old["exact_eos"] is not True):
                        raise ValueError("raw free result conflicts with published summary")
                    details={"native_roles":raw_roles(old,new),
                             "native_observed_output":new["observed_output"]}
                rows.append(dict(case=case,split="train" if "-train-" in case else "heldout",**report,
                    partial_cue_ratio=ratio,partial_cue_violation=ratio>1,
                    mixed_cue_l2=distance(base["mesh_state"],post["mesh_state"])["l2"],
                    observed_grounded_first64_l2=distance(sb["native_u"],sp["native_u"])["l2"],
                    free_exact_eos=status["exact"],free_margin=status["margin"],
                    free_output_ids=status["output"],**details))
            output.append(dict(arm=arm,dose=dose,n=len(rows),
                train_violations=sum(r["partial_cue_violation"] and r["split"]=="train" for r in rows),
                heldout_violations=sum(r["partial_cue_violation"] and r["split"]=="heldout" for r in rows),
                selected_violation=next(r["partial_cue_violation"] for r in rows if r["case"]==SELECTED),
                lost_old_free=sum(not r["free_exact_eos"] for r in rows),
                readout_mean_l2=sum(r["readout_context"]["l2"] for r in rows)/len(rows),
                tdr_mean_l2=sum(r["tdr_context"]["l2"] for r in rows)/len(rows),rows=rows))
    endpoints=[r for ep in output for r in ep["rows"]]
    native_metrics={}
    if native is not None:
        roles={}
        for role in ("CONTINUE","STOP"):
            matches=[(r,r["native_roles"][role]) for r in endpoints
                     if r["native_roles"][role]["status"]=="matched_eventful_role"]
            roles[role]={"matched":len(matches),"unmatched":len(endpoints)-len(matches),
                "read_violations":sum(q["read_violation"] for _,q in matches),
                "margin_violations":sum(q["margin_violation"] for _,q in matches),
                "retained_free_matches":sum(r["free_exact_eos"] for r,_ in matches),
                "retained_free_read_violations":sum(r["free_exact_eos"] and q["read_violation"] for r,q in matches),
                "retained_free_margin_violations":sum(r["free_exact_eos"] and q["margin_violation"] for r,q in matches)}
        native_metrics={"native_sha256":NATIVE_SHA,"native_records":native_n,"native_free_rows":len(native),
                        "native_raw_same_owner_repeats":32,"full_read_width":516,
                        "read_norm_tolerance":READ_NORM_TOL,"margin_tolerance":MARGIN_TOL,
                        "native_role_metrics":roles}
    return dict(kind="historical_observed_onset_partial_guard_not_intervention",source=SOURCE,
                **native_metrics,
                credit_sha256=CREDIT_SHA,summary_sha256=SUMMARY_SHA,
                n_raw_records=len(records),n_cue_receipts=len(cues),n_source_receipts=len(sources),
                exact_A_preB_repeats=32,selected_train_case=SELECTED,
                tolerances=dict(coordinate=COORD_TOL,cue_l2=CUE_NORM_TOL),
                aggregate=dict(n=len(endpoints),
                    partial_violations=sum(r["partial_cue_violation"] for r in endpoints),
                    train_total=sum(r["split"]=="train" for r in endpoints),
                    train_violations=sum(r["split"]=="train" and r["partial_cue_violation"] for r in endpoints),
                    heldout_total=sum(r["split"]=="heldout" for r in endpoints),
                    heldout_violations=sum(r["split"]=="heldout" and r["partial_cue_violation"] for r in endpoints),
                    lost_free=sum(not r["free_exact_eos"] for r in endpoints),
                    lost_free_and_partial_violation=sum(not r["free_exact_eos"] and r["partial_cue_violation"] for r in endpoints),
                    selected_endpoints_violated=sum(ep["selected_violation"] for ep in output),
                    selected_endpoints_total=len(output)),
                endpoints=output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("credit",type=Path);p.add_argument("summary",type=Path)
    p.add_argument("--summary-only",action="store_true")
    p.add_argument("--native",type=Path,help="optional exact raw native free ledger")
    args=p.parse_args()
    o=audit(args.credit,args.summary,args.native)
    if args.summary_only:
        for ep in o["endpoints"]:del ep["rows"]
    print(json.dumps(o,indent=2,allow_nan=False))
