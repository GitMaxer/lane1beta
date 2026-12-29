"""Fixed-W coordination cue OFF/ON/OFF and adequate-budget refusal control."""
import collections,importlib.util,json
from pathlib import Path
base=Path(__file__).resolve().parent
def load(name,dir):
    spec=importlib.util.spec_from_file_location(name,base.parent/dir/"verify_results.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
v648=load("v648","native_scope_source_retention_v648");v631=v648.v631;v639=v648.v639
def groups(rows):
    out={}
    for x in rows:
        k=x["family_id"];v=out.setdefault(k,dict(total=0,correct=0,refusal=0,immediate_eos=0,eventless=0,wrong_nonempty=0,incomplete=0))
        v["total"]+=1;v["correct"]+=x["completed_correct"]
        v["refusal"]+=bool(x["observed_output"].strip()=="I don't know." and x["learned_eos"] and x["decision_ids"][-1]==50256)
        v["immediate_eos"]+=x["immediate_eos"];v["eventless"]+=x["eventless_decisions"]>0
        v["wrong_nonempty"]+=bool(not x["completed_correct"] and not x["empty"])
        v["incomplete"]+=not x["learned_eos"]
    return out
def verify(path):
    d=json.loads(path.read_text());out=v631.verify(path)
    if d["status"].startswith("held_A_gate"):return out
    r=d["coupled_arms"]["slab_1"];p=r["B4_retention_protocol"];m=r["mixed_scope"];c=m["coordination_crossover"]
    if not p["coordination_canary_test"] or p["canary_budget"]!=8 or p["heldout_used_for_choice"] or not p["source_only"]:
        raise ValueError("unqualified canary")
    calibration=d["coordination_calibration"]
    if any(calibration[k] for k in ("answer_used","B_filler_used","heldout_used")):
        raise ValueError("coordination fit leakage")
    for t in ("B4_source_trace","B4_scope_source_trace"):
        v631.trace(r[t],path,p["B4_W_sha"])
    z=v631.stage(m,r["blend"],d["vocab_count"])
    if not m["B4_anchor_restored"] or max(m["B4_source_floor"].values())>2e-6 or max(m["B4_scope_floor"].values())>2e-6:
        raise ValueError("source floor/restore breach")
    if not(c["exact_owner_restored"] and c["off_raw_parity"]) or c["weights"]["projector"]!=m["final_W_sha256"] or c["source"]!=p["source"]:
        raise ValueError("fixed W source rollback breach")
    out["mixed_stage"]=z
    out["coordination"]={}
    for label in ("off","on","off_repeat"):
        rows=c[label]
        out["coordination"][label]=dict(aggregate=v631.outcome(rows),U=v648.cohort(rows["U"]["rows"]),
              B=v639.summarize(rows["B"]["rows"],d["scope_bag_audit"]),C=groups(rows["C"]["rows"]),
              counts={g:v["role_resolution_counts"] for g,v in rows.items()})
    out["negative_scope_budget_repair"]={}
    for label in ("off","on"):
        short={x["case_id"]:x for x in c[label]["B"]["rows"] if x["case_id"].startswith("scopeNeg-")}
        long={x["case_id"].removeprefix("long-"):x for x in c[label]["C"]["rows"] if x["case_id"].startswith("long-scopeNeg-")}
        if set(short)!=set(long) or len(short)!=6:raise ValueError("unpaired refusal-budget control")
        out["negative_scope_budget_repair"][label]=[dict(case_id=k,
             short_finish=short[k]["finish_reason"],long_finish=long[k]["finish_reason"],
             short_ids=short[k]["decision_ids"],long_ids=long[k]["decision_ids"],
             exact_observed_decision_prefix=short[k]["raw_decisions"]==long[k]["raw_decisions"][:len(short[k]["raw_decisions"])],
             short_completed_correct=short[k]["completed_correct"],long_completed_correct=long[k]["completed_correct"]) for k in sorted(short)]
    for g,v in c["off"].items():
        if v["rows"]!=c["off_repeat"][g]["rows"] or [x["case_id"] for x in v["rows"]]!=[x["case_id"] for x in c["on"][g]["rows"]]:
            raise ValueError("fixed-W canary inventory/parity failure")
    if any(c["off"][g]["rows"]!=v["rows"] for g,v in m["evidence_crossover"]["guarded"].items()):
        raise ValueError("pre-canary evidence raw parity failure")
    prior=json.loads((base.parent/"native_scope_source_retention_v648"/path.name).read_text())["coupled_arms"]["slab_1"]
    out["V648_parity"]={}
    def equal_report(a,b):
        if set(a)!=set(b):return False
        for g in a:
            x=a[g];y=b[g]
            if {k:v for k,v in x.items() if k!="role_resolution_counts"}!={k:v for k,v in y.items() if k!="role_resolution_counts"}:return False
            if {k:v for k,v in x["role_resolution_counts"].items() if v}!={k:v for k,v in y["role_resolution_counts"].items() if v}:return False
        return True
    for stage in ("B4","mixed_scope"):
        x=r[stage];y=prior[stage]
        out["V648_parity"][stage]=dict(W=x["final_W_sha256"]==y["final_W_sha256"],original=equal_report(x["result"],y["result"]),
            scoped=equal_report(x["role_crossover"]["guarded"],y["role_crossover"]["guarded"]),
            native_credit=x["local_receipts"]==y["local_receipts"],replay=x["replay"]==y["replay"])
        if stage=="mixed_scope":out["V648_parity"][stage]["evidence_raw"]=equal_report(x["evidence_crossover"]["guarded"],y["evidence_crossover"]["guarded"])
    # The skipped V648 canonical comparator can leave extra zero-only
    # counters in its subsequent report. Remove only literal zero counts,
    # never nonzero episodes/rows or any other aggregate.
    out["historical_normalization"]="literal zero-valued role_resolution_counts only"
    if not all(all(x.values()) for x in out["V648_parity"].values()):
        raise ValueError("historical W/result/credit parity failure")
    ids=d["canary_input_audit"]
    out["same_bag_pairs"]={}
    for label1,label2 in (("supported_scope","unknown_scope"),("exclude_first_live","exclude_second_live")):
        pairs=[]
        for i in range(6):
            a=f"C-{label1}-{i}";b=f"C-{label2}-{i}"
            same=collections.Counter(ids[a])==collections.Counter(ids[b])
            pairs.append(dict(a=a,b=b,equal=same))
        out["same_bag_pairs"][label1+"-"+label2]=pairs
    return out
if __name__=="__main__":
 print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
