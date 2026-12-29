"""Audit independent actual source/seed three-arm matched replication."""
import importlib.util,json
from pathlib import Path
base=Path(__file__).resolve().parent
def load(name,dir):
    spec=importlib.util.spec_from_file_location(name,base.parent/dir/"verify_results.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
v639=load("v639","native_scope_role_crossover_v639")
v631=load("v631","native_margin_slab_v631")
def cohort(rows):
    out={}
    for p in ("U-","amb-","newU-","newAmb-"):
        r=[x for x in rows if x["case_id"].startswith(p)];out[p]=dict(total=len(r),correct=sum(x["completed_correct"] for x in r),learned_eos=sum(x["learned_eos"] for x in r),immediate_eos=sum(x["immediate_eos"] for x in r),wrong_nonempty=sum(not x["completed_correct"] and not x["empty"] for x in r))
    return out
def verify(path):
    d=json.loads(path.read_text());out=v631.verify(path)
    if d["status"].startswith("held_A_gate"):return out
    r=d["coupled_arms"]["slab_1"];p=r["B4_retention_protocol"];trace=r["B4_source_trace"];cal=d["evidence_calibration"]
    observed={str(x["key"][0]):x["version"] for label in ("A","B") for x in d[label+"_source_observations"]}
    if not p["scope_test"] or not p["replication_test"] or not p["source_only"] or p["heldout_used_for_choice"] or p["learned_target_selection"]:
        raise ValueError("unqualified fixed source experiment")
    if cal["answer_used"] or cal["heldout_used"] or cal["forced_output"] or cal["active_source_heads"]!=observed:
        raise ValueError("invalid input-only active source calibration")
    if {x["key"]:x["head"] for x in cal["role_receipts"]}!=observed or cal["cue_norm"]<=0:
        raise ValueError("source head or cue geometry mismatch")
    if p["B4_W_sha"]!=r["B4"]["final_W_sha256"] or p["weights"]["projector"]!=p["B4_W_sha"] or p["source"]!=d["coupled_protocol"]["source_pin"]:
        raise ValueError("B4 owner provenance failure")
    out["B4_source"]=v631.trace(trace,path,p["B4_W_sha"])
    if p["source_rows"]!=trace["rows"] or not trace["training_only"]:raise ValueError("source row count")
    if set(observed)!={"113","114","115","116","117","118","27","28","34","36","37","38"}:
        raise ValueError("unexpected independent source identity inventory")
    if len(d["B_source_observations"])!=6 or any(x["url"]!="https://list.iupac.org/reports/periodic_table/IUPAC_Periodic_Table-1May13.pdf" for x in d["B_source_provenance"]):
        raise ValueError("unqualified primary source inventory")
    scope_trace=r["B4_scope_source_trace"]
    out["B4_scope_source"]=v631.trace(scope_trace,path,p["B4_W_sha"])
    if p["scope_source_rows"]!=scope_trace["rows"] or not scope_trace["training_only"]:
        raise ValueError("unqualified scope source rows")
    if len(set(p["scope_source_prompt_inventory"]))!=len(p["scope_source_prompt_inventory"]) or len(p["scope_source_prompt_inventory"])!=len(scope_trace["receipts"]):
        raise ValueError("unqualified scope prompt inventory")
    if set(p["scope_source_prompt_inventory"])&{a["prompt"] for a in d["A_heldout"]+d["B_heldout"]}:
        raise ValueError("protected source/heldout overlap")
    out["B4_scope_source"].update(positive_content=p["scope_positive_content_rows"],positive_role=p["scope_positive_role_rows"],role_counts=scope_trace["role_counts"])
    if d["coupled_protocol"]["transaction_mode"]!="compact" or d["coupled_protocol"]["preview_mode"]!="exact_summary":
        raise ValueError("wrong exact transaction mode")
    out["mixed_scope"]={};orders=[]
    for name in ("mixed_stock","mixed_canonical","mixed_scope"):
        m=r[name];z=v631.stage(m,r["blend"],d["vocab_count"])
        if not m["B4_anchor_restored"] or max(m["B4_source_floor"].values())>2e-6:
            raise ValueError("B4 source floor failure")
        if z["protected_rows"]!=d["wide_trace"]["rows"]+r["dynamic_trace"]["rows"]+trace["rows"]+(scope_trace["rows"] if name=="mixed_scope" else 0):
            raise ValueError("guard inventory mismatch")
        if name=="mixed_scope" and max(m["B4_scope_floor"].values())>2e-6:
            raise ValueError("scope-conditioned source floor breach")
        pairs=m["replay"][0]["pair_receipts"]
        if len(m["replay"])!=1 or len(pairs)!=p["mixed_visits"]:raise ValueError("matched visit count")
        orders.append([(x["source"],x["pair_id"]) for x in pairs])
        counts=m["training_evidence_counts"]
        if (name=="mixed_stock" and counts) or (name!="mixed_stock" and not counts):raise ValueError("unqualified actual cue training receipts")
        z.update(original_U=cohort(m["result"]["U"]["rows"]),B4_source_floor=m["B4_source_floor"],B4_scope_floor=m["B4_scope_floor"],training_evidence_counts=counts)
        for k,variant in (("role_crossover","scoped"),("evidence_crossover","evidence")):
            c=m[k]
            if not(c["exact_owner_restored"] and c["original_raw_parity"] and c["variant"]==variant) or c["weights"]["projector"]!=m["final_W_sha256"] or c["source"]!=p["source"]:
                raise ValueError("fixed-W cue rollback failure")
            for group,original in m["result"].items():
                if original["rows"]!=c["original_repeat"][group]["rows"] or [a["case_id"] for a in original["rows"]]!=[a["case_id"] for a in c["guarded"][group]["rows"]]:
                    raise ValueError("fixed-W evaluation drift")
            z[variant]=dict(result=v631.outcome(c["guarded"]),U=cohort(c["guarded"]["U"]["rows"]),
                            Bpairs=v639.summarize(c["guarded"]["B"]["rows"],d["scope_bag_audit"]),
                            evidence_counts={g:v["role_resolution_counts"] for g,v in c["guarded"].items()})
        out["mixed_scope"][name]=z
    if not all(x==orders[0] for x in orders) or [x[0] for x in orders[0]]!=["IUPAC:replay"]*12+["research:refusal_input_lesson"]*10:
        raise ValueError("matched U-last order mismatch")
    a=out["mixed_scope"]["mixed_stock"]["scoped"]
    c=out["mixed_scope"]["mixed_scope"]["evidence"]
    out["joint_delta"]={g:c["result"][g]["correct"]-a["result"][g]["correct"] for g in ("A","B","U")}
    out["stock_vs_joint"]={g:(a["result"][g]["correct"],c["result"][g]["correct"]) for g in ("A","B","U")}
    out["joint_gate"]=(c["result"]["A"]["correct"]==d["A_gate_required"] and out["joint_delta"]["B"]>=0 and out["joint_delta"]["U"]>0)
    out["stock_A_retained"]=(a["result"]["A"]["correct"]==d["A_gate_required"])
    out["joint_A_retained"]=(c["result"]["A"]["correct"]==d["A_gate_required"])
    return out
if __name__=="__main__":
 print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
