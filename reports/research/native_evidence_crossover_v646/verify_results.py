"""Audit matched cue learning and fixed-W native evaluations (no response override)."""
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
    if not p["evidence_test"] or not p["source_only"] or p["heldout_used_for_choice"] or p["learned_target_selection"]:
        raise ValueError("unqualified fixed source experiment")
    if cal["answer_used"] or cal["heldout_used"] or cal["forced_output"] or cal["active_source_heads"]!=observed:
        raise ValueError("invalid input-only active source calibration")
    if {x["key"]:x["head"] for x in cal["role_receipts"]}!=observed or cal["cue_norm"]<=0:
        raise ValueError("source head or cue geometry mismatch")
    if p["B4_W_sha"]!=r["B4"]["final_W_sha256"] or p["weights"]["projector"]!=p["B4_W_sha"] or p["source"]!=d["coupled_protocol"]["source_pin"]:
        raise ValueError("B4 owner provenance failure")
    out["B4_source"]=v631.trace(trace,path,p["B4_W_sha"])
    if p["source_rows"]!=trace["rows"] or not trace["training_only"]:raise ValueError("source row count")
    prior=json.loads((base.parent/"native_b4_order_v643"/path.name).read_text())["coupled_arms"]["slab_1"]
    oldp=prior["B4_retention_protocol"]
    out["V643_B4_anchor_parity"]={k:p[k]==oldp[k] for k in ("anchor","snapshot_sha","weights","source","B4_W_sha","source_floor_sha","source_rows")}
    if not all(out["V643_B4_anchor_parity"][k] for k in ("weights","source","B4_W_sha","source_floor_sha","source_rows")):
        raise ValueError("historical B4 geometry mismatch")
    out["mixed_cue"]={};orders=[]
    for name in ("mixed_stock","mixed_cue"):
        m=r[name];z=v631.stage(m,r["blend"],d["vocab_count"])
        if not m["B4_anchor_restored"] or max(m["B4_source_floor"].values())>2e-6:
            raise ValueError("B4 source floor failure")
        if z["protected_rows"]!=d["wide_trace"]["rows"]+r["dynamic_trace"]["rows"]+trace["rows"]:
            raise ValueError("guard inventory mismatch")
        pairs=m["replay"][0]["pair_receipts"]
        if len(m["replay"])!=1 or len(pairs)!=p["mixed_visits"]:raise ValueError("matched visit count")
        orders.append([(x["source"],x["pair_id"]) for x in pairs])
        counts=m["training_evidence_counts"]
        if name=="mixed_stock" and counts:raise ValueError("stock cue introduced")
        z.update(original_U=cohort(m["result"]["U"]["rows"]),B4_source_floor=m["B4_source_floor"],training_evidence_counts=counts)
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
        out["mixed_cue"][name]=z
    if orders[0]!=orders[1] or [x[0] for x in orders[0]]!=["IUPAC:replay"]*12+["research:refusal_input_lesson"]*10:
        raise ValueError("matched U-last order mismatch")
    out["V643_stock_parity"]={}
    for stage,old in (("B4","B4"),("mixed_stock","mixed_U_last")):
        m=r[stage];v=prior[old]
        def shared(a,b):
            return all(a[g]["rows"]==[x for x in b[g]["rows"] if not x["case_id"].startswith(("newU-","newAmb-"))] for g in a)
        out["V643_stock_parity"][stage]=dict(W=v["final_W_sha256"]==m["final_W_sha256"],
            original=shared(v["result"],m["result"]),scoped=shared(v["role_crossover"]["guarded"],m["role_crossover"]["guarded"]),
            native_credit=v["local_receipts"]==m["local_receipts"],replay=v["replay"]==m["replay"])
    if not all(all(x.values()) for x in out["V643_stock_parity"].values()):
        raise ValueError("stock calibration parity failure")
    return out
if __name__=="__main__":
 print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
