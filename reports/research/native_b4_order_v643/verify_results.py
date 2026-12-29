"""Audit same-source order crossover and actual native exact-summary parity."""
import importlib.util,json
from pathlib import Path
base=Path(__file__).resolve().parent
def load(name,dir):
    spec=importlib.util.spec_from_file_location(name,base.parent/dir/"verify_results.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
v639=load("v639","native_scope_role_crossover_v639")
v631=load("v631","native_margin_slab_v631")
def verify(path):
    d=json.loads(path.read_text());out=v631.verify(path)
    if d["status"].startswith("held_A_gate"):return out
    r=d["coupled_arms"]["slab_1"];p=r["B4_retention_protocol"];trace=r["B4_source_trace"]
    if not p["ordering_test"] or not p["source_only"] or p["heldout_used_for_choice"] or p["learned_target_selection"]:
        raise ValueError("unqualified fixed source order experiment")
    if p["B4_W_sha"]!=r["B4"]["final_W_sha256"] or p["weights"]["projector"]!=p["B4_W_sha"] or p["source"]!=d["coupled_protocol"]["source_pin"]:
        raise ValueError("B4 owner provenance failure")
    if d["coupled_protocol"]["preview_mode"]!="exact_summary":raise ValueError("wrong preview mode")
    out["B4_source"]=v631.trace(trace,path,p["B4_W_sha"])
    if p["source_rows"]!=trace["rows"] or not trace["training_only"]:raise ValueError("source row count")
    out["B4_order"]={}
    orders={}
    prior=json.loads((base.parent/"native_b4_retention_v641"/path.name).read_text())["coupled_arms"]["slab_1"]
    oldp=prior["B4_retention_protocol"]
    out["V641_B4_anchor_parity"]={k:p[k]==oldp[k] for k in ("anchor","snapshot_sha","weights","source","B4_W_sha","source_floor_sha","source_rows")}
    # Separate fresh process owner identity from actual same-owner fork.
    # Previous run already differed in complete pre-training snapshot digest;
    # all physical trace positions and weight/source pins must still match.
    if not all(out["V641_B4_anchor_parity"][k] for k in ("weights","source","B4_W_sha","source_floor_sha","source_rows")):
        raise ValueError("historical B4 weight/source geometry mismatch")
    out["V641_trace_position_parity"]={k:[x["positions"] for x in r[k]["receipts"]]==[x["positions"] for x in prior[k]["receipts"]] for k in ("dynamic_trace","B4_source_trace")}
    if not all(out["V641_trace_position_parity"].values()):raise ValueError("physical capture positions mismatch")
    for name in ("B4","mixed_U_first","mixed_U_last"):
        m=r[name];c=m["role_crossover"];z=v631.stage(m,r["blend"],d["vocab_count"])
        if not (c["exact_owner_restored"] and c["original_raw_parity"] and c["variant"]=="scoped"):
            raise ValueError("rollback failure")
        if c["weights"]["projector"]!=m["final_W_sha256"] or c["source"]!=p["source"]:
            raise ValueError("crossover pin mismatch")
        if name!="B4":
            if not m["B4_anchor_restored"] or max(m["B4_source_floor"].values())>2e-6:
                raise ValueError("B4 source floor failure")
            if z["protected_rows"]!=d["wide_trace"]["rows"]+r["dynamic_trace"]["rows"]+trace["rows"]:
                raise ValueError("guard inventory mismatch")
            v=m["replay"][0]["pair_receipts"]
            if len(m["replay"])!=1 or len(v)!=p["mixed_visits"]:raise ValueError("matched visit count")
            orders[name]=[(q["source"],q["pair_id"]) for q in v]
        for group,original in m["result"].items():
            if original["rows"]!=c["original_repeat"][group]["rows"] or [a["case_id"] for a in original["rows"]]!=[a["case_id"] for a in c["guarded"][group]["rows"]]:
                raise ValueError("fixed-W evaluation drift")
        z.update(B4_source_floor=m.get("B4_source_floor"),scoped=v631.outcome(c["guarded"]),original_pairs=v639.summarize(m["result"]["B"]["rows"],d["scope_bag_audit"]),
                 scoped_pairs=v639.summarize(c["guarded"]["B"]["rows"],d["scope_bag_audit"]))
        out["B4_order"][name]=z
    is_U=lambda x:x[0]=="research:refusal_input_lesson"
    a=orders["mixed_U_first"];b=orders["mixed_U_last"]
    U=[x for x in a if is_U(x)];AB=[x for x in a if not is_U(x)]
    if not U or not AB or a!=U+AB or b!=AB+U:raise ValueError("not a matched block order policy")
    out["V641_preview_parity"]={}
    for s,old in (("B4","B4"),("mixed_U_first","mixed_B_protected")):
        m=r[s];v=prior[old]
        out["V641_preview_parity"][s]=dict(W=v["final_W_sha256"]==m["final_W_sha256"],original=v["result"]==m["result"],
            scoped=v["role_crossover"]["guarded"]==m["role_crossover"]["guarded"],
            native_credit=v["local_receipts"]==m["local_receipts"],replay=v["replay"]==m["replay"])
    if not all(all(x.values()) for x in out["V641_preview_parity"].values()):
        raise ValueError("exact-summary native preview parity failure")
    return out
if __name__=="__main__":
 print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
