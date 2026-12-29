"""Audit shared post-AB owner, matched U visits and current source floors."""
import importlib.util,json
from pathlib import Path
base=Path(__file__).resolve().parent
def load(name,dir):
    spec=importlib.util.spec_from_file_location(name,base.parent/dir/"verify_results.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
v631=load("v631","native_margin_slab_v631");v639=load("v639","native_scope_role_crossover_v639")
def verify(path):
    d=json.loads(path.read_text());out=v631.verify(path)
    if d["status"].startswith("held_A_gate"):return out
    r=d["coupled_arms"]["slab_1"];p=r["B4_retention_protocol"];q=r["dynamic_post_AB_protocol"]
    if not q["source_only"] or not q["same_source_inventory_new_physiological_state"] or q["heldout_used_for_choice"] or not r["B4_anchor_restored"]:
        raise ValueError("unqualified post-AB source fork")
    if q["W_sha"]!=r["split_AB"]["final_W_sha256"] or q["weights"]["projector"]!=q["W_sha"] or q["source"]!=p["source"] or q["source"]!=d["coupled_protocol"]["source_pin"]:
        raise ValueError("post-AB owner pin mismatch")
    trace=r["post_AB_current_trace"];btrace=r["B4_source_trace"]
    if not trace["training_only"] or q["actual_rows"]!=trace["rows"]:raise ValueError("current trace row qualification")
    if set(q["source_prompts"])&{a["prompt"] for a in d["A_heldout"]+d["B_heldout"]}:raise ValueError("held source prompt overlap")
    old_a=[(a["key"],a["source_record_sha256"]) for a in d["wide_trace"]["receipts"]]
    new_a=[(a["key"].removeprefix("A-current-"),a["source_record_sha256"]) for a in trace["receipts"] if a["key"].startswith("A-current-")]
    old_b=[(a["key"].removesuffix("-source"),a["source_record_sha256"]) for a in btrace["receipts"]]
    new_b=[(a["key"].removeprefix("B-current-"),a["source_record_sha256"]) for a in trace["receipts"] if a["key"].startswith("B-current-")]
    if old_a!=new_a or old_b!=new_b:raise ValueError("different source inventory in new physical state")
    out["post_AB_trace"]=v631.trace(trace,path,q["W_sha"])
    out["post_AB_trace"].update(positive_content=q["positive_content_rows"],positive_role=q["positive_role_rows"])
    out["B4_B_trace"]=v631.trace(btrace,path,p["B4_W_sha"])
    out["stages"]={};old=json.loads((base.parent/"native_source_cue_replication_v650"/path.name).read_text())["coupled_arms"]["slab_1"]
    oldvisits=[x["pair_id"] for x in old["mixed_stock"]["replay"][0]["pair_receipts"]]
    for name in ("split_AB","U_fixed","U_dynamic"):
        m=r[name];c=m["role_crossover"];z=v631.stage(m,r["blend"],d["vocab_count"])
        if max(m["B4_source_floor"].values())>2e-6 or not (c["exact_owner_restored"] and c["original_raw_parity"] and c["variant"]=="scoped") or c["weights"]["projector"]!=m["final_W_sha256"] or c["source"]!=p["source"]:
            raise ValueError("source floor/owner rollback failed")
        if name!="split_AB" and not m["AB_anchor_restored"]:raise ValueError("postAB restore failed")
        if name=="U_dynamic" and max(m["post_AB_current_floor"].values())>2e-6:raise ValueError("current source floor failed")
        expected_rows=d["wide_trace"]["rows"]+r["dynamic_trace"]["rows"]+btrace["rows"]+(trace["rows"] if name=="U_dynamic" else 0)
        if z["protected_rows"]!=expected_rows:raise ValueError("guard source inventory")
        visits=[x["pair_id"] for x in m["replay"][0]["pair_receipts"]]
        expected=oldvisits[:12] if name=="split_AB" else oldvisits[12:]
        if len(m["replay"])!=1 or visits!=expected:raise ValueError("actual matched lesson ID/order differs")
        for g,v in m["result"].items():
            if v["rows"]!=c["original_repeat"][g]["rows"]:raise ValueError("raw restore parity")
        z.update(scoped=v631.outcome(c["guarded"]),Bpairs=v639.summarize(c["guarded"]["B"]["rows"],d["scope_bag_audit"]),
                 source_floor=m["B4_source_floor"],post_AB_current_floor=m.get("post_AB_current_floor"))
        out["stages"][name]=z
    b4=r["B4"];prior=old["B4"]
    out["V650_B4_parity"]=dict(W=b4["final_W_sha256"]==prior["final_W_sha256"],raw=b4["result"]==prior["result"],
        scoped=all(b4["role_crossover"]["guarded"][g]["rows"]==v["rows"] for g,v in prior["role_crossover"]["guarded"].items()),credits=b4["local_receipts"]==prior["local_receipts"],replay=b4["replay"]==prior["replay"])
    if not all(out["V650_B4_parity"].values()):raise ValueError("B4 historical exact parity failed")
    out["A_B_U"]={name:{g:v["correct"] for g,v in z["scoped"].items()} for name,z in out["stages"].items()}
    return out
if __name__=="__main__":print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
