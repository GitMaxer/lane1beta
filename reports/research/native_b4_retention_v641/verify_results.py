"""Recompute source and paired-generation receipts for matched B4 fork."""
import importlib.util,json
from pathlib import Path
base=Path(__file__).resolve().parent
def load(name,dir):
    spec=importlib.util.spec_from_file_location(name,base.parent/dir/"verify_results.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
v639=load("v639","native_scope_role_crossover_v639")
v631=load("v631","native_margin_slab_v631")
def verify(path):
    out=v639.verify(path);d=json.loads(path.read_text())
    if d["status"].startswith("held_A_gate"):return out
    r=d["coupled_arms"]["slab_1"]
    p=r["B4_retention_protocol"];trace=r["B4_source_trace"]
    if not p["source_only"] or p["heldout_used_for_choice"] or p["learned_target_selection"]:
        raise ValueError("unqualified source inventory")
    if p["B4_W_sha"]!=r["B4"]["final_W_sha256"] or p["weights"]["projector"]!=p["B4_W_sha"] or p["source"]!=d["coupled_protocol"]["source_pin"]:
        raise ValueError("B4 owner provenance failure")
    if len(set(p["source_prompt_inventory"]))!=len(p["source_prompt_inventory"]) or len(p["source_prompt_inventory"])!=len(trace["receipts"]):
        raise ValueError("source prompt inventory mismatch")
    out["B4_source"]=v631.trace(trace,path,p["B4_W_sha"])
    if p["source_rows"]!=trace["rows"] or not trace["training_only"]:raise ValueError("source row count")
    out["B4_source"].update(positive_content=p["source_positive_content_rows"],positive_role=p["source_positive_role_rows"])
    out["B4_mixed_retention"]={}
    visits=None
    for name in ("mixed","mixed_B_protected"):
        m=r[name];c=m["role_crossover"]
        z=v631.stage(m,r["blend"],d["vocab_count"])
        if not (m["B4_anchor_restored"] and c["exact_owner_restored"] and c["original_raw_parity"] and c["variant"]=="scoped"):
            raise ValueError("rollback failure")
        if c["weights"]["projector"]!=m["final_W_sha256"] or c["source"]!=p["source"]:
            raise ValueError("crossover pin mismatch")
        if name=="mixed_B_protected" and max(m["B4_source_floor"].values())>2e-6:
            raise ValueError("B4 source floor failure")
        if z["protected_rows"]!=d["wide_trace"]["rows"]+r["dynamic_trace"]["rows"]+(trace["rows"] if name=="mixed_B_protected" else 0):
            raise ValueError("guard inventory mismatch")
        v=[tuple(q["pair_id"] for q in wave["pair_receipts"]) for wave in m["replay"]]
        if len(v)!=1 or len(v[0])!=p["mixed_visits"]:raise ValueError("mixed visit count")
        if visits is None:visits=v
        elif v!=visits:raise ValueError("mixed visitation drift")
        for group,original in m["result"].items():
            if original["rows"]!=c["original_repeat"][group]["rows"] or [a["case_id"] for a in original["rows"]]!=[a["case_id"] for a in c["guarded"][group]["rows"]]:
                raise ValueError("fixed-W evaluation drift")
        z.update(B4_source_floor=m["B4_source_floor"],scoped=v631.outcome(c["guarded"]),original_pairs=v639.summarize(m["result"]["B"]["rows"],d["scope_bag_audit"]),
                 scoped_pairs=v639.summarize(c["guarded"]["B"]["rows"],d["scope_bag_audit"]))
        out["B4_mixed_retention"][name]=z
    old=json.loads((base.parent/"native_scope_role_crossover_v639"/path.name).read_text())["coupled_arms"]["slab_1"]
    out["V639_baseline_parity"]={s:dict(W=old[s]["final_W_sha256"]==r[s]["final_W_sha256"],
        original=old[s]["result"]==r[s]["result"],scoped=old[s]["role_crossover"]["guarded"]==r[s]["role_crossover"]["guarded"]) for s in ("B4","mixed")}
    if not all(all(x.values()) for x in out["V639_baseline_parity"].values()):
        raise ValueError("V639 baseline parity failure")
    return out
if __name__=="__main__":
    print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
