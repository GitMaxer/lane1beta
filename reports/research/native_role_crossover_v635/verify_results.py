"""Audit fixed-W original/guarded/original-repeat actual native crossovers."""
import importlib.util,json
from pathlib import Path
base=Path(__file__).resolve().parent
prior=base.parent/"native_margin_slab_v631"/"verify_results.py"
spec=importlib.util.spec_from_file_location("v631_verify",prior);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def summarize(rows):
    groups={}
    for row in rows:
        k=row["case_id"].rsplit("-",1)[-1] if row["case_id"].startswith(("newB-","freshB-")) else "other"
        if row["case_id"].startswith("newB-"):k="dev-"+k
        if row["case_id"].startswith("freshB-"):k="new-"+k
        g=groups.setdefault(k,dict(correct=0,cases=0,eventless=0,immediate_eos=0))
        g["correct"]+=row["completed_correct"];g["cases"]+=1
        g["eventless"]+=row["eventless_decisions"]>0;g["immediate_eos"]+=row["immediate_eos"]
    return groups
def verify(path):
    d=json.loads(path.read_text())
    out=module.verify(path)
    if d["status"].startswith("held_A_gate"):return out
    cal=d["role_variant_calibration"]
    if cal["answer_used"] or cal["B_filler_used"] or cal["marker_count"]<1:raise ValueError("unqualified input-only variant")
    p=d["coupled_protocol"];r=d["coupled_arms"]["slab_1"]
    old_path=base.parent/"native_margin_slab_v631"/path.name
    old=json.loads(old_path.read_text()) if old_path.exists() else None
    out["crossover"]={}
    for stage in ("B4","mixed"):
        s=r[stage];cross=s["role_crossover"]
        if not cross["exact_owner_restored"] or not cross["original_raw_parity"]:raise ValueError("role owner rollback failure")
        if cross["weights"]["projector"]!=s["final_W_sha256"] or cross["source"]!=p["source_pin"]:raise ValueError("fixed weight/source pin mismatch")
        # Crossover pins were captured after teaching and verified unchanged
        # on both intervention and restore. Initial-to-post-training mesh
        # identity is reported separately, not conflated with fixed-W eval.
        a={"mesh_equal_initial":cross["weights"]["mesh_named_synapses"]==p["weight_pins"]["mesh_named_synapses"],
           "router_equal_initial":cross["weights"]["router"]==p["weight_pins"]["router"]}
        for group,baseline in s["result"].items():
            guarded=cross["guarded"][group];repeat=cross["original_repeat"][group]
            if baseline["rows"]!=repeat["rows"]:raise ValueError("baseline repeat rows differ")
            if [r["case_id"] for r in baseline["rows"]]!=[r["case_id"] for r in guarded["rows"]]:raise ValueError("case inventory drift")
            a[group]=dict(original=module.outcome({group:baseline})[group],guarded=module.outcome({group:guarded})[group],
                original_families=summarize(baseline["rows"]),guarded_families=summarize(guarded["rows"]),
                original_role_counts=baseline["role_resolution_counts"],guarded_role_counts=guarded["role_resolution_counts"])
        if old is not None:
            v=old["coupled_arms"]["slab_1"][stage]
            a["V631_W_parity"]=v["final_W_sha256"]==s["final_W_sha256"]
            a["V631_raw_dev_parity"]=all(v["result"][g]["rows"]==[x for x in s["result"][g]["rows"] if not x["case_id"].startswith("freshB-")] for g in ("A","B","U"))
        out["crossover"][stage]=a
    return out
if __name__=="__main__":
 print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
