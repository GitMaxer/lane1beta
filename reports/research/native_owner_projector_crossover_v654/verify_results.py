"""Audit 2x2 projector/non-projector-owner crossover, direct native raw parity."""
import importlib.util,json
from pathlib import Path
base=Path(__file__).resolve().parent
def load(name,dir):
    spec=importlib.util.spec_from_file_location(name,base.parent/dir/"verify_results.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
v631=load("v631","native_margin_slab_v631")
def verify(path):
    d=json.loads(path.read_text());out=v631.verify(path)
    if d["status"].startswith("held_A_gate"):return out
    r=d["coupled_arms"]["slab_1"];p=r["B4_retention_protocol"]
    if not p["owner_crossover_test"] or p["heldout_used_for_choice"] or not p["source_only"]:
        raise ValueError("unqualified owner crossover")
    names=[k for k in r if k.startswith("mixed_")]
    if len(names)!=1:raise ValueError("expected isolated native arm")
    arm=names[0];m=r[arm];c=m["owner_crossover"];cells=c["cells"];z=v631.stage(m,r["blend"],d["vocab_count"])
    if not c["matched_owner_restored"] or not m["B4_anchor_restored"] or max(m["B4_source_floor"].values())>2e-6:
        raise ValueError("source floor/rollback breach")
    if set(cells)!={"B4_B4","B4_mixed","mixed_B4","mixed_mixed"}:raise ValueError("incomplete 2x2")
    if c["source_pin"]!=p["source"] or c["B4_W_sha"]!=r["B4"]["final_W_sha256"] or c["mixed_W_sha"]!=m["final_W_sha256"]:
        raise ValueError("source W identity mismatch")
    out["arm"]=arm;out["cells"]={}
    for owner in ("B4","mixed"):
        a=cells[owner+"_B4"];b=cells[owner+"_mixed"]
        if a["non_projector_owner_sha"]!=b["non_projector_owner_sha"] or any(a["weights"][k]!=b["weights"][k] for k in a["weights"] if k!="projector"):
            raise ValueError("non-projector state changed during swap")
        for weight,x in (("B4",a),("mixed",b)):
            if not x["owner_restored"] or x["source"]!=c["source_pin"] or x["weights"]["projector"]!=c[weight+"_W_sha"] or x["owner"]!=owner or x["projector"]!=weight:
                raise ValueError("unqualified crossed cell")
            out["cells"][owner+"_"+weight]=dict(result=v631.outcome(x["result"]),non_projector_owner_sha=x["non_projector_owner_sha"],W_sha=x["weights"]["projector"])
    for diagonal,actual in (("B4_B4",r["B4"]),("mixed_mixed",m)):
        if any(cells[diagonal]["result"][g]["rows"]!=v["rows"] for g,v in actual["result"].items()):
            raise ValueError("native diagonal parity failure")
    old=json.loads((base.parent/"native_source_cue_replication_v650"/path.name).read_text())["coupled_arms"]["slab_1"]
    out["V650_parity"]={}
    for stage in ("B4",arm):
        a,b=r[stage],old[stage]
        out["V650_parity"][stage]=dict(W=a["final_W_sha256"]==b["final_W_sha256"],raw=all(a["result"][g]["rows"]==v["rows"] for g,v in b["result"].items()),
            scoped=all(a["role_crossover"]["guarded"][g]["rows"]==v["rows"] for g,v in b["role_crossover"]["guarded"].items()),
            credits=a["local_receipts"]==b["local_receipts"],replay=a["replay"]==b["replay"])
    if not all(all(x.values()) for x in out["V650_parity"].values()):raise ValueError("historical W/local/free generation parity failure")
    a,b,c1,e=(out["cells"][k]["result"]["A"]["correct"] for k in ("B4_B4","B4_mixed","mixed_B4","mixed_mixed"))
    out["A_matrix"]=[[a,b],[c1,e]]
    out["A_effects"]=dict(projector_at_B4=b-a,projector_at_mixed=e-c1,nonprojector_at_B4_W=c1-a,nonprojector_at_mixed_W=e-b,interaction=e-c1-b+a)
    def disposition(r):
        first=r["raw_decisions"][0] if r["raw_decisions"] else {}
        status="correct" if r["completed_correct"] else "no_first_event" if not first.get("eventful") else "immediate_eos" if r["immediate_eos"] else "wrong_nonempty" if not r["empty"] else "other_empty"
        return dict(status=status,output=r["observed_output"],learned_eos=r["learned_eos"],finish_reason=r["finish_reason"],
                    first_eventful=bool(first.get("eventful")),first_argmax=first.get("argmax"),first_eos=first.get("raw_eos"),
                    first_physical_observation=first.get("physical_observation"))
    by={k:{x["case_id"]:x for x in v["result"]["A"]["rows"]} for k,v in cells.items()}
    if any(set(x)!=set(by["B4_B4"]) for x in by.values()):raise ValueError("paired A inventory mismatch")
    out["A_case_transitions"]=[]
    for key in by["B4_B4"]:
        row={k:disposition(v[key]) for k,v in by.items()}
        out["A_case_transitions"].append(dict(case_id=key,cells=row,
            first_physical_receipt_equal_B4=row["B4_B4"]["first_physical_observation"]==row["B4_mixed"]["first_physical_observation"],
            first_physical_receipt_equal_mixed=row["mixed_B4"]["first_physical_observation"]==row["mixed_mixed"]["first_physical_observation"]))
    out["first_event_receipt_parity"]={k:sum(r["first_physical_receipt_equal_"+k] for r in out["A_case_transitions"]) for k in ("B4","mixed")}
    out["first_read_feature_equality_measured"]=False
    return out
if __name__=="__main__":
 print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
