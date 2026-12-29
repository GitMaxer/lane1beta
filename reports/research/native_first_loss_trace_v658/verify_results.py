"""Audit source-only actual wave prefix observations and first-loss transitions."""
import importlib.util,json,hashlib,sys
from pathlib import Path
base=Path(__file__).resolve().parent
def load(name,dir):
    spec=importlib.util.spec_from_file_location(name,base.parent/dir/"verify_results.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
v631=load("v631","native_margin_slab_v631")
from tools.probes.deep_research.native_source_state_admission import eventful_keys
def verify(path,allow_diagnostic=False):
    d=json.loads(path.read_text())
    if d["status"]=="complete":
        out=v631.verify(path)
    else:
        if not allow_diagnostic:raise ValueError("final storage owner not restored; no qualified native result")
        f=json.loads((base/"RUN_STATUS.json").read_text())
        if f["exit_code"]!=1 or f["raw_sha256"]!=hashlib.sha256(path.read_bytes()).hexdigest() or f["root_anchor_restored"] or f["release_permitted"] or f["error"]!="RuntimeError: post-storage exact rollback failed":
            raise ValueError("unqualified partial diagnostic run receipt")
        out=dict(seed=d["seed"],status="diagnostic_only_final_storage_restore_failed",release_permitted=False,
            raw_run_status=f["raw_status"],root_anchor_restored=False,recorded_failure=f["error"])
    if d["status"].startswith("held_A_gate"):return out
    r=d["coupled_arms"]["slab_1"];q=r["prefix_trace_protocol"];rows=r["prefix_trace"];m=r["U_dynamic"]
    if allow_diagnostic and d["status"]!="complete":
        out["partial_verified_stages"]={s:v631.stage(r[s],r["blend"],d["vocab_count"]) for s in ("B4","split_AB","U_dynamic")}
        v631.trace(d["wide_trace"],path,d["B_post_weight_sha256"])
        v631.trace(r["dynamic_trace"],path,r["B4"]["final_W_sha256"])
        v631.trace(r["B4_source_trace"],path,r["B4"]["final_W_sha256"])
        v631.trace(r["post_AB_current_trace"],path,r["split_AB"]["final_W_sha256"])
    if not q["source_only"] or q["heldout_used_for_choice"] or not q["actual_wave_pair_boundaries"] or not (m["prefix_final_restored"] and m["AB_anchor_restored"] and r["B4_anchor_restored"]):
        raise ValueError("unqualified actual pair-boundary trace")
    if len(rows)!=q["prefix_count"] or q["prefix_count"]!=11 or q["snapshot_bytes"]>q["max_snapshot_bytes"] or [a["prefix"] for a in rows]!=list(range(11)):
        raise ValueError("bounded prefix inventory mismatch")
    old=json.loads((base.parent/"native_dynamic_state_source_guard_v655"/path.name).read_text())["coupled_arms"]["slab_1"]
    out["V655_instrumented_parity"]={}
    for s in ("B4","split_AB","U_dynamic"):
        a,b=r[s],old[s]
        out["V655_instrumented_parity"][s]=dict(W=a["final_W_sha256"]==b["final_W_sha256"],raw=all(a["result"][g]["rows"]==v["rows"] for g,v in b["result"].items()),
            scoped=all(a["role_crossover"]["guarded"][g]["rows"]==v["rows"] for g,v in b["role_crossover"]["guarded"].items()),credits=a["local_receipts"]==b["local_receipts"],replay=a["replay"]==b["replay"])
    if not all(all(x.values()) for x in out["V655_instrumented_parity"].values()):raise ValueError("instrumented wave parity failed")
    counts=[];out["source_prefixes"]=[];transitions=[]
    for i,a in enumerate(rows):
        if not a["exact_prefix_restored"] or a["source"]!=q.get("source",r["dynamic_post_AB_protocol"]["source"]):raise ValueError("prefix source/rollback mismatch")
        if i<10:
            b=a["boundary"]
            if b["prefix"]!=i or b["pair_index"]!=i or b["snapshot_sha"]!=a["snapshot_sha"]:raise ValueError("prefix boundary pin mismatch")
            counts.append(b["total_pairs_trained"])
        elif a["boundary"] is not None or a["snapshot_sha"]!=q["final_snapshot_sha"] or a["weights"]["projector"]!=m["final_W_sha256"]:
            raise ValueError("final prefix owner pin mismatch")
        t=a["trace"];v631.trace(t,path,a["weights"]["projector"])
        keys=tuple(map(tuple,(x["key"] for x in a["actual_position_scores"])))
        if keys!=eventful_keys(t["receipts"]):raise ValueError("actual score/physical receipt key mismatch")
        raw=a["source_raw"]
        if len(raw["rows"])!=10 or any(not x["case_id"].startswith("source-") for x in raw["rows"]):raise ValueError("non-source probe inventory")
        out["source_prefixes"].append(dict(prefix=i,correct=raw["completed_correct"],cases=raw["case_count"],W_sha=a["weights"]["projector"],physical_ticks=t["capture_ticks"]+raw["physical_ticks"],
            eventful_rows=t["rows"]))
        if i:
            prev={x["case_id"]:x for x in rows[i-1]["source_raw"]["rows"]}
            for x in raw["rows"]:
                if prev[x["case_id"]]["completed_correct"] and not x["completed_correct"]:
                    transitions.append(dict(prefix=i,case_id=x["case_id"],previous=prev[x["case_id"]]["decision_ids"],
                        current=x["decision_ids"],previous_finish=prev[x["case_id"]]["finish_reason"],current_finish=x["finish_reason"]))
    if counts!=list(range(counts[0],counts[0]+10)) or transitions!=q["source_first_losses"]:
        raise ValueError("actual wave count or source first-loss transitions mismatch")
    out["source_first_losses"]=transitions
    out["offline_first_loss_score_matrix"]=q.get("offline_first_loss_score_matrix")
    if out["offline_first_loss_score_matrix"] and not out["offline_first_loss_score_matrix"]["not_native_generation"]:
        raise ValueError("offline hybrid misrepresented as native")
    return out
if __name__=="__main__":print(json.dumps({p.stem:verify(p,"--diagnostic-final-rollback-failure" in sys.argv) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
