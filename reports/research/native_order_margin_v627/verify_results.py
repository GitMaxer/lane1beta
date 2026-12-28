"""Recompute V627 heldout outcomes, dynamic role margins and source receipts."""
from pathlib import Path
import json,sys,statistics
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_selective_behavior_audit import summarize_behavior,summarize_stage

def outcome(result):
    out={}
    for k,v in result.items():
        first=[r["raw_decisions"][0]["raw_eos"]["eos_margin"] for r in v["rows"]
               if r["raw_decisions"] and r["raw_decisions"][0]["raw_eos"]["available"]]
        out[k]=dict(behavior=summarize_behavior(v),first_eos_rows=len(first),
                   median_first_raw_eos_margin=statistics.median(first) if first else None,
                   exact_answers=v["completed_correct"],
                   eventful_immediate_eos=sum(r["immediate_eos"] and r["learned_eos"] and r["eventless_decisions"]==0 for r in v["rows"]))
    return out

def role_audit(rows):
    roles={"CONTINUE":[],"STOP":[]};guard_caps=0;dynamic_limited=0;max_shortfall=0.
    for r in rows:
        l=r.get("local")
        if not l:continue
        roles[l["role"]].append(l)
        if l.get("multi_plan"):guard_caps+=l["multi_plan"].get("dynamic_caps_tightened",0)
        for w in l["orthogonal_rows"]:
            dynamic_limited+=bool(w.get("dynamic_limited"))
            max_shortfall=max(max_shortfall,w.get("dynamic_floor_shortfall",0.))
    out=dict(dynamic_plan_caps_tightened=guard_caps,dynamic_limited_writes=dynamic_limited,dynamic_max_shortfall=max_shortfall)
    for role,ls in roles.items():
        out[role]=dict(events=len(ls),eos_writes=sum(w["changed"] for l in ls for w in l["orthogonal_rows"] if w["column"]==l["eos"]),
            role_margin_after_median=statistics.median(l["role_margin_after"] for l in ls) if ls else None,
            content_margin_after_median=statistics.median(l["content_margin_after"] for l in ls) if ls and role=="CONTINUE" else None)
    return out

def verify_stage(stage,vocab):
    r=summarize_stage(stage);cert=stage["certificate"]
    if cert["full_old_score_max_abs_drift"]>2e-6:raise ValueError("fixed score protection failed")
    if len(stage["audit"]["changed_columns"])+stage["audit"]["untouched_columns_exact"]!=vocab:
        raise ValueError("untouched inventory invalid")
    if r["actual_native_scored_updates"]!=sum(x["native_updated"] for x in stage["local_receipts"]):
        raise ValueError("native credit mismatch")
    if stage.get("dynamic_guard"):
        if cert["dynamic_rows"]<=0 or max(cert["dynamic_content_floor_shortfall"],cert["dynamic_role_floor_shortfall"],cert["dynamic_max_shortfall"])>2e-6:
            raise ValueError("dynamic role margin certificate failure")
    return dict(outcome=outcome(stage["result"]),replay_ticks=r["physical_replay_ticks"],scored_updates=r["actual_native_scored_updates"],
                column_writes=r["actual_local_column_writes"],role_audit=role_audit(stage["local_receipts"]),
                certificate=cert,audit=stage["audit"],final_W_sha256=stage["final_W_sha256"],EOS_sha256=stage["EOS_sha256"],
                EOS_delta_norm=stage.get("EOS_delta_norm"),original_score_max_abs_drift=stage.get("original_score_max_abs_drift"))
def verify(path):
    d=json.loads(path.read_text())
    if d["status"].startswith("held_A_gate"):
        return dict(seed=d["seed"],status=d["status"],A_initial=d.get("A_pre",{}).get("completed_correct"),
                    A_open=d.get("A_pre_open",{}).get("completed_correct"),B_learned=False,seconds=d.get("seconds"))
    if not (d["status"]=="complete" and not d["release_permitted"] and d["order_anchor_restored"]
            and d["B4_anchor_restored"] and d["post_B_anchor_restored"] and d["A_weight_sha256"]==d["B_post_weight_sha256"]):
        raise ValueError("unqualified native result")
    proto=d["order_protocol"];conditions={c["name"]:c for c in proto["conditions"]}
    mixed=conditions["AB_then_U"]
    for k,c in conditions.items():
        if sorted(c["lesson_ids"])!=sorted(mixed["lesson_ids"]) or len(c["lesson_ids"])!=22:
            raise ValueError("matched lesson inventory drift")
    out=dict(seed=d["seed"],status=d["status"],initial_anchor=proto["initial_anchor"],source_memory_sha=proto["source_memory_sha"],
             source_B_ticks=d["B_training_ticks"],vocab=d["vocab_count"],owner_restored=True,new_B=proto["new_B"],archives={},arms={})
    for key,receipts,pin in (("A_pre_feature_archive",d["A_pre_capture_receipts"],d["A_pre_feature_archive"]["source_anchor_W_sha256"]),
                            ("wide_source_archive",d["wide_source_trace"]["receipts"],d["B_post_weight_sha256"]),
                            ("dynamic_B4_archive",d["dynamic_B4_trace"]["receipts"],d["B4"]["final_W_sha256"])):
        m=d[key]
        x,y=load_teacher_features(path.parent/m["file"],m,receipts,expected_anchor_sha256=pin,expected_archive_sha256=m["sha256"])
        out["archives"][key]=dict(shape=list(x.shape),sha256=m["sha256"],source_W=pin)
    positions=[r for rec in d["wide_source_trace"]["receipts"] for r in rec["positions"]]
    out["post_source"]=dict(outcome=outcome(d["arms"]["native_B"]),projector_exact_unchanged=d["A_weight_sha256"]==d["B_post_weight_sha256"],
        wide_eventful_content=sum(r["eventful"] and r["target"]!=50256 for r in positions),
        wide_eventful_stop=sum(r["eventful"] and r["target"]==50256 for r in positions),
        wide_eventless_content=sum(not r["eventful"] and r["target"]!=50256 for r in positions),
        wide_eventless_stop=sum(not r["eventful"] and r["target"]==50256 for r in positions))
    out["B4"]=verify_stage(d["B4"],d["vocab_count"])
    for a,v in d["order_arms"].items():
        if v["same_owner_anchor"]!=d["B4"]["owner_anchor"] or v["original_score_max_abs_drift"]>2e-6:
            raise ValueError("branch anchor/protection drift")
        if len(v["replay"][0]["pair_receipts"])!=22 or v["dynamic_guard"]!=conditions[a]["dynamic_guard"]:
            raise ValueError("actual visit/guard mismatch")
        out["arms"][a]=verify_stage(v,d["vocab_count"])
    return out
if __name__=="__main__":
    base=Path(__file__).resolve().parent
    print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
