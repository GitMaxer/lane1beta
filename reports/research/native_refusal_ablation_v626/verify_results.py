"""Recompute V626 panel metrics and verify exact training/accounting contracts."""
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

def eos_credit(stage):
    count=dict(STOP=0,CONTINUE=0);writes=dict(STOP=0,CONTINUE=0);applied=dict(STOP=0.,CONTINUE=0.)
    for r in stage["local_receipts"]:
        l=r.get("local")
        if not l:continue
        role=l["role"];count[role]+=1
        for w in l["orthogonal_rows"]:
            if w["column"]==l["eos"]:
                writes[role]+=w["changed"];applied[role]+=w["applied_step"]
    return dict(scored_by_role=count,actual_eos_writes=writes,applied_eos_step_magnitude=applied)

def verify_stage(stage,vocab):
    r=summarize_stage(stage)
    if stage["certificate"]["full_old_score_max_abs_drift"]>2e-6:raise ValueError("fixed score protection failed")
    if len(stage["audit"]["changed_columns"])+stage["audit"]["untouched_columns_exact"]!=vocab:
        raise ValueError("exact untouched inventory drift")
    if r["actual_native_scored_updates"]!=sum(x["native_updated"] for x in stage["local_receipts"]):
        raise ValueError("actual native credit counts differ")
    return dict(outcome=outcome(stage["result"]),replay_ticks=r["physical_replay_ticks"],
                scored_updates=r["actual_native_scored_updates"],column_writes=r["actual_local_column_writes"],eos_credit=eos_credit(stage),
                certificate=stage["certificate"],audit=stage["audit"],final_W_sha256=stage["final_W_sha256"],
                EOS_sha256=stage["EOS_sha256"])

def verify(path):
    d=json.loads(path.read_text())
    if not (d["status"]=="complete" and not d["release_permitted"] and d["ablation_anchor_restored"]
            and d["post_B_anchor_restored"] and d["A_weight_sha256"]==d["B_post_weight_sha256"]):
        raise ValueError("unqualified native result")
    proto=d["ablation_protocol"];conditions={c["name"]:c for c in proto["conditions"]}
    mixed=conditions["AB_then_U"]
    if mixed["lesson_ids"]!=conditions["AB_then_U_frozen_EOS"]["lesson_ids"] or sorted(mixed["lesson_ids"])!=sorted(conditions["U_then_AB"]["lesson_ids"]):
        raise ValueError("matched lesson inventory drift")
    if mixed["lesson_ids"]!=conditions["AB_only"]["lesson_ids"]+conditions["U_only"]["lesson_ids"]:
        raise ValueError("separate lesson inventory drift")
    out=dict(seed=d["seed"],initial_anchor=proto["initial_anchor"],source_memory_sha=proto["source_memory_sha"],
             source_B_ticks=d["B_training_ticks"],vocab=d["vocab_count"],owner_restored=True,archives={},panels={})
    for key,receipts in (("A_pre_feature_archive",d["A_pre_capture_receipts"]),
                         ("base_archive",d["base_trace"]["receipts"]),("wide_archive",d["wide_trace"]["receipts"])):
        m=d[key]
        pin=m["source_anchor_W_sha256"] if key.startswith("A_pre") else d["B_post_weight_sha256"]
        x,y=load_teacher_features(path.parent/m["file"],m,receipts,expected_anchor_sha256=pin,expected_archive_sha256=m["sha256"])
        out["archives"][key]=dict(shape=list(x.shape),sha256=m["sha256"],source_W=pin)
    for span,p in d["panels"].items():
        if not p["B4_anchor_restored"]:raise ValueError("B4 owner not restored")
        baseline=verify_stage(p["B4"],d["vocab_count"])
        panel=dict(protected_rows=p["protected_rows"],B4=baseline,arms={},counterfactuals={},B4_anchor=p["B4"]["owner_anchor"])
        for a,v in p["arms"].items():
            if v["same_owner_anchor"]!=p["B4"]["owner_anchor"] or v["original_score_max_abs_drift"]>2e-6:raise ValueError("branch anchor/protection drift")
            if a=="AB_then_U_frozen_EOS" and (v["EOS_sha256"]!=p["B4"]["EOS_sha256"] or any(x.get("local") and
                    (x["local"]["eos_step"]!=0 or not x["local"]["freeze_eos"]) for x in v["local_receipts"])):
                raise ValueError("EOS freeze branch mismatch")
            if len(v["replay"][0]["pair_receipts"])!=conditions[a]["pairs"]:
                raise ValueError("actual pair visit count changed")
            row=verify_stage(v,d["vocab_count"]);row.update(original_score_max_abs_drift=v["original_score_max_abs_drift"],
                EOS_delta_norm=v["EOS_delta_norm"],pairs=conditions[a]["pairs"],freeze_eos=conditions[a]["freeze_eos"])
            panel["arms"][a]=row
        for n,v in p["counterfactuals"].items():
            if not v["owner_restored"]:raise ValueError("counterfactual rollback failed")
            panel["counterfactuals"][n]=dict(outcome=outcome(v["result"]),owner_restored=True)
        assert p["counterfactuals"]["final_with_B4_EOS"]["source_eos_sha256"]==p["B4"]["EOS_sha256"]
        assert p["counterfactuals"]["B4_with_final_EOS"]["source_eos_sha256"]==p["arms"]["AB_then_U"]["EOS_sha256"]
        assert p["counterfactuals"]["final_with_B4_W"]["source_W_sha256"]==p["B4"]["final_W_sha256"]
        out["panels"][span]=panel
    return out
if __name__=="__main__":
    base=Path(__file__).resolve().parent
    print(json.dumps({str(seed):verify(base/f"seed-{seed}.json") for seed in (6091,6093)},indent=2,ensure_ascii=False))
