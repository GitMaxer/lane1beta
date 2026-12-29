"""Recompute V629 treatment selection, real teacher archives and heldout behavior."""
from pathlib import Path
import json,sys,statistics
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.native_event_admission import EventReceipt,choose_idle_dose
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_selective_behavior_audit import summarize_behavior,summarize_stage

def outcome(r):
    return {key:dict(correct=v["completed_correct"],cases=v["case_count"],physical_ticks=v["physical_ticks"],
         first_eventful=sum(x["raw_decisions"][0]["eventful"] for x in v["rows"] if x["raw_decisions"]),
         behavior=summarize_behavior(v)) for key,v in r.items()}

def trace(t,path,w):
    pos=[p for r in t["receipts"] for p in r["positions"]]
    if t["expected"]!=len(pos) or t["rows"]!=sum(p["eventful"] for p in pos):
        raise ValueError("archive receipt coverage mismatch")
    if t["rows"]:
        m=t["archive"];x,y=load_teacher_features(path.parent/m["file"],m,t["receipts"],
          expected_anchor_sha256=w,expected_archive_sha256=m["sha256"])
        if len(y)!=t["rows"]:raise ValueError("archive row mismatch")
    return {k:t[k] for k in ("rows","expected","eventful_content","eventful_stop","capture_ticks")}

def stage(s,vocab):
    r=summarize_stage(s)
    if len(s["audit"]["changed_columns"])+s["audit"]["untouched_columns_exact"]!=vocab:
        raise ValueError("column inventory mismatch")
    if s["certificate"]["full_old_score_max_abs_drift"]>2e-6:
        raise ValueError("protected score drift")
    if r["actual_native_scored_updates"]!=sum(x["native_updated"] for x in s["local_receipts"]):
        raise ValueError("physical credit mismatch")
    for w in s["replay"]:
        if not w["memory_unchanged"]:raise ValueError("source changed")
    geometry=[x["local"]["orthogonal_geometry"] for x in s["local_receipts"] if x.get("local") and x["local"].get("orthogonal_geometry")]
    return dict(result=outcome(s["result"]),median_residual_fraction=statistics.median(g["residual_fraction"] for g in geometry) if geometry else None,
        degenerate_directions=sum(g["degenerate"] for g in geometry),replay_ticks=r["physical_replay_ticks"],
        actual_scored_updates=r["actual_native_scored_updates"],column_writes=r["actual_local_column_writes"],
        score_drift=s["certificate"]["full_old_score_max_abs_drift"],rank=s["certificate"]["rank"],
        dynamic_rows=s["certificate"].get("dynamic_rows"),W_sha256=s["final_W_sha256"])

def verify(path):
    d=json.loads(path.read_text())
    out=dict(seed=d["seed"],status=d["status"],A_initial=d.get("A_pre",{}).get("completed_correct"),
             A_open=d.get("A_pre_open",{}).get("completed_correct"),seconds=d.get("seconds"))
    if "A_pre_feature_archive" in d:
        m=d["A_pre_feature_archive"]
        x,y=load_teacher_features(path.parent/m["file"],m,d["A_pre_capture_receipts"],
            expected_anchor_sha256=m["source_anchor_W_sha256"],expected_archive_sha256=m["sha256"])
        out["initial_A_archive_rows"]=len(y)
    if d["status"].startswith("held_A_gate"):
        if "B_source_observations" in d or "admission" in d:raise ValueError("held A gate crossed source storage")
        out["B_learning_started"]=False
        return out
    if not (d["status"]=="complete" and not d["release_permitted"] and d["admission_anchor_restored"]
            and d["post_B_anchor_restored"] and d["A_weight_sha256"]==d["B_post_weight_sha256"]):
        raise ValueError("unqualified owner state")
    p=d["admission"];c=p["candidates"]
    selected,attempts=choose_idle_dose(p["prompts"],lambda dose,_: [EventReceipt(**r) for r in c[str(dose)]["scouts"]])
    if (selected!=p["selected_dose"] or list(c)!=[str(dose) for dose,_ in attempts]
            or p["target_used"] or p["heldout_used"]):raise ValueError("admission policy drift")
    for dose,rows in attempts:
        q=c[str(dose)]
        if len(q["idle_receipts"])!=dose or q["eventful"]!=sum(r.eventful for r in rows) or q["physical_ticks"]!=dose+sum(r.physical_ticks for r in rows):
            raise ValueError("admission physical accounting drift")
    if p["search_physical_ticks"]!=sum(q["physical_ticks"] for q in c.values()):raise ValueError("search cost mismatch")
    out.update(selected_dose=selected,gate={k:dict(first_events=v["eventful"],physical_ticks=v["physical_ticks"]) for k,v in c.items()},
        search_ticks=p["search_physical_ticks"],fresh=p["fresh_source_inventory"],
        post_storage=outcome(d["arms"]["native_B"]),B_facts=p["B_facts"],arms={})
    matched_visits=None
    for n,r in d["admission_arms"].items():
        if "exact_treatment_alias" in r:
            ref=d["admission_arms"][r["exact_treatment_alias"]]
            if r["dose"]!=ref["dose"] or n not in ref["equivalent_arms"]:raise ValueError("treatment alias mismatch")
            out["arms"][n]=dict(alias=r["exact_treatment_alias"],dose=r["dose"],status=r["status"]);continue
        if r["status"].startswith("abstained"):
            if selected is not None:raise ValueError("unexpected abstention")
            out["arms"][n]=dict(status=r["status"]);continue
        if not (r["anchor_restored"] and r["source_unchanged"] and r["weights_unchanged"]):raise ValueError("recovery mutated protected state")
        dose=r["dose"]
        if len(r["idle_receipts"])!=dose:raise ValueError("treatment idle dose mismatch")
        if str(dose) in c and c[str(dose)]["owner_after_idle"]!=r["owner"]:raise ValueError("treatment owner differs from scout")
        s=dict(status=r["status"],dose=dose,before_training=outcome(r["before_training"]),
            canonical_events=r["canonical_eventful"],wide=trace(r["wide_trace"],path,d["B_post_weight_sha256"]))
        if "B4" in r:
            s["B4"]=stage(r["B4"],d["vocab_count"])
            s["dynamic"]=trace(r["dynamic_trace"],path,r["B4"]["final_W_sha256"])
        if "mixed" in r:
            visits=[tuple(q["pair_id"] for q in wave["pair_receipts"]) for wave in r["B4"]["replay"]+r["mixed"]["replay"]]
            if [len(v) for v in visits]!=p["actual_training_visits"]:raise ValueError("actual pair visit count mismatch")
            if matched_visits is None:matched_visits=visits
            elif visits!=matched_visits:raise ValueError("actual ordered source lesson mismatch")
            if r["mixed"]["original_score_max_abs_drift"]>2e-6:raise ValueError("cumulative score drift")
            s["mixed"]=stage(r["mixed"],d["vocab_count"])
        out["arms"][n]=s
    if matched_visits is not None:out["matched_actual_visit_counts"]=[len(v) for v in matched_visits]
    if selected is not None and out["arms"]["adaptive"]["dose"]!=selected:raise ValueError("selected treatment mismatch")
    return out

if __name__=="__main__":
    base=Path(__file__).resolve().parent
    print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
