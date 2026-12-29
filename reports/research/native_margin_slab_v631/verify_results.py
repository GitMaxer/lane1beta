"""Recompute V630 same-owner, matched-visit and margin feasibility receipts."""
from pathlib import Path
import json,sys,statistics
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root))
from tools.probes.deep_research.native_event_admission import EventReceipt,choose_idle_dose
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_selective_behavior_audit import summarize_behavior,summarize_stage

def outcome(r):
    return {k:dict(correct=v["completed_correct"],cases=v["case_count"],physical_ticks=v["physical_ticks"],
        behavior=summarize_behavior(v)) for k,v in r.items()}

def trace(t,path,w):
    pos=[p for r in t["receipts"] for p in r["positions"]]
    if t["expected"]!=len(pos) or t["rows"]!=sum(p["eventful"] for p in pos):
        raise ValueError("physical trace inventory mismatch")
    if t["rows"]:
        m=t["archive"];x,y=load_teacher_features(path.parent/m["file"],m,t["receipts"],
          expected_anchor_sha256=w,expected_archive_sha256=m["sha256"])
        if len(y)!=t["rows"]:raise ValueError("archive row mismatch")
    return {k:t[k] for k in ("rows","expected","eventful_content","eventful_stop","capture_ticks")}

def stage(s,blend,vocab):
    r=summarize_stage(s);c=s["certificate"]
    if len(s["audit"]["changed_columns"])+s["audit"]["untouched_columns_exact"]!=vocab:
        raise ValueError("column inventory drift")
    if r["actual_native_scored_updates"]!=sum(x["native_updated"] for x in s["local_receipts"]):
        raise ValueError("physical credit mismatch")
    if max(s["original_floor"].values())>2e-6 or not all(w["memory_unchanged"] for w in s["replay"]):
        raise ValueError("old floor or memory breach")
    loc=[x["local"] for x in s["local_receipts"] if x.get("local")]
    out=dict(result=outcome(s["result"]),replay_ticks=r["physical_replay_ticks"],
      scored_updates=r["actual_native_scored_updates"],column_writes=r["actual_local_column_writes"], 
      original_floor=s["original_floor"],original_score_drift=s["original_score_drift"],
      nonzero_steps=r["local_nonzero_steps"],W_sha256=s["final_W_sha256"])
    if blend is None:
        if c["full_old_score_max_abs_drift"]>2e-6 or s["original_score_drift"]>2e-6:
            raise ValueError("exact comparator drift")
        return out
    if max(c["content_shortfall"],c["role_shortfall"])>2e-6 or c["full_table_cache_error"]>1e-9:
        raise ValueError("actual coupled certificate failure")
    if c["vocab"]!=vocab or c["blend"]!=blend:raise ValueError("coupled inventory drift")
    scales=[];choices={}
    for l in loc:
        q=l["coupled"];g=l["orthogonal_geometry"]
        if not 0<=q["scale"]<=1 or q["scale"]>min(q["margin_scale"],q["norm_scale"])+1e-12:
            raise ValueError("coupled scale inconsistency")
        if max(q["content_shortfall"],q["role_shortfall"])>2e-6:
            raise ValueError("rounded local floor breach")
        if g["residual_norm_sq"]>g["reference_residual_norm_sq"]+1e-8*max(1.,g["feature_norm_sq"]):
            raise ValueError("direction budget mismatch")
        if q["requested_columns"]:scales.append(q["scale"])
        sel=l.get("direction_selection")
        if sel is not None:
            chosen=sel["chosen"];p=sel["preview"];valid=[k for k in p if p[k]["valid"]]
            if chosen!=max(valid,key=lambda k:p[k]["objective"]):raise ValueError("unqualified training direction selection")
            if abs(p[chosen]["scale"]-q["scale"])>1e-10 or abs(p[chosen]["rounded_delta_norm"]-q["actual_delta_norm"])>1e-6:
                raise ValueError("rounded preview mismatch")
            choices[chosen]=choices.get(chosen,0)+1
    out.update(reference_rank=c["reference_rank"],scales=len(scales),zero_scales=sum(v==0 for v in scales),
               median_scale=statistics.median(scales) if scales else None,
               protected_rows=c["protected_rows"],guard_transactions=c["transactions"],direction_choices=choices)
    return out

def verify(path):
    d=json.loads(path.read_text())
    out=dict(seed=d["seed"],status=d["status"],A_initial=d.get("A_pre",{}).get("completed_correct"))
    if d["status"].startswith("held_A_gate"):return out
    if not(d["status"]=="complete" and not d["release_permitted"] and d["coupled_anchor_restored"]
           and d["post_B_anchor_restored"] and d["A_weight_sha256"]==d["B_post_weight_sha256"]):
        raise ValueError("unqualified owner state")
    p=d["coupled_protocol"];c=p["candidates"]
    selected,attempts=choose_idle_dose(p["prompts"],lambda dose,_:[EventReceipt(**r) for r in c[str(dose)]["scouts"]])
    if selected!=p["selected_dose"] or list(c)!=[str(dose) for dose,_ in attempts] or p["target_used_for_choice"] or p["heldout_used_for_choice"]:
        raise ValueError("admission policy drift")
    out.update(selected_dose=selected,arms={})
    if selected is None:return out
    if c[str(selected)]["owner_after_idle"]!=p["recovered_anchor"]:raise ValueError("recovery owner drift")
    out["wide"]=trace(d["wide_trace"],path,d["B_post_weight_sha256"])
    out["before_training"]=outcome(d["before_training"])
    matched=None;wide_pin=None
    for name,r in d["coupled_arms"].items():
        if not r["anchor_restored"] or r["recovered_anchor"]!=p["recovered_anchor"]:
            raise ValueError("same-owner rollback failed")
        if wide_pin is None:wide_pin=r["wide_feature_sha"]
        elif r["wide_feature_sha"]!=wide_pin:raise ValueError("wide feature discrepancy")
        a=dict(status=r["status"],blend=r["blend"],B4=stage(r["B4"],r["blend"],d["vocab_count"]))
        a["dynamic"]=trace(r["dynamic_trace"],path,r["B4"]["final_W_sha256"])
        if "mixed" in r:
            a["mixed"]=stage(r["mixed"],r["blend"],d["vocab_count"])
            visits=[tuple(q["pair_id"] for q in wave["pair_receipts"]) for wave in r["B4"]["replay"]+r["mixed"]["replay"]]
            if [len(v) for v in visits]!=p["actual_training_visits"]:raise ValueError("actual visit count mismatch")
            if matched is None:matched=visits
            elif visits!=matched:raise ValueError("matched ordered lesson drift")
        out["arms"][name]=a
    return out

if __name__=="__main__":
    base=Path(__file__).resolve().parent
    print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
