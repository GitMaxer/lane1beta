"""Recompute V628 actual recovery metrics, physical traces and owner invariants."""
from pathlib import Path
import json,sys,statistics
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_selective_behavior_audit import summarize_behavior

def outcome(v):
    first=[r["raw_decisions"][0] for r in v["rows"] if r["raw_decisions"]]
    margins=[x["raw_eos"]["eos_margin"] for x in first if x["raw_eos"]["available"]]
    windows=[w for x in first for w in x["physical_observation"].get("recovery_windows",[])]
    zero_recovery=sum(not x["physical_observation"].get("recovery_windows") for x in first)
    before=[x["physical_observation"]["recovery_windows"][0]["final_zonal_event"] if x["physical_observation"].get("recovery_windows") else x["eventful"] for x in first]
    end=[x["physical_observation"]["recovery_windows"][-1]["final_zonal_event"] if x["physical_observation"].get("recovery_windows") else x["eventful"] for x in first]
    return dict(behavior=summarize_behavior(v),exact=v["completed_correct"],
                first_eventful=sum(x["eventful"] for x in first),first_window_eventful=sum(before),
                first_recovered=sum(not a and b for a,b in zip(before,end)),
                median_first_raw_eos_margin=statistics.median(margins) if margins else None,
                first_windows=len(windows)+zero_recovery,first_extra_windows=len(windows)+zero_recovery-len(first),
                physical_generation_ticks=v["physical_ticks"])

def trace_summary(t,path,expected_W):
    out={k:t[k] for k in ("rows","expected_positions","eventful_content","eventful_stop","physical_ticks")}
    assert out["rows"]==out["eventful_content"]+out["eventful_stop"]
    if t["rows"]:
        m=t["archive"];x,y=load_teacher_features(path.parent/m["file"],m,t["receipts"],expected_anchor_sha256=expected_W,expected_archive_sha256=m["sha256"])
        assert len(y)==t["rows"]
        out.update(shape=list(x.shape),sha256=m["sha256"])
    return out

def physiology(p):
    b=p["bundle"]
    return dict(tick=p["tick"],phase=b["phase"],ATP=b["atp_mean"],adenosine=b["ado"],release=b["p_release"],
                last_spike_total=p["last_spike_total"],relay_norm=p["relay_norm"],broadcast_norm=p["broadcast_norm"],
                refractory=[c["refractory_fraction"] for c in p["columns"]],
                voltage_mean=[c["voltage_mean"] for c in p["columns"]],
                threshold_mean=[c["threshold_mean"] for c in p["columns"]],
                energy_mean=[c["energy_mean"] for c in p["columns"]],met_gain=[c["met_gain"] for c in p["columns"]])

def verify(path):
    d=json.loads(path.read_text())
    if not (d["status"]=="complete" and not d["release_permitted"] and d["recovery_anchor_restored"]
            and d["post_B_anchor_restored"] and d["A_weight_sha256"]==d["B_post_weight_sha256"]):
        raise ValueError("unqualified native recovery result")
    proto=d["recovery_protocol"];conditions={c["name"]:c for c in proto["conditions"]}
    out=dict(seed=d["seed"],initial_anchor=proto["anchor"],source_memory_sha=proto["memory_sha"],
             source_B_ticks=d["B_training_ticks"],vocab=d["vocab_count"],owner_restored=True,
             pre_source_exact_A=d["A_pre_open"]["completed_correct"],post_source=outcome(d["arms"]["native_B"]["A"]),stages=[],arms={})
    for r in d["B_stage_trace"]:
        out["stages"].append(dict(label=r["label"],physiology=physiology(r["physiology"]),weights=r["weights"],source_memory_sha=r["source_memory_sha"]))
        if r["weights"]["projector"]!=d["B_post_weight_sha256"]:raise ValueError("source stage projector changed")
    for n,r in d["recovery_arms"].items():
        c=conditions[n]
        if not r["owner_restored"] or r["actual_idle_ticks"]!=c["idle_ticks"] or r["query_recovery"]!=c["query_recovery"]:
            raise ValueError("recovery scope mismatch")
        rec=dict(status=r["status"],idle_ticks=r["actual_idle_ticks"],query_recovery=r["query_recovery"],release_adaptation=r["release_adaptation"],
                 substitution=r["substitution"],source_memory_unchanged=r["source_memory_unchanged"],
                 changed_named_weight_groups=r["changed_named_weight_groups"],physiology_after_idle=physiology(r["after_idle"]),
                 idle_spikes=sum(x["observed_zone_spike_count"] for x in r["idle_receipts"]))
        if r["status"]=="complete":
            if not r["source_memory_unchanged"] or r["changed_named_weight_groups"] or r["weights_before"]!=r["weights_after_idle"]:
                raise ValueError("admitted recovery mutated protected state")
            rec.update(A=outcome(r["A"]),evaluated_physiology=physiology(r["evaluated_physiology"]))
            if "B" in r:rec["B"]=outcome(r["B"])
            if "training_traces" in r:rec["training_traces"]=trace_summary(r["training_traces"],path,d["B_post_weight_sha256"])
        out["arms"][n]=rec
    return out
if __name__=="__main__":
    base=Path(__file__).resolve().parent
    print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
