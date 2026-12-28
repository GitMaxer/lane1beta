"""Recompute V623 actual heldout metrics and numerical support diagnostics."""
from collections import defaultdict
from pathlib import Path
import json,sys,statistics
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_selective_behavior_audit import summarize_stage

def support_summary(rows):
    roles=defaultdict(list)
    for r in rows:
        l=r.get("local")
        if not l:continue
        if not l.get("attainable_support"):raise ValueError("actual score support missing")
        roles[l["role"]].append(l)
    result={}
    for role,ls in sorted(roles.items()):
        g=[l["orthogonal_geometry"] for l in ls]
        writes=[w for l in ls for w in l["orthogonal_rows"]]
        support=[l["attainable_support"] for l in ls]
        fixed=[s["content_or_stop_margin_upper"] for s in support]
        cont=[s["continue_margin_upper"] for s in support if "continue_margin_upper" in s]
        def summary(xs):
            return dict(rows=len(xs),min_upper=min(xs),median_upper=statistics.median(xs),max_upper=max(xs),
                    negative_upper_beyond_1e_5=sum(v<-1e-5 for v in xs),below_point_one_beyond_1e_5=sum(v<.1-1e-5 for v in xs)) if xs else None
        result[role]=dict(events=len(ls),median_residual_fraction=statistics.median(z["residual_fraction"] for z in g),
                          degenerate_rows=sum(z["degenerate"] for z in g),column_requests=len(writes),
                          norm_limited=sum(w["norm_limited"] for w in writes),changed=sum(w["changed"] for w in writes),
                          limited_but_changed=sum(w["norm_limited"] and w["changed"] for w in writes),
                          max_old_score_drift=max((w["actual_old_score_drift"] for w in writes),default=0.),
                          fixed_rival_upper=summary(fixed),independent_target_eos_upper=summary(cont),
                          retraction_displacements=[dict(median=statistics.median(v),max=max(v)) for v in
                            [[w["delta_norm"] for w in writes if "retraction_scale" in w]] if v])
    return result

def verify(path):
    d=json.loads(path.read_text())
    if not (d["status"]=="complete" and not d["release_permitted"] and d["local_matched_anchor_restored"]
            and d["post_B_anchor_restored"] and d["A_weight_sha256"]==d["B_post_weight_sha256"]):
        raise ValueError("unqualified native result")
    out=dict(seed=d["seed"],anchor=d["local_protocol"]["same_owner_anchor"],source_memory_sha=d["local_protocol"]["source_memory_sha"],
             source_B_ticks=d["B_training_ticks"],vocab=d["vocab_count"],owner_restored=True,archives={},arms={})
    for key,receipts in (("A_pre_feature_archive",d["A_pre_capture_receipts"]),
                         ("orthogonal_A_trace_archive",d["guard_actual_A_trace"]["receipts"])):
        m=d[key]
        pin=m["source_anchor_W_sha256"] if key.startswith("A_pre") else d["B_post_weight_sha256"]
        x,y=load_teacher_features(path.parent/m["file"],m,receipts,expected_anchor_sha256=pin,expected_archive_sha256=m["sha256"])
        out["archives"][key]=dict(shape=list(x.shape),sha256=m["sha256"],source_W=pin)
    for a,v in d["local_arms"].items():
        if not v["final_memory_unchanged"] or v["unsupported_columns_exact"]!=50238:
            raise ValueError("local state preservation failed")
        out["arms"][a]=dict(unsupported_columns_exact=v["unsupported_columns_exact"],memory_unchanged=True,stages={})
        for name,stage in v["stages"].items():
            stats=summarize_stage(stage)
            stats["support_by_role"]=support_summary(stage["local_receipts"])
            out["arms"][a]["stages"][name]=stats
        c=v["orthogonal_summary"]
        assert c["full_old_score_max_abs_drift"]<=c["tolerance"]<=2e-6
        assert c["actual_changed_column_writes"]==out["arms"][a]["stages"]["mixed_refusal"]["actual_local_column_writes"]
        out["arms"][a]["certificate"]=c
    return out

if __name__=="__main__":
    base=Path(__file__).resolve().parent
    print(json.dumps({str(seed):verify(base/f"seed-{seed}.json") for seed in (6091,6093)},indent=2,ensure_ascii=False))
