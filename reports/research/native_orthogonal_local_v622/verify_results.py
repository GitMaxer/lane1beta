"""Recompute heldout metrics and verify pinned physical training-trace archives."""
from collections import defaultdict
from pathlib import Path
import json,sys,statistics
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_selective_behavior_audit import summarize_stage

def geometry_stats(stage):
    roles=defaultdict(list)
    for r in stage["local_receipts"]:
        l=r.get("local")
        if not l or not l.get("orthogonal_geometry"):continue
        roles[l["role"]].append(l)
    def aggregate(rows):
        f=[r["orthogonal_geometry"]["residual_fraction"] for r in rows]
        writes=[w for r in rows for w in r["orthogonal_rows"]]
        return dict(events=len(rows),min_residual_fraction=min(f),median_residual_fraction=statistics.median(f),
                    max_residual_fraction=max(f),degenerate=sum(r["orthogonal_geometry"]["degenerate"] for r in rows),
                    norm_limited=sum(w["norm_limited"] for w in writes),
                    changed=sum(w["changed"] for w in writes),attempts=len(writes),
                    max_actual_old_score_drift=max((w["actual_old_score_drift"] for w in writes),default=0.),
                    max_direction_trace_error=max(r["orthogonal_geometry"]["old_direction_max_abs"] for r in rows))
    return {k:aggregate(v) for k,v in sorted(roles.items())}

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
            if a=="orthogonal":stats["orthogonal_geometry_by_role"]=geometry_stats(stage)
            out["arms"][a]["stages"][name]=stats
        if a=="orthogonal":
            c=v["orthogonal_summary"]
            assert c["full_old_score_max_abs_drift"]<=c["tolerance"]<=2e-6
            assert c["actual_changed_column_writes"]==out["arms"][a]["stages"]["mixed_refusal"]["actual_local_column_writes"]
            out["arms"][a]["certificate"]=c
    return out

if __name__=="__main__":
    base=Path(__file__).resolve().parent
    print(json.dumps({str(seed):verify(base/f"seed-{seed}.json") for seed in (6091,6093)},indent=2,ensure_ascii=False))
