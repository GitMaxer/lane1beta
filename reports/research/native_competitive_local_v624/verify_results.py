"""Recompute V624 heldout metrics and per-native-event rival support."""
from pathlib import Path
import json,sys,statistics,math
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_selective_behavior_audit import summarize_stage

def support_summary(rows,policy):
    cont=[];stop=[];rivals=set();written=set()
    for r in rows:
        l=r.get("local")
        if not l:continue
        if l["competition"]!=policy or not l.get("attainable_support"):
            raise ValueError("unscoped native competitive credit")
        allowed={l["target"],l["eos"]}
        if l["role"]=="CONTINUE":
            c=l["competitive_rival"]
            if c in allowed or c!=l["attainable_support"]["fixed_rival"]:raise ValueError("actual rival drift")
            rivals.add(c)
            if policy!="target":allowed.add(c)
            if c in l["actual_columns"]:written.add(c)
            if policy=="rival" and l["target"] in l["actual_columns"]:raise ValueError("rival-only content write")
            if policy=="target" and c in l["actual_columns"]:raise ValueError("target-only rival write")
            req=math.sqrt(l["orthogonal_geometry"]["residual_norm_sq"]*(l["content_step"]**2+l["rival_step"]**2))
            if abs(req-l["content_displacement_requested"])>1e-10:raise ValueError("content joint request drift")
            cont.append(l)
        else:
            assert l["role"]=="STOP" and l["competitive_rival"] is None
            stop.append(l)
        if not set(l["actual_columns"])<=allowed:raise ValueError("unexpected actual column write")
    def stats(x):
        return dict(rows=len(x),min=min(x),median=statistics.median(x),max=max(x),
                    negative_beyond_1e_5=sum(v<-1e-5 for v in x),below_point_one_beyond_1e_5=sum(v<.1-1e-5 for v in x)) if x else None
    supports=[l["attainable_support"]["competitive"] for l in cont]
    after=[l["content_margin_after"] for l in cont];before=[l["content_margin_before"] for l in cont]
    # Reconstruct the margin against the original rival from actual signed
    # directional steps. The full post-write max is observed in the local
    # receipt. A material gap indicates another content competitor became
    # stronger (finite precision allowance 1e-5).
    rival_switch_gaps=[]
    for l in cont:
        used=sum(w["applied_step"] for w in l["orthogonal_rows"] if w["column"] in (l["target"],l["competitive_rival"]))
        original_rival_margin=l["content_margin_before"]+used*l["orthogonal_geometry"]["score_slope"]
        rival_switch_gaps.append(original_rival_margin-l["content_margin_after"])
    return dict(continue_events=len(cont),stop_events=len(stop),
                observed_rivals=sorted(rivals),written_rivals=sorted(written),
                target_only_upper=stats([s["target_only_upper"] for s in supports]),
                rival_only_upper=stats([s["rival_only_upper"] for s in supports]),
                paired_upper=stats([s["paired_upper"] for s in supports]),
                target_eos_upper=stats([l["attainable_support"]["continue_margin_upper"] for l in cont]),
                target_negative_with_paired_nonnegative=sum(s["target_only_upper"]<-1e-5 and s["paired_upper"]>=-1e-5 for s in supports),
                target_negative_with_paired_margin_possible=sum(s["target_only_upper"]<-1e-5 and s["paired_upper"]>=.1-1e-5 for s in supports),
                actual_content_margin_before=stats(before),actual_content_margin_after=stats(after),
                improved_margin=sum(b-a>1e-5 for a,b in zip(before,after)),
                reached_point_one_from_below=sum(a<.1-1e-5 and b>=.1-1e-5 for a,b in zip(before,after)),
                estimated_rival_switch_events=sum(v>1e-5 for v in rival_switch_gaps),
                original_vs_full_rival_gap_median=statistics.median(rival_switch_gaps) if rival_switch_gaps else None,
                eos_role_margin_after=stats([l["role_margin_after"] for l in cont]),
                stop_margin_after=stats([l["role_margin_after"] for l in stop]),
                continue_norm_limited=sum(w["norm_limited"] for l in cont for w in l["orthogonal_rows"]),
                rival_changed_steps=sum(l["competitive_rival"] in l["actual_columns"] for l in cont))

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
        allowed=set(v["teacher_columns"])|set(v["rival_written_columns"])
        if not v["final_memory_unchanged"] or v["unsupported_columns_exact"]!=d["vocab_count"]-len(allowed):
            raise ValueError("local state preservation failed")
        out["arms"][a]=dict(unsupported_columns_exact=v["unsupported_columns_exact"],memory_unchanged=True,stages={})
        for name,stage in v["stages"].items():
            stats=summarize_stage(stage);stats["competition_support"]=support_summary(stage["local_receipts"],a)
            out["arms"][a]["stages"][name]=stats
        c=v["orthogonal_summary"]
        assert c["full_old_score_max_abs_drift"]<=c["tolerance"]<=2e-6
        final=out["arms"][a]["stages"]["mixed_refusal"]
        assert c["actual_changed_column_writes"]==final["actual_local_column_writes"]
        assert final["competition_support"]["written_rivals"]==v["rival_written_columns"]
        assert final["competition_support"]["observed_rivals"]==v["rival_observed_columns"]
        out["arms"][a]["certificate"]=c
    return out

if __name__=="__main__":
    base=Path(__file__).resolve().parent
    print(json.dumps({str(seed):verify(base/f"seed-{seed}.json") for seed in (6091,6093)},indent=2,ensure_ascii=False))
