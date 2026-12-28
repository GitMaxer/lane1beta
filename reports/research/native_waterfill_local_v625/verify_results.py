"""Recompute V625 native outcomes, protected trace archives, and active-set audits."""
from pathlib import Path
import json,sys,statistics,math
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_selective_behavior_audit import summarize_stage

def support_summary(rows,policy):
    cont=[];stop=[];rivals=set();written=set();model_errors=[];selected_count=[];active_count=[];used_gain=[]
    for r in rows:
        l=r.get("local")
        if not l:continue
        if l["competition"]!=policy or not l.get("attainable_support"):raise ValueError("unscoped native credit")
        allowed={l["target"],l["eos"]}
        if l["role"]=="CONTINUE":
            c=l["competitive_rival"]
            if c in allowed or c!=l["attainable_support"]["fixed_rival"]:raise ValueError("actual rival drift")
            rivals.add(c)
            plan=l.get("multi_plan")
            req={int(k):v for k,v in l.get("all_rival_steps",{}).items()}
            if plan is not None:
                selected=plan["selected_rivals"];scores=plan["selected_scores"]
                if len(selected)>8 or len(set(selected))!=len(selected) or (selected and c!=selected[0]) or len(scores)!=len(selected):
                    raise ValueError("invalid bounded real rival selection")
                if any(a<b for a,b in zip(scores,scores[1:])) or (selected and plan["outside_score"] is not None and scores[-1]<plan["outside_score"]):
                    raise ValueError("rival ordering drift")
                if set(req)-set(selected) or set(selected)&allowed or plan["target_step"]!=l["content_step"]:
                    raise ValueError("invalid multi-column requests")
                if any(v>=0 for v in req.values()):raise ValueError("non-suppressive rival request")
                if math.hypot(l["content_step"],*req.values())>plan["gain"]+1e-8:raise ValueError("joint gain exceeded")
                if policy=="waterfill":
                    caps=dict(zip(selected,plan["rival_direction_caps"]))
                    if l["content_step"]>plan["target_direction_cap"]+1e-8 or any(-v>caps[k]+1e-8 for k,v in req.items()):
                        raise ValueError("waterfill direction cap exceeded")
                selected_count.append(len(selected));active_count.append(len(req))
                used_gain.append(plan["requested_coeff_norm"]/plan["gain"])
                model_errors.append(l["content_margin_after"]-plan["expected_full_margin"])
                rivals.update(selected)
            elif policy in ("fixed_k","waterfill"):raise ValueError("missing multi plan")
            elif set(req)-{c}:raise ValueError("paired unexpected rival")
            allowed.update(req)
            written.update(set(req)&set(l["actual_columns"]))
            actual_req=math.sqrt(l["orthogonal_geometry"]["residual_norm_sq"]*(l["content_step"]**2+sum(v*v for v in req.values())))
            if abs(actual_req-l["content_displacement_requested"])>1e-10:raise ValueError("joint request drift")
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
    rfrac=[l["orthogonal_geometry"]["residual_fraction"] for l in cont]
    rank={l["orthogonal_geometry"]["rank"] for l in cont}
    return dict(continue_events=len(cont),stop_events=len(stop),observed_rivals=sorted(rivals),written_rivals=sorted(written),
                target_only_upper=stats([s["target_only_upper"] for s in supports]),
                paired_upper=stats([s["paired_upper"] for s in supports]),
                actual_content_margin_before=stats(before),actual_content_margin_after=stats(after),
                improved_margin=sum(b-a>1e-5 for a,b in zip(before,after)),
                reached_point_one_from_below=sum(a<.1-1e-5 and b>=.1-1e-5 for a,b in zip(before,after)),
                eos_role_margin_after=stats([l["role_margin_after"] for l in cont]),
                stop_margin_after=stats([l["role_margin_after"] for l in stop]),
                continue_norm_limited=sum(w["norm_limited"] for l in cont for w in l["orthogonal_rows"]),
                rival_changed_slots=sum(len(set(l["actual_columns"])&{int(k) for k in l["all_rival_steps"]}) for l in cont),
                selected_rivals=stats(selected_count),active_rivals=stats(active_count),requested_gain_fraction=stats(used_gain),
                planned_vs_actual_margin_max_abs=max(map(abs,model_errors),default=None),
                planned_vs_actual_margin_outside_1e_5=sum(abs(v)>1e-5 for v in model_errors),
                residual_fraction=stats(rfrac),rank=sorted(rank))

def verify(path):
    d=json.loads(path.read_text())
    if not (d["status"]=="complete" and not d["release_permitted"] and d["local_matched_anchor_restored"]
            and d["post_B_anchor_restored"] and d["A_weight_sha256"]==d["B_post_weight_sha256"]):
        raise ValueError("unqualified native result")
    out=dict(seed=d["seed"],anchor=d["local_protocol"]["same_owner_anchor"],source_memory_sha=d["local_protocol"]["source_memory_sha"],
             source_B_ticks=d["B_training_ticks"],vocab=d["vocab_count"],owner_restored=True,archives={},arms={})
    for key,receipts in (("A_pre_feature_archive",d["A_pre_capture_receipts"]),
                         ("orthogonal_A_trace_archive",d["guard_actual_A_trace"]["receipts"]),
                         ("wide_A_trace_archive",d["wide_actual_A_trace"]["receipts"])):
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
            stats=summarize_stage(stage);stats["competition_support"]=support_summary(stage["local_receipts"],"waterfill" if a=="waterfill_wide" else a)
            first=[r["raw_decisions"][0]["raw_eos"]["eos_margin"] for r in stage["result"]["A"]["rows"]
                   if r["raw_decisions"] and r["raw_decisions"][0]["raw_eos"]["available"]]
            stats["A_first_eos"]=dict(rows=len(first),median_raw_margin=statistics.median(first) if first else None,
                eventful_immediate_eos=sum(r["immediate_eos"] and r["learned_eos"] and r["eventless_decisions"]==0 for r in stage["result"]["A"]["rows"]))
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
