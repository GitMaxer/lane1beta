"""Recompute phase summaries from raw complete JSON, verify archived A receipts.

Run from repository root with native dependencies installed.
"""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from tools.probes.deep_research.native_selective_behavior_audit import summarize_stage
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features

base=Path(__file__).resolve().parent.parent
phases={"V619":("native_split_local_v619",6091),"V620":("native_guarded_local_v620",6093),"V621":("native_staged_local_v621",6091)}
result={}
for phase,(folder,seed) in phases.items():
    path=base/folder/f"seed-{seed}.json"
    d=json.loads(path.read_text())
    if d["status"]!="complete" or d["release_permitted"] is not False:
        raise ValueError(f"{phase} lacks completed non-release result")
    m=d["A_pre_feature_archive"]
    x,y=load_teacher_features(path.parent/m["file"],m,d["A_pre_capture_receipts"],
            expected_anchor_sha256=m["source_anchor_W_sha256"],expected_archive_sha256=m["sha256"])
    if not d["local_matched_anchor_restored"] or not d["post_B_anchor_restored"]:
        raise ValueError("native owner rollback failed")
    if d["A_weight_sha256"]!=d["B_post_weight_sha256"]:
        raise ValueError("B source-only changed projector")
    result[phase]=dict(seed=seed,archive_shape=list(x.shape),archive_sha256=m["sha256"],
           source_anchor=d["local_protocol"]["same_owner_anchor"],source_memory_sha=d["local_protocol"]["source_memory_sha"],
           A_initial_correct=d["A_pre_open"]["completed_correct"],B_initial_correct=d["B_pre"]["completed_correct"],
           source_B_ticks=d["B_training_ticks"],vocab=d["vocab_count"],owner_restored=True,arms={})
    for arm,a in d["local_arms"].items():
        if not a["final_memory_unchanged"]:raise ValueError("source memory changed")
        result[phase]["arms"][arm]=dict(unsupported_columns_exact=a.get("unsupported_columns_exact"),
                final_memory_unchanged=True,stages={k:summarize_stage(v) for k,v in a["stages"].items()})
print(json.dumps(result,indent=2,ensure_ascii=False))
