"""Separate exact learned refusal, silence, event failure and wrong content."""
from collections import Counter

def classify_row(row):
    if row["completed_correct"]:return "exact_completed"
    if row["content_exact"] and not row["completed_correct"]:return "exact_content_unfinished"
    if row["empty"]:
        if row.get("eventless_decisions",0)>0:return "eventless_empty"
        if row.get("immediate_eos") and row.get("learned_eos"):return "eventful_immediate_eos"
        return "other_empty"
    return "nonempty_wrong"

def summarize_behavior(result):
    by_family={}
    for row in result["rows"]:
        by_family.setdefault(row["family_id"],Counter())[classify_row(row)]+=1
    counts=Counter()
    for c in by_family.values():counts.update(c)
    if sum(counts.values())!=result["case_count"]:raise ValueError("case inventory drift")
    return dict(counts=dict(counts),families={k:dict(v) for k,v in sorted(by_family.items())},
                total=result["case_count"],explicit_abstention_only_if_expected_and_completed=True)

def summarize_stage(stage):
    behavior={k:summarize_behavior(v) for k,v in stage["result"].items()}
    local=stage.get("local_receipts",[])
    roles=Counter(r["local"]["role"] for r in local if r.get("local"))
    columns=sum(len(r["local"]["actual_columns"]) for r in local if r.get("local"))
    changed=sum(bool(r["local"]["actual_columns"]) for r in local if r.get("local"))
    limited=sum(g["guard_limited"] for r in local if r.get("local") for g in r["local"].get("guard_rows",[]))
    return dict(behavior=behavior,actual_native_scored_updates=sum(w["actual_updates"] for w in stage["replay"]),
                physical_replay_ticks=sum(w["physical_ticks"] for w in stage["replay"]),
                actual_local_credit_roles=dict(roles),actual_local_column_writes=columns,
                local_nonzero_steps=changed,protect_guard_limited_column_steps=limited)
