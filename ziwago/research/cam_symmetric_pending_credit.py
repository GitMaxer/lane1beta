"""Experimental fixed-budget, paired native pending-A/B TRAIN source credit.

No runtime hook or write. All original fit/terminal rows are immutable.
Complete real paired transitions get priority within the exact unique-row
budget of the old asymmetric bank. No held token or outcome enters selection.
"""
from __future__ import annotations

import torch
from .cam_staged_source_credit import TRAIN_KEYS,WORLDS,extend_staged_bank,_check_observation,_supported,margin_row

SYMMETRIC_WORLDS=WORLDS+("pending_B",)

def _feature(rows,diagnostic):
    r=rows[diagnostic["key"],diagnostic["world"]]
    o=r["observed"]["eligible_phase_aligned"][diagnostic["stage"]][0]
    return torch.tensor(o["feature"],dtype=torch.float32),o["vocab"].index(r["target"])

def _pending_observation(W,r,eos):
    a=r["arms"]["eligible_phase_aligned"];obs=r["observed"]["eligible_phase_aligned"]
    if (a["policy"]!="eligible" or a["retry_dwell"]!="phase_aligned" or a["first_events"] is not False
            or not a["state_restored"] or a["execution_permitted"] or a["eos_id"]!=eos
            or bool(a["second"])!=a["disposition"]["eligible_incomplete"]
            or bool(a["second"])!=a["disposition"]["admitted"] or a["actual_retry_count"]!=int(bool(a["second"]))):
        raise ValueError("Actual bounded pending control required")
    for stage_name in ("first","second"):
        st=a[stage_name];o=obs[stage_name]
        if st is None:
            if o is not None:raise ValueError("Unexpected absent-stage observation")
        else:_check_observation(W,st,o)
    first=a["first"];cue=first["cues"][0];dec=first["decision"]
    if (cue["state"]!="pending" or cue["supported"] is not False or cue["scope_status"]!=dec["status"] or dec["status"]!="known"
            or cue["gate_attempts"]!=0 or cue["actual_direct_calls_at_cue"]!=0 or not dec["allowed_ids"]
            or not a["second"]):
        return None
    st=a["second"];o=obs["second"][0]
    if (first["decision"]!=st["decision"] or first["query_identity"]!=st["query_identity"]
            or first["anchor_after"]!=st["anchor_before"] or st["warm"][0]["tick"]!=first["warm"][-1]["tick"]+1):
        raise ValueError("Staged pending physical scope mismatch")
    if not _supported(st,o):return None
    if r["target"] is None or r["target"]==eos or r["target"] not in o["vocab"] or r["expected"] is None:
        raise ValueError("Actual known pending target required")
    d=margin_row(o,r["target"],eos)
    d.update(key=r["key"],world=r["world"],stage="second",source_ids=list(st["cues"][0]["source_ids"]))
    return d

def paired_pending_banks(W,X,Y,T,rows,eos):
    """Asymmetric exact replay and deterministic equal-record paired bank.

    Pair capacity is floor(L/2), L = old unique extra rows. Only the two
    eventful, actually source-supported second-stage rows of a key can form
    a pair, with distinct source IDs and distinct label. A pair whose feature
    is already present in the original bank does not consume new capacity.
    Fill remaining slots from the old deterministic addition order. No
    labels from either held key, no optimization on held or margin-ranked
    selection. If no pair is adopted the banks are identical, no new trial.
    """
    if len(rows)!=28 or {(r["key"],r["world"]) for r in rows}!={(j,w) for j in TRAIN_KEYS for w in SYMMETRIC_WORLDS}:
        raise ValueError("Exact 28 symmetric TRAIN cases required")
    from ziwago.organism.trainer_handoff import data_sha256
    rowmap={(r["key"],r["world"]):r for r in rows}
    old_rows=[r for r in rows if r["world"]!="pending_B"]
    AX,AY,AT,asym=extend_staged_bank(W,X,Y,T,old_rows,eos)
    old=[d for d in asym["diagnostics"] if d["adopted"]]
    L=len(old);seen={(data_sha256(x),int(y)) for x,y in zip(X,Y,strict=True)}
    chosen=[];pairs=[]
    for j in TRAIN_KEYS:
        a,b=rowmap[j,"pending"],rowmap[j,"pending_B"]
        for q,w in ((a,"A"),(b,"B")):
            pair=rowmap[j,w]
            if q["target"]!=pair["target"] or q["expected"]!=pair["expected"]:
                raise ValueError("Pending label differs from same-key TRAIN ledger")
        da,db=_pending_observation(W,a,eos),_pending_observation(W,b,eos)
        status="not_complete_supported_pair"
        if da is not None and db is not None:
            xa,ya=_feature(rowmap,da);xb,yb=_feature(rowmap,db)
            ka=(data_sha256(xa),ya);kb=(data_sha256(xb),yb)
            if ya==yb or set(da["source_ids"])&set(db["source_ids"]):
                status="not_distinct_label_source"
            elif ka==kb or ka in seen or kb in seen:
                status="duplicate_original_or_pair"
            elif len(chosen)+2>L:
                status="fixed_budget_no_pair_capacity"
            else:
                status="adopted_pair";seen.update((ka,kb));chosen.extend((da,db))
        pairs.append(dict(key=j,A=da,B=db,status=status))
    for d in old:
        if len(chosen)>=L:break
        x,y=_feature(rowmap,d);key=(data_sha256(x),y)
        if key in seen:continue
        seen.add(key);chosen.append(d)
    if len(chosen)!=L:raise RuntimeError("Equal extra-row budget not conserved")
    extra=[_feature(rowmap,d) for d in chosen]
    BX=torch.cat((X,torch.stack([x for x,_ in extra]))) if extra else X.clone()
    BY=torch.cat((Y,torch.tensor([y for _,y in extra],dtype=torch.long))) if extra else Y.clone()
    # Pure duplicates/reorder are not a new experiment.
    old_ids={(data_sha256(x),int(y)) for x,y in zip(AX[len(X):],AY[len(Y):],strict=True)}
    balanced_ids={(data_sha256(x),int(y)) for x,y in extra}
    changed=old_ids!=balanced_ids
    return (AX,AY,AT),(BX,BY,T.clone()),dict(asymmetric=asym,added=L,
            complete_pairs=sum(p["A"] is not None and p["B"] is not None for p in pairs),
            adopted_pairs=sum(p["status"]=="adopted_pair" for p in pairs),
            pairs=pairs,balanced=chosen,changed=changed,
            balanced_violations=sum(d["margin"]<.15-1e-6 for d in chosen),
            balanced_signal=any(d["margin"]<.15-1e-6 for d in chosen))
