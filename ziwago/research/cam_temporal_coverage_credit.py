"""Experimental fixed-budget, coverage-aware triple-pending source bank.

Six TRAIN keys, three versions, two held keys never admitted. The frozen
asymmetric source budget is capped at twelve rows. Balanced selection is
lexicographic maximum marginal distinct target coverage over complete,
genuinely supported pending triples; fill only from the same capped
asymmetric rows. All original fit and terminal constraints are untouched.
"""
from __future__ import annotations
import torch
from .cam_staged_source_credit import _check_observation,_supported,margin_row
from .cam_symmetric_pending_credit import _pending_observation

TRAIN_KEYS=tuple(range(6))
HELD_KEYS=(6,7)
WORLDS=("A","B","C","unknown","conflict","future","pending","pending_B","pending_C")
SOURCE_CAP=12

def temporal_coverage_banks(W,X,Y,T,rows,eos):
    if (type(W) is not torch.Tensor or W.ndim!=2 or W.dtype!=torch.float32 or W.device.type!="cpu" or W.requires_grad
            or not bool(torch.isfinite(W).all()) or len(rows)!=54
            or {(r["key"],r["world"]) for r in rows}!={(j,w) for j in TRAIN_KEYS for w in WORLDS}
            or X.ndim!=2 or not 2<=len(X)<=72 or len(Y)!=len(X) or X.shape[1]!=W.shape[0]
            or T.ndim!=2 or not 1<=len(T)<=24 or T.shape[1]!=W.shape[0]
            or X.dtype!=torch.float32 or T.dtype!=torch.float32 or Y.dtype!=torch.long
            or any(t.device.type!="cpu" for t in (X,Y,T)) or not 0<=int(Y.min())<=int(Y.max())<W.shape[1]):
        raise ValueError("Exact bounded 54-case TRAIN temporal bank required")
    from ziwago.organism.trainer_handoff import data_sha256
    rowmap={(r["key"],r["world"]):r for r in rows}
    initial={(data_sha256(x),int(y)) for x,y in zip(X,Y,strict=True)}
    def feat(d):
        o=rowmap[d["key"],d["world"]]["observed"]["eligible_phase_aligned"][d["stage"]][0]
        return torch.tensor(o["feature"],dtype=torch.float32),o["vocab"].index(d["target"])
    def sig(d):x,y=feat(d);return data_sha256(x),y
    old=[];old_diag=[];seen=set(initial)
    for r in rows:
        a=r["arms"]["eligible_phase_aligned"];obs=r["observed"]["eligible_phase_aligned"]
        if (a["policy"]!="eligible" or a["retry_dwell"]!="phase_aligned" or not a["state_restored"] or a["execution_permitted"]
                or a["eos_id"]!=eos or bool(a["second"])!=a["disposition"]["eligible_incomplete"]
                or bool(a["second"])!=a["disposition"]["admitted"] or a["actual_retry_count"]!=int(bool(a["second"]))):
            raise ValueError("Actual bounded eligible control required")
        for stage_name in ("first","second"):
            st=a[stage_name];o=obs[stage_name]
            if st is None:
                if o is not None:raise ValueError("Unexpected absent-stage observation")
                continue
            _check_observation(W,st,o)
            if r["target"] is None or r["world"] in ("pending_B","pending_C") or not _supported(st,o[0]):continue
            if r["target"]==eos or r["target"] not in o[0]["vocab"] or r["expected"] is None:raise ValueError("Known source target required")
            d=margin_row(o[0],r["target"],eos);d.update(key=r["key"],world=r["world"],stage=stage_name)
            key=sig(d);unique=key not in seen;seen.add(key);adopt=unique and len(old)<SOURCE_CAP
            d.update(adopted=adopt,unique=unique);old_diag.append(d)
            if adopt:old.append(d)
    L=len(old);seen=set(initial);triples=[];complete=[]
    for j in TRAIN_KEYS:
        ds=[]
        for w,basew in (("pending","A"),("pending_B","B"),("pending_C","C")):
            r=rowmap[j,w];b=rowmap[j,basew]
            if (r["expected"],r["target"])!=(b["expected"],b["target"]):raise ValueError("Pending target differs from same TRAIN key/version")
            if r["arms"]["eligible_phase_aligned"]["first"]["decision"]!=b["arms"]["eligible_phase_aligned"]["first"]["decision"]:
                raise ValueError("Pending scope differs from direct TRAIN version")
            ds.append(_pending_observation(W,r,eos))
        status="not_complete_supported_triplet"
        if all(d is not None for d in ds):
            keys=[sig(d) for d in ds];sources=[set(d["source_ids"]) for d in ds]
            if len({k[1] for k in keys})!=3 or any(sources[i]&sources[j] for i in range(3) for j in range(i)):
                status="not_distinct_label_source"
            elif len(set(keys))!=3 or any(k in initial for k in keys):status="duplicate_original_or_triplet"
            else:status="eligible";complete.append((j,ds,keys))
        triples.append(dict(key=j,A=ds[0],B=ds[1],C=ds[2],status=status))
    chosen=[];coverage=set();order=[]
    while len(chosen)+3<=L:
        candidates=[q for q in complete if not any(k in seen for k in q[2])]
        if not candidates:break
        j,ds,keys=min(candidates,key=lambda q:(-len({k[1] for k in q[2]}-coverage),q[0]))
        seen.update(keys);coverage.update(k[1] for k in keys);chosen.extend(ds);order.append(j);triples[j]["status"]="adopted_triplet"
        complete=[q for q in complete if q[0]!=j]
    for j,ds,keys in complete:triples[j]["status"]="duplicate_selected" if any(k in seen for k in keys) else "fixed_budget_no_triplet_capacity"
    for d in old:
        if len(chosen)>=L:break
        key=sig(d)
        if key in seen:continue
        seen.add(key);chosen.append(d)
    if len(chosen)!=L:raise RuntimeError("Equal extra-source budget not conserved")
    def bank(add):
        extra=[feat(d) for d in add]
        return (torch.cat((X,torch.stack([x for x,_ in extra]))) if extra else X.clone(),
                torch.cat((Y,torch.tensor([y for _,y in extra],dtype=torch.long))) if extra else Y.clone(),T.clone())
    changed={sig(d) for d in old}!={sig(d) for d in chosen}
    return bank(old),bank(chosen),dict(source_cap=SOURCE_CAP,added=L,
        asymmetric=dict(diagnostics=old_diag,signal=any(d["adopted"] and d["margin"]<.15-1e-6 for d in old_diag),
                        violations=sum(d["adopted"] and d["margin"]<.15-1e-6 for d in old_diag)),
        triplets=triples,adopted_triplets=len(order),order=order,distinct_selected_triplet_targets=len(coverage),
        balanced=chosen,changed=changed,balanced_signal=any(d["margin"]<.15-1e-6 for d in chosen),
        balanced_violations=sum(d["margin"]<.15-1e-6 for d in chosen))
