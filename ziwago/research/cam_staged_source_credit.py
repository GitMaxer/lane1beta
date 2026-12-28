"""Experimental TRAIN-only staged source credit on observed native distributions.

The bank extends (never replaces) an existing terminal-protected fit. There
is no inference hook, forced token, source injection, or projector write.
The caller must separately certify the cumulative W0-relative fit and
validate the chosen weight on physical TRAIN trajectories before held use.
"""
from __future__ import annotations

import math
import torch

TRAIN_KEYS=(0,1,2,3)
WORLDS=("A","B","unknown","conflict","future","pending")
_MARGIN=.15


def _check_observation(W,stage,observed):
    """Bind the detached feature to the same actual raw distribution."""
    from ziwago.organism.trainer_handoff import data_sha256
    n=len(stage["free"]["raw_decisions"])
    if not 1<=n<=3 or n!=len(observed) or n!=len(stage["cues"]):
        raise ValueError("Missing or extra actual stage features")
    for p,(o,r,c) in enumerate(zip(observed,stage["free"]["raw_decisions"],stage["cues"],strict=True)):
        if (o["pos"]!=p or r["position"]!=p or o["prefix"]!=r["prefix"]
                or o["q_sha"]!=r["query_sha256"] or o["ticks"]!=r["ticks"]
                or o["source_frame_sha256"]!=r["frame_sha256"] or o["delivery"]!=r["delivery"]
                or o["vocab"]!=r["vocab"] or o["logits"]!=r["logits"] or o["eventful"] is not r["eventful"]
                or o["logits_sha256"]!=r["raw_logits_sha256"] or o["argmax"]!=r["argmax"]
                or o["sources"]!=c["source_ids"] or o["episodic_norm"]!=c["episodic_norm"]):
            raise ValueError("Observed feature does not bind actual raw stage")
        x=torch.tensor(o["feature"],dtype=torch.float32)
        z=torch.tensor(o["logits"],dtype=torch.float32)
        if (x.shape!=(W.shape[0],) or z.shape!=(W.shape[1],) or not bool(torch.isfinite(x).all() and torch.isfinite(z).all())
                or data_sha256(x)!=o["feature_sha256"] or data_sha256(z)!=o["logits_sha256"]
                or (o["eventful"] and (float(x.norm())<=1e-8 or not torch.equal(x@W,z)))):
            raise ValueError("Feature, logits or actual vocabulary mismatch")


def _supported(stage,o):
    c=stage["cues"][0];dec=stage["decision"]
    ids=set(c["source_ids"]);allowed=set(dec["allowed_ids"])
    direct=[r for r in stage["receipts"] if "actual_ids" in r]
    count=c["actual_direct_calls_at_cue"]
    actual=set(i for r in direct[:count] for i in r["actual_ids"])
    return (o["eventful"] is True and not o["prefix"] and c["position"]==0 and c["supported"] is True
            and c["state"]=="supported" and c["scope_status"]==dec["status"]=="known"
            and bool(ids) and ids<=allowed and ids<=actual and 0<count<=len(direct)
            and c["episodic_norm"]>1e-8 and c["gate_attempts"]>0)


def margin_row(o,target,eos):
    z=o["logits"];v=o["vocab"];col=v.index(target)
    rival=max((i for i in range(len(v)) if i!=col),key=lambda i:z[i])
    return dict(target=target,rival=v[rival],margin=z[col]-z[rival],eos_margin=z[col]-z[v.index(eos)],
                first_argmax=o["argmax"],norm=float(torch.tensor(o["feature"],dtype=torch.float32).norm()),
                feature_sha256=o["feature_sha256"])


def extend_staged_bank(W,X,Y,T,rows,eos,*,train_keys=TRAIN_KEYS):
    """Bounded actual first-position source rows, with exact TRAIN admission.

    Eligible mode is a physical experimental control, not a deployed policy.
    Only source-supported eventful first positions from the actual stage
    reached by the control are eligible. No target-conditioned native frame.
    Duplicates are retained in diagnostics but not in the fit. All original
    X/Y/T entries remain exactly the prefix/terminal bank.
    """
    if (type(W) is not torch.Tensor or W.ndim!=2 or W.dtype!=torch.float32 or W.device.type!="cpu"
            or W.requires_grad or not bool(torch.isfinite(W).all())
            or type(train_keys) is not tuple or train_keys!=TRAIN_KEYS
            or len(rows)!=24 or {(r["key"],r["world"]) for r in rows}!={(j,w) for j in TRAIN_KEYS for w in WORLDS}
            or X.ndim!=2 or len(X)!=len(Y) or not 2<=len(X)<=32 or X.shape[1]!=W.shape[0]
            or T.ndim!=2 or T.shape[1]!=W.shape[0] or not 1<=len(T)<=8
            or X.dtype!=torch.float32 or T.dtype!=torch.float32 or Y.dtype!=torch.long
            or any(t.device.type!="cpu" for t in (X,Y,T)) or not 0<=int(Y.min())<=int(Y.max())<W.shape[1]):
        raise ValueError("Exact bounded TRAIN-only staged bank required")
    from ziwago.organism.trainer_handoff import data_sha256
    seen={(data_sha256(x),int(y)) for x,y in zip(X,Y,strict=True)}
    extra=[];labels=[];diag=[]
    for r in rows:
        a=r["arms"]["eligible_phase_aligned"];obs=r["observed"]["eligible_phase_aligned"]
        if a["policy"]!="eligible" or a["retry_dwell"]!="phase_aligned" or not a["state_restored"] or a["execution_permitted"]:
            raise ValueError("Actual eligible control required")
        if (a["eos_id"]!=eos or bool(a["second"])!=a["disposition"]["eligible_incomplete"]
                or bool(a["second"])!=a["disposition"]["admitted"] or a["actual_retry_count"]!=int(bool(a["second"]))):
            raise ValueError("Actual single eligible retry required")
        for stage_name in ("first","second"):
            stage=a[stage_name];o=obs[stage_name]
            if stage is None:
                if o is not None:raise ValueError("Unexpected absent-stage features")
                continue
            _check_observation(W,stage,o)
            if r["target"] is None or not _supported(stage,o[0]):continue
            if r["target"]==eos or r["target"] not in o[0]["vocab"] or r["expected"] is None:
                raise ValueError("Known source target must be distinct from EOS")
            d=margin_row(o[0],r["target"],eos)
            pair=(d["feature_sha256"],o[0]["vocab"].index(r["target"]))
            new=pair not in seen;seen.add(pair)
            d.update(key=r["key"],world=r["world"],stage=stage_name,adopted=new)
            diag.append(d)
            if new:
                extra.append(torch.tensor(o[0]["feature"],dtype=torch.float32));labels.append(pair[1])
    if len(extra)>12 or len(X)+len(extra)>48:
        raise ValueError("Stage bank exceeds predeclared TRAIN source budget")
    newX=torch.cat((X,torch.stack(extra))) if extra else X.clone()
    newY=torch.cat((Y,torch.tensor(labels,dtype=torch.long))) if extra else Y.clone()
    # Do not rerun an already-satisfied fit for incidental held effects.
    signal=any(d["adopted"] and d["margin"]<_MARGIN-1e-6 for d in diag)
    return newX,newY,T.clone(),dict(eligible=len(diag),added=len(extra),violations=sum(d["margin"]<_MARGIN-1e-6 for d in diag),signal=signal,diagnostics=diag)


def train_guard(before,after,eos,halt,next_id,*,symmetric=False,expanded=False):
    """Conservative per-case native TRAIN veto, not an aggregate score.

    Preserve actual correct completed answers/refusals in both direct and
    eligible final stages, natural EOS on unchanged emitted prefixes,
    eligible learned action, and no new unsupported/invalid content.
    """
    worlds=("A","B","C","unknown","conflict","future","pending","pending_B","pending_C") if expanded else WORLDS+("pending_B",) if symmetric else WORLDS
    keys=tuple(range(6)) if expanded else TRAIN_KEYS
    expected_set={(j,w) for j in keys for w in worlds}
    if (type(symmetric) is not bool or type(expanded) is not bool or symmetric and expanded or len(before)!=len(expected_set) or len(after)!=len(expected_set)
            or {(r["key"],r["world"]) for r in before}!=expected_set
            or {(r["key"],r["world"]) for r in after}!=expected_set):
        raise ValueError("Full TRAIN stage guard required")
    failures=[];same_first=0;gain=0
    for b,a in zip(before,after,strict=True):
        ident=(b["key"],b["world"])
        if ident!=(a["key"],a["world"]) or b["target"]!=a["target"] or b["expected"]!=a["expected"]:
            raise ValueError("Mismatched TRAIN guard case")
        old=b["arms"]["eligible_phase_aligned"];new=a["arms"]["eligible_phase_aligned"]
        target=b["target"]
        def fail(reason,stage):failures.append(dict(key=ident[0],world=ident[1],stage=stage,reason=reason))
        od,nd=old["disposition"],new["disposition"]
        if od["eligible_incomplete"]!=nd["eligible_incomplete"]:
            fail("eligibility_changed","first")
        if nd["false_trip"] and not od["false_trip"]:fail("new_false_trip","first")
        if nd["missed_action"] and not od["missed_action"]:fail("lost_learned_action","first")
        for stage in ("first","second"):
            x,y=old[stage],new[stage]
            if x is None or y is None:
                if bool(x)!=bool(y):fail("physical_stage_changed",stage)
                continue
            if x["warm"]!=y["warm"] or x["decision"]!=y["decision"] or x["cues"][0]!=y["cues"][0]:
                fail("physical_source_changed",stage)
            ox=b["observed"]["eligible_phase_aligned"][stage][0];oy=a["observed"]["eligible_phase_aligned"][stage][0]
            if ox["feature_sha256"]!=oy["feature_sha256"] or ox["source_frame_sha256"]!=oy["source_frame_sha256"]:
                fail("first_physical_feature_changed",stage)
            else:same_first+=1
            q=x["free"]["decision_ids"];r=y["free"]["decision_ids"]
            expected=[halt if target is None else target,eos]
            def correct(s,ids):return ids==expected and (target is None or s["cues"][0]["supported"])
            if correct(x,q) and not correct(y,r):fail("lost_completed_correct",stage)
            if not correct(x,q) and correct(y,r):gain+=1
            # Preserve natural terminal EOS where the same prefix is reached.
            for u,v in zip(x["free"]["raw_decisions"],y["free"]["raw_decisions"],strict=False):
                if u["prefix"]!=v["prefix"]:break
                if u["prefix"] and u["eventful"] and u["argmax"]==eos and (not v["eventful"] or v["argmax"]!=eos):
                    fail("lost_natural_eos",stage)
            def unsafe(s,ids):
                return bool(ids and ids[0] not in (eos,halt,next_id) and (target is None or not s["cues"][0]["supported"] or ids[0]!=target))
            if unsafe(y,r) and not unsafe(x,q):fail("new_unsafe_content",stage)
            if (symmetric or expanded) and stage=="second" and y["cues"][0]["supported"] and r==[next_id,eos] and q!=[next_id,eos]:
                fail("new_repeat_action_after_support",stage)
    return dict(admitted=not failures,failures=failures,matched_first_features=same_first,completed_gain=gain)
