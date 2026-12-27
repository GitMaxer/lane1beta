"""Offline integer-budget oracle over independently measured native dwell options.

It is a hindsight ceiling on a fixed set of isolated cases, not a causal
halting policy. Nothing is imported by the living runtime.
"""
from __future__ import annotations

import re


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def dwell_frontier(cases, budget: int, *, utility_kind: str) -> dict:
    """Exact multiple-choice integer knapsack for at most 128 matched cases.

    Each option holds tick cost, integer adjudicated utility, starting-state
    identity, protocol and independent measurement receipt. Hashes are supplied
    evidence identities, not cryptographic validation of the physical capture.
    Policy's preselected ticks must be measured like every alternative.
    """
    if (type(budget) is not int or not 1 <= budget <= 4096
            or utility_kind not in {"native_source_event", "adjudicated_content"}
            or not isinstance(cases, (list, tuple)) or not 1 <= len(cases) <= 128):
        raise ValueError("invalid bounded dwell study")
    ids=set(); receipts=set(); source=None; protocol=None; rows=[]
    actual_cost=actual_utility=0
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("case must be a mapping")
        cid=case.get("case_id")
        if not isinstance(cid,str) or not cid or cid in ids:
            raise ValueError("case identity must be unique")
        ids.add(cid)
        anchor=case.get("anchor_sha256")
        cue=case.get("cue_sha256")
        src=case.get("runtime_source_sha256")
        prot=case.get("protocol_sha256")
        if not all(_digest(x) for x in (anchor,cue,src,prot)):
            raise ValueError("missing matched native evidence identity")
        if source is None:
            source,protocol=src,prot
        elif (src,prot)!=(source,protocol):
            raise ValueError("mixed runtime source or capture protocol")
        options=case.get("options")
        policy_tick=case.get("policy_ticks")
        if (not isinstance(options,(list,tuple)) or not 1 <= len(options) <= 64
                or type(policy_tick) is not int):
            raise ValueError("missing measured options or policy")
        parsed={}
        for opt in options:
            if not isinstance(opt,dict):
                raise ValueError("option must be a mapping")
            k,u=opt.get("ticks"),opt.get("utility")
            receipt=opt.get("receipt_sha256")
            if (type(k) is not int or not 1<=k<=64 or k in parsed
                    or type(u) is not int or not 0<=u<=1_000_000
                    or type(opt.get("eventful")) is not bool
                    or (not opt["eventful"] and u!=0)
                    or (utility_kind=="native_source_event" and u!=int(opt["eventful"]))
                    or opt.get("anchor_sha256")!=anchor or opt.get("cue_sha256")!=cue
                    or opt.get("runtime_source_sha256")!=src or opt.get("protocol_sha256")!=prot
                    or opt.get("restored_sha256")!=anchor or not _digest(receipt)
                    or receipt in receipts):
                raise ValueError("inconsistent, incomplete or unpaired dwell evidence")
            receipts.add(receipt); parsed[k]=u
        if sorted(parsed)!=list(range(min(parsed),max(parsed)+1)) or policy_tick not in parsed:
            raise ValueError("all declared dwell lengths and policy must be measured")
        rows.append((cid,sorted(parsed.items())))
        actual_cost+=policy_tick;actual_utility+=parsed[policy_tick]
    if actual_cost>budget:
        raise ValueError("preselected policy exceeds study budget")
    # DP exact cost -> maximal utility, lexicographically smallest assignment.
    # No monotonic quality assumption: extra ticks may destroy useful output.
    states={0:(0,())}
    for _,opts in rows:
        nxt={}
        for before,(utility,assignment) in states.items():
            for k,v in opts:
                cost=before+k
                if cost>budget:
                    continue
                candidate=(utility+v,assignment+(k,))
                old=nxt.get(cost)
                if old is None or candidate[0]>old[0] or (candidate[0]==old[0] and candidate[1]<old[1]):
                    nxt[cost]=candidate
        if not nxt:
            raise ValueError("no feasible dwell allocation")
        states=nxt
    frontier=[]; best=-1
    for cost,(utility,assignment) in sorted(states.items()):
        if utility>best:
            best=utility
            frontier.append({"ticks":cost,"utility":utility,"allocation":list(assignment)})
    baseline=max((p for p in frontier if p["ticks"]<=actual_cost),key=lambda p:p["utility"])
    return {"schema":"isolated_dwell_hindsight_frontier.v1","case_ids":[i for i,_ in rows],
            "runtime_source_sha256":source,"protocol_sha256":protocol,
            "utility_kind":utility_kind,"budget_ticks":budget,"frontier":frontier,
            "preselected_policy":{"ticks":actual_cost,"utility":actual_utility},
            "oracle_at_policy_cost":baseline,"oracle_at_study_budget":frontier[-1],
            "selection_uses_observed_future_utility":True,
            "causal_policy_or_language_quality_claimed":False}
