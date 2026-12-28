"""Wave56: coverage of real event positions WITHIN the fresh replay cohort.

No extra transfer, cue synthesis, priority mutation, or event reconstruction.
"""
from collections import Counter
from ..organism.transition_credit import KINDS


def _metadata(receipt, namespace="wave56"):
    event, pos, target, kind, prediction = (receipt.get(k) for k in (
        "event_id","event_position","target_token_id",f"{namespace}_transition_kind","predicted_before_update"))
    prefix, target_pos = receipt.get("prefix_ids"), receipt.get("target_position")
    if (receipt.get("loss_status") != "scored" or receipt.get("mesh_event_available") is not True
            or not isinstance(event,str) or not event
            or any(type(n) is not int or n < 0 for n in (pos,target,prediction,target_pos))
            or type(receipt.get("window_offset")) is not int or receipt["window_offset"] < 0
            or pos != receipt["window_offset"]+target_pos
            or not isinstance(prefix,list) or len(prefix)!=target_pos
            or any(type(t) is not int or t < 0 for t in prefix) or kind not in KINDS
            or (kind == "onset") != (target_pos == 0 and kind != "eos")):
        raise ValueError("Invalid specific replay receipt")
    return {"event_id":event,"event_position":pos,"target_token_id":target,
            "kind":kind,"mispredicted":prediction!=target}


def pin_specificity(queue, fresh, admitted):
    """Match actual admitted queue receipts against consumed teacher receipts."""
    evidence = {}
    for row in queue:
        receipt = row.get("learning_receipt") or {}
        pid = receipt.get("wave56_presentation_id")
        if pid is None:
            continue
        if (pid not in fresh or pid in evidence or fresh[pid] != receipt.get("wave56_admitted_tick")
                or receipt != admitted.get(pid)):
            raise ValueError("Fresh specificity differs from real teacher admission")
        evidence[pid] = _metadata(receipt)
    if set(evidence) != set(fresh):
        raise ValueError("Incomplete pinned fresh specificity")
    return evidence


def address(meta):
    return meta["event_id"],meta["event_position"],meta["target_token_id"]


class ReplaySpecificity:
    def __init__(self, evidence):
        self.evidence = {pid:dict(meta) for pid,meta in evidence.items()}
        self.positive = Counter()
        self.by_kind = Counter()

    def row(self, record):
        receipt = record.get("learning_receipt") or {}
        pid = receipt.get("wave56_presentation_id")
        if pid is None:
            return None
        meta = _metadata(receipt)
        if self.evidence.get(pid) != meta:
            raise ValueError("Replay event changed after specificity was pinned")
        return {**meta,"prior_address_positive":self.positive[address(meta)]}

    def order(self, queue, order, cohorts):
        """Stable within-group reorder; carried cohort and native preview unchanged."""
        rows = {i:self.row(queue[i]) for i in order if cohorts[i]=="fresh"}
        if any(m is None for m in rows.values()):
            raise ValueError("Fresh replay lacks specificity evidence")
        def debt(i):
            m = rows[i]
            unseen = m["prior_address_positive"] == 0
            distinct = m["kind"] == "distinct_transition"
            return (int(unseen and distinct and m["mispredicted"]),int(unseen and distinct),
                    -m["prior_address_positive"])
        ranked = iter(sorted(rows,key=debt,reverse=True))
        return [next(ranked) if cohorts[i]=="fresh" else i for i in order]

    def observe(self, meta, positive):
        if meta is not None and positive:
            self.positive[address(meta)] += 1
            self.by_kind[meta["kind"]] += 1

    def summary(self):
        return {"positive_by_kind":dict(self.by_kind),"positive_by_address":[
            {"event_id":e,"event_position":p,"target_token_id":t,"positive":n}
            for (e,p,t),n in sorted(self.positive.items())]}
