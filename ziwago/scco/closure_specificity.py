"""Wave57: balance real replay address coverage across closure and content."""
import math
from collections import Counter
from .replay_specificity import ReplaySpecificity, address, _metadata
from ..organism.closure_credit import BOUNDARIES, MARGIN_FLOOR

LANES = ("distinct","surface_end","eos","onset","other")


def closure_metadata(receipt):
    meta=_metadata(receipt,"wave57")
    boundary,margin=receipt.get("wave57_boundary"),receipt.get("wave57_competition_margin")
    if (boundary not in BOUNDARIES or type(margin) not in (int,float) or not math.isfinite(margin)
            or (boundary=="eos")!=(meta["kind"]=="eos")
            or (meta["mispredicted"] and margin>0) or (not meta["mispredicted"] and margin<0)):
        raise ValueError("Invalid pinned native closure evidence")
    lane = (boundary if boundary!="interior" else "distinct" if meta["kind"]=="distinct_transition"
            else "onset" if meta["kind"]=="onset" else "other")
    return {**meta,"boundary":boundary,"competition_margin":margin,"lane":lane,
            "weak":margin<MARGIN_FLOOR}


def pin_closure(queue,fresh,admitted):
    evidence={}
    for row in queue:
        r=row.get("learning_receipt") or {}
        pid=r.get("wave57_presentation_id")
        if pid is None:
            continue
        if (pid not in fresh or pid in evidence or fresh[pid]!=r.get("wave57_admitted_tick")
                or r!=admitted.get(pid)):
            raise ValueError("Closure replay lacks exact native admission")
        evidence[pid]=closure_metadata(r)
    if set(evidence)!=set(fresh):
        raise ValueError("Incomplete pinned closure replay")
    return evidence


class ClosureSpecificity(ReplaySpecificity):
    def __init__(self,evidence):
        super().__init__(evidence)
        self.by_lane=Counter()

    def row(self,record):
        r=record.get("learning_receipt") or {}
        pid=r.get("wave57_presentation_id")
        if pid is None:
            return None
        m=closure_metadata(r)
        if self.evidence.get(pid)!=m:
            raise ValueError("Closure replay evidence changed after pinning")
        return {**m,"prior_address_positive":self.positive[address(m)],
                "prior_lane_positive":self.by_lane[m["lane"]]}

    def closure_order(self,queue,order,cohorts):
        """Unserved addresses first; least-served physical lane; weak boundary
        first within lane. Original priority breaks ties, native preview can
        fall back to any eligible candidate. Carried order is unchanged.
        """
        rows={i:self.row(queue[i]) for i in order if cohorts[i]=="fresh"}
        if any(m is None for m in rows.values()):
            raise ValueError("Missing fresh closure evidence")
        def debt(i):
            m=rows[i]
            return (-m["prior_address_positive"],-m["prior_lane_positive"],
                    -LANES.index(m["lane"]),int(m["weak"]))
        ranked=iter(sorted(rows,key=debt,reverse=True))
        return [next(ranked) if cohorts[i]=="fresh" else i for i in order]

    def observe(self,meta,positive):
        super().observe(meta,positive)
        if meta is not None and positive:
            self.by_lane[meta["lane"]]+=1

    def summary(self):
        return {**super().summary(),"positive_by_lane":dict(self.by_lane)}
