"""Wave58 scheduling on pinned native receipts; coverage is not ownership."""
from collections import Counter
from .closure_specificity import ClosureSpecificity, LANES

EPISODIC_MODE = "fresh_episodic"
PERSISTENT_MODE = "fresh_persistent"
MAX_RESERVE = .5


class EpisodicSpecificity(ClosureSpecificity):
    def __init__(self,evidence):
        super().__init__(evidence)
        self.by_event=Counter()
        self.distinct_by_event=Counter()
        self.distinct_events={m["event_id"] for m in evidence.values() if m["lane"]=="distinct"}

    def row(self,record):
        m=super().row(record)
        if m is None:
            return None
        return {**m,"prior_event_positive":self.by_event[m["event_id"]],
                "prior_event_distinct":self.distinct_by_event[m["event_id"]]}

    def episodic_order(self,queue,order,cohorts):
        rows={i:self.row(queue[i]) for i in order if cohorts[i]=="fresh"}
        if any(m is None for m in rows.values()):
            raise ValueError("Missing pinned episodic evidence")
        def debt(i):
            m=rows[i]
            distinct=m["lane"]=="distinct"
            unseen=m["prior_address_positive"]==0
            # Event-specific distinctions BEFORE lane diversity, then
            # event debt before global lane debt. Preserve native tie order.
            return (int(distinct and unseen and m["prior_event_distinct"]==0),
                    int(distinct and unseen),-m["prior_address_positive"],
                    -m["prior_event_positive"],-m["prior_lane_positive"],
                    -LANES.index(m["lane"]),int(m["weak"]))
        ranked=iter(sorted(rows,key=debt,reverse=True))
        return [next(ranked) if cohorts[i]=="fresh" else i for i in order]

    def reserve(self,selected,meta,remaining_eligible_events):
        # Only a genuinely weak fresh distinct cue and another as-yet
        # unserved distinct event with a physically eligible record justify
        # conserving a fraction of the existing contact-local tag.
        if selected!="fresh" or meta is None or meta["lane"]!="distinct" or not meta["weak"]:
            return 0.
        debt={e for e in remaining_eligible_events if e!=meta["event_id"] and not self.distinct_by_event[e]}
        return MAX_RESERVE*min(1.,len(debt)/2.)

    def observe(self,meta,positive):
        super().observe(meta,positive)
        if meta is not None and positive:
            self.by_event[meta["event_id"]]+=1
            if meta["lane"]=="distinct":
                self.distinct_by_event[meta["event_id"]]+=1

    def summary(self):
        return {**super().summary(),"positive_by_event":dict(self.by_event),
                "distinct_by_event":dict(self.distinct_by_event),
                "pinned_distinct_events":sorted(self.distinct_events)}
