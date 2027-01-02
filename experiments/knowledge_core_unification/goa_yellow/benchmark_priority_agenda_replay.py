"""Fresh actual frontier trace replay of indexed agenda selection.

Reconstruct coalesced pending-mutation deltas from completed decisions of
actual HKB frontier queries. This is a fixed-trace priority/work diagnostic,
not end-to-end proof improvement: a changed scheduler budget could permit
different future acquisition. A real incremental producer must emit these
deltas without scanning snapshots. Charge one producer event per newly
admitted consumer (plus removal event) and all actual indexed heap work.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os

try:
    from . import benchmark_frontier_ordering as f
    from .priority_agenda import PriorityAgenda,SlotPriority
except ImportError:
    import benchmark_frontier_ordering as f
    from priority_agenda import PriorityAgenda,SlotPriority


SEEDS=(125101,125107,125113,125131)
POLICIES=("structural","depth","breadth")


class CounterMeter:
    def __init__(self):self.work=0
    def charge(self,kind,n):self.work+=n;return True


def aggregate(c):
    return SlotPriority(c.key,c.guard,c.functional,c.remaining_hops,c.deepest,c.waiters)


def scan_decision_cost(candidates,policy):
    n=len(candidates)
    sort=n*max(1,n.bit_length())
    return sum(2+c.waiters for c in candidates)+sort*(2 if policy in{"depth","breadth"}else 1)


def replay(trace,policy):
    meter=CounterMeter();agenda=PriorityAgenda(policy,meter.charge)
    previous={}
    parity=scan=heap=producer=changes=peak=0
    by_size={}
    for step in trace:
        before=meter.work
        current={c.key:aggregate(c)for c in step.candidates}
        if len(current)!=len(step.candidates):raise AssertionError("duplicate pending key")
        events=0
        for key in previous.keys()-current.keys():
            if agenda.discard(key)is None:raise AssertionError("missing prior pending key")
            events+=1;changes+=1
        for key,new in current.items():
            prior=previous.get(key)
            if prior!=new:
                agenda.upsert(new)
                # The producer must account for each incoming consumer even
                # when it emits one coalesced aggregate update per slot.
                events+=new.waiters-(prior.waiters if prior else 0)
                changes+=1
        if not agenda.debug_validate()or len(agenda)!=len(current):raise AssertionError("agenda invariant")
        peak=max(peak,len(agenda))
        got=agenda.pop()
        if got is None or got.key!=step.chosen:raise AssertionError(("priority replay mismatch",policy,got,step.chosen))
        parity+=1
        del current[got.key];previous=current
        s=scan_decision_cost(step.candidates,policy)
        h=meter.work-before;scan+=s;heap+=h;producer+=events
        n=len(step.candidates);bucket="1"if n==1 else"2-4"if n<=4 else"5-8"if n<=8 else"9+"
        acc=by_size.setdefault(bucket,[0,0,0,0]);acc[0]+=1;acc[1]+=s;acc[2]+=h;acc[3]+=events
    if agenda.stats.work_units!=meter.work or heap!=meter.work:raise AssertionError("meter mismatch")
    return {"parity":parity,"scan_completed_work":scan,"heap_work":heap,"producer_event_work":producer,
            "heap_plus_event_work":heap+producer,"coalesced_mutations":changes,"peak_pending":peak,
            "stats":vars(agenda.stats),"by_pending_size":by_size}


def run(h):
    cases=f.cohort(h,SEEDS,f.NOVEL)
    result={}
    for policy in POLICIES:
        sums=Counter();stats=Counter();bins={};peaks=[];better=equal=worse=0
        for c in cases:
            o=f.run_ordered(c,policy)
            r=replay(o.trace,policy)
            for k in ("parity","scan_completed_work","heap_work","producer_event_work","heap_plus_event_work","coalesced_mutations"):
                sums[k]+=r[k]
            sums["actual_original_query_work"]+=o.work
            sums["actual_original_selection_work"]+=o.selection_work
            sums["actual_original_correct"]+=int(f.quality(c,o))
            if r["scan_completed_work"]>o.selection_work:raise AssertionError("trace exceeds original selection")
            if r["parity"]:
                better+=r["heap_plus_event_work"]<r["scan_completed_work"]
                equal+=r["heap_plus_event_work"]==r["scan_completed_work"]
                worse+=r["heap_plus_event_work"]>r["scan_completed_work"]
            stats.update(r["stats"]);peaks.append(r["peak_pending"])
            for k,values in r["by_pending_size"].items():
                a=bins.setdefault(k,[0,0,0,0])
                for i,v in enumerate(values):a[i]+=v
        result[policy]={**sums,"queries":len(cases),"peak_pending":max(peaks),
                        "queries_with_completed_decisions":better+equal+worse,"heap_cheaper":better,"equal":equal,"heap_costlier":worse,
                        "agenda_stats":dict(stats),
                        "by_pending_size":{k:{"decisions":v[0],"scan_work":v[1],"heap_work":v[2],"producer_event_work":v[3]}for k,v in bins.items()},
                        "reduction_on_completed_decisions":1-sums["heap_plus_event_work"]/max(1,sums["scan_completed_work"])}
    return {"hkb_sha256":f.PIN,"frontier_source_sha256":f.pins(),"agenda_source_sha256":sha256(Path(__file__).with_name("priority_agenda.py").read_bytes()).hexdigest(),
            "protocol":{"fresh_seeds":SEEDS,"families":f.NOVEL,"queries":len(cases),"policies":POLICIES,
                        "event_fee":"one per newly admitted consumer + explicit removal",
                        "scope":"coalesced completed-decision trace replay only; no end-to-end claim"},
            "results":result}


if __name__=="__main__":
    print(json.dumps(run(f.load_actual(os.environ["GOA_HKB_CORE_PATH"])),indent=2,sort_keys=True))
