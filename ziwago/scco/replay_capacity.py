"""Wave61: nominal NREM opportunities and bounded, repayable cohort borrowing.

Only actual native positive previews are ranked. The clock estimates cadence
slots before the earliest phase exit; it cannot promise future energy or tags.
"""
import math
from .replay_mass import MASS_TOL

MODES = ("strict", "borrow")


def nominal_slots(*, elapsed_ms, min_ms, interval_ms, cycle_ticks_left, dt_ms=1.):
    if (any(type(x) not in (int,float) or not math.isfinite(x) or x<0
            for x in (elapsed_ms,min_ms,interval_ms,dt_ms))
            or interval_ms<=0 or dt_ms<=0 or type(cycle_ticks_left) is not int or cycle_ticks_left<0):
        raise ValueError("Invalid native replay clock")
    future=max(0,math.ceil((min_ms-elapsed_ms)/dt_ms)-1)
    cadence=max(1,math.ceil(interval_ms/dt_ms))
    return 1+min(future,cycle_ticks_left)//cadence


def capacity_order(order, opportunities, positives, distinct_counts, *, remaining, slots, mode, debt):
    if (mode not in MODES or type(debt) is not int or debt not in (0,1)
            or mode=="strict" and debt or type(slots) is not int or slots<1
            or type(remaining) not in (int,float) or not math.isfinite(remaining) or remaining<0
            or len(order)!=len(opportunities) or set(order)!=set(range(len(opportunities)))
            or any(type(v) is not int or v<0 for v in (*positives.values(),*distinct_counts.values()))):
        raise ValueError("Invalid capacity scheduling evidence")
    for r in opportunities:
        m=r["predicted_l1"]
        if (type(m) not in (int,float) or not math.isfinite(m) or m<0
                or (r["status"]=="positive")!=(m>0) or r["cohort"] not in ("fresh","carried")):
            raise ValueError("Invalid native opportunity")
    eligible=[i for i in order if opportunities[i]["status"]=="positive"]
    row={"mode":mode,"remaining_l1":remaining,"estimated_slots":slots,"needed_l1":remaining/slots,
         "prior_debt":debt,"borrowed":False,"base_index":None,"selected_index":None,
         "base_predicted_l1":0.,"selected_predicted_l1":0.,"same_class_max_l1":0.,"reason":"empty"}
    if not eligible:
        return list(order),row
    base=eligible[0]; b=opportunities[base]
    need=row["needed_l1"]
    def mass(i): return opportunities[i]["predicted_l1"]
    def same(i):
        r=opportunities[i]
        if r["cohort"]!=b["cohort"] or r["lane"]!=b["lane"]:
            return False
        if b["cohort"]=="carried":
            return True
        if b["lane"]=="distinct" and distinct_counts.get(b["event_id"],0)==0:
            return distinct_counts.get(r["event_id"],0)==0
        return r["event_id"]==b["event_id"]
    group=[i for i in eligible if same(i)]
    best=max(group,key=mass)
    chosen=base; reason="native_sufficient"
    if mass(base)<need-MASS_TOL:
        chosen=next((i for i in group if mass(i)>=need-MASS_TOL),best)
        reason="same_class_capacity" if chosen!=base else "same_class_insufficient"
        fresh=positives.get("fresh",0); carried=positives.get("carried",0)
        if (mode=="borrow" and slots==1 and not debt and b["cohort"]=="carried"
                and mass(best)<need-MASS_TOL and abs(fresh-carried)<=1 and abs(fresh+1-carried)<=2):
            alternative=next((i for i in eligible if opportunities[i]["cohort"]=="fresh"
                              and mass(i)>=need-MASS_TOL),None)
            if alternative is not None:
                chosen=alternative; reason="borrow_fresh_full_allowance"; row["borrowed"]=True
    result=list(order)
    if chosen!=base:
        result.remove(chosen); result.insert(result.index(base),chosen)
    row.update(base_index=base,selected_index=chosen,base_predicted_l1=mass(base),
               selected_predicted_l1=mass(chosen),same_class_max_l1=mass(best),reason=reason)
    return result,row


def settle_debt(debt, receipt, cohort, applied):
    if (debt not in (0,1) or receipt["prior_debt"]!=debt or not math.isfinite(applied) or applied<0
            or cohort not in ("fresh","carried")):
        raise ValueError("Invalid capacity capture settlement")
    if applied==0:
        return debt
    if receipt["borrowed"]:
        if debt or cohort!="fresh":
            raise RuntimeError("Invalid stacked cohort borrowing")
        return 1
    return 0 if cohort=="carried" else debt
