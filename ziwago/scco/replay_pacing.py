"""Wave60: physical cumulative release and actual distinct-event mass debt."""
import math


def released_mass(total,cycle,cycles):
    if (type(total) not in (int,float) or not math.isfinite(total) or total<=0
            or type(cycle) is not int or type(cycles) is not int or not 1<=cycle<=cycles<=64):
        raise ValueError("Invalid replay pacing schedule")
    return total if cycle==cycles else total*cycle/cycles


def event_mass_order(order,opportunities,prior_mass):
    """Reorder only physically eligible fresh distinct slots; preserve outer fairness."""
    if (len(order)!=len(opportunities) or set(order)!=set(range(len(opportunities)))
            or any(type(v) not in (float,int) or not math.isfinite(v) or v<0 for v in prior_mass.values())):
        raise ValueError("Invalid replay mass evidence")
    eligible=[i for i in order if opportunities[i]["cohort"]=="fresh"
              and opportunities[i]["lane"]=="distinct" and opportunities[i]["status"]=="positive"]
    if any(not isinstance(opportunities[i]["event_id"],str) or not opportunities[i]["event_id"] for i in eligible):
        raise ValueError("Missing distinct event identity")
    ranked=iter(sorted(eligible,key=lambda i:prior_mass.get(opportunities[i]["event_id"],0.)))
    indices=set(eligible)
    return [next(ranked) if i in indices else i for i in order]
