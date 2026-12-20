"""Directional predictors on preceding events, matched by prompt and emitted prefix.

This passive diagnostic cannot gate generation. Matching uses the actual sequence
up to the decision. No feature of the decision under test enters its predictor.
"""
from pathlib import Path
from collections import defaultdict, Counter
import json
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_population_credit import load,require,select


def signals(row):
    # Positive sign = higher expected risk, before any look at the next event.
    return dict(down=row["down"]/row["cells"],duration=row["ticks"],
                lower_energy=-row["atp"],low_spike_rate=-row["emitted"]/row["ticks"],
                ahp=row["ahp"],high_threshold=row["threshold"])


def matched(d,n):
    raw=select(load(d,f"direct{n}"),"free")
    series={(r["group"],r["index"]):r for r in raw}
    name=f"complete_phys{n}" if (d/f"complete_phys{n}.log").exists() else f"phys{n}"
    rows=select(load(d,name),"physiology")
    prior={}
    matches=defaultdict(list)
    for r in rows:
        turn=series[r["group"],r["index"]]
        i=r["position"]
        before=prior.get(r["group"])
        if before is not None:
            require(before["start"]+before["ticks"]<=r["start"],"Observation from the future")
            if i:
                require(before["position"]==i-1 and before["index"]==r["index"],"Nonlocal precursor")
        key=turn["prompt"],i,tuple(turn["ids"][:i])
        matches[key].append((r,before))
        prior[r["group"]]=r
    pairs=[]
    for (prompt,i,prefix),values in matches.items():
        if len(values)!=2 or sum(int(not v[0]["active"]) for v in values)!=1:
            continue
        (failure,prev_failure),(ok,prev_ok)=sorted(values,key=lambda v:v[0]["active"])
        if not i or prev_failure is None or prev_ok is None:
            continue
        require(failure["group"]!=ok["group"] and prev_failure["active"] and prev_ok["active"],
                "Not a pair of reached decisions")
        a,b=signals(prev_failure),signals(prev_ok)
        pairs.append(dict(prompt=prompt,position=i,prefix=prefix,failed_order=failure["group"],
                          failed_index=failure["index"],successful_index=ok["index"],
                          precursor_failure=a,precursor_success=b))
    metrics={k:dict(Counter("higher" if r["precursor_failure"][k]>r["precursor_success"][k]
                     else "equal" if r["precursor_failure"][k]==r["precursor_success"][k]
                     else "lower" for r in pairs)) for k in signals(rows[0])}
    return dict(seed=n,stops=sum(not r["active"] for r in rows),
                silent_onset=sum(not r["active"] and r["position"]==0 for r in rows),
                matched=len(pairs),metrics=metrics,pairs=pairs)


if __name__=="__main__":
    d=Path(sys.argv[1])
    result=[matched(d,n) for n in (42,43)]
    with (d/"readiness.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
