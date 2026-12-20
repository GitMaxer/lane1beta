"""Audit mixed stories and first-token interventions independently, without a model."""
from pathlib import Path
import math
import sys
import json
from statistics import mean
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from voice_interleaved import schedules
from rescore_voice_cells import load,require,select,choice


def audit(folder,seed,*,relations=False):
    out={}
    ref=load(folder,f"free_joint{seed}")
    base,=select(ref,"spec")
    names={r["expected"]:r["target"] for r in select(ref,"free")}
    require(len(names)==len(set(names.values()))==4,"Name mapping")
    ids=base["ids"]
    require(set(ids)==set(names.values())|{13,50256} and len(ids)==6,"Vocabulary mismatch")
    originals={r["prompt"].split(". ")[0]+"." for r in select(ref,"free")}
    originals.update(r["prompt"].split(". ")[0]+"." for r in select(load(folder,f"record{seed}"),"onset"))
    items=[(h,i,t) for h,run in enumerate(schedules()) for i,t in enumerate(run)]
    require(len({t["event"] for _,_,t in items}-originals)==8,"Event reuse")
    cross=load(folder,"crossfit")
    stamp,=select(cross,"profile",seed=seed)
    reference={}
    arms=["original","joint","separate"]
    if relations:
        from voice_relation_fit import MATCHINGS
        fits=load(folder,f"relations{seed}")
        arms.extend(MATCHINGS)
    for arm in arms:
        log=load(folder,f"mixed_{arm}{seed}")
        spec,=select(log,"spec")
        require(spec["ids"]==ids and spec["seed"]==seed and spec["arm"]==arm and
                spec["parent"]==base["parent"]==log[-1]["parent"],"State or profile mismatch")
        if arm!="original":
            projector=base["projector"]
            require(projector==stamp["projector"],"Unverified W")
            if arm not in ("joint","separate"):
                check,=select(fits,"fitted",arm=arm)
                projector=check["projector"]
            require(spec["projector"]==projector and spec["correction"]==stamp["correction"],
                    "Drift in W or transfer")
        else:
            native,=select(load(folder,f"free_original{seed}"),"spec")
            require(spec["projector"]==native["projector"],"Baseline changed")
        rows=select(log,"free")
        require(len(rows)==32,"Missing responses")
        cf=[]
        nll=[]
        for (h,i,t),r in zip(items,rows,strict=True):
            target=names[t["expected"]]
            require((r["prompt"],r["expected"],r["target"],r["condition"],r["index"])==
                    (t["prompt"],t["expected"],target,h,i),"Wrong prompt or target")
            require(r["exact"]==(r["ids"]==[target,13,50256])==
                    (r["answer"]==r["expected"] and r["finish"]=="learned_eos"),"Text mismatch")
            if i==0:
                require(reference.setdefault(h,r["raster"])==r["raster"],"First onset is not paired")
            if not r["event_present"]:
                require(not r["ids"] and not r["alternatives"],"Silent response synthesized")
                continue
            require(r["ids"] and r["ids"][0]==choice(r["scores"],ids),"Unexpected first token")
            best=max(r["scores"])
            nll.append(math.log(sum(math.exp(s-best) for s in r["scores"]))+best-r["scores"][ids.index(target)])
            if arm!="original":
                alt=r["alternatives"]
                require(alt["joint" if arm=="joint" else "separate"]==r["scores"],
                        "Bad same-state reconstruction")
                j,s=(choice(alt[k],ids) for k in ("joint","separate"))
                cf.append((j==target,s==target,j!=s,t["wording"]))
        def hits(key,val):
            return sum(r["exact"] for (_,_,t),r in zip(items,rows) if t[key]==val)
        wrong=[dict(prompt=r["prompt"],answer=r["answer"],expected=r["expected"])
               for r in rows if not r["exact"]]
        out[arm]=dict(n=len(rows),full=sum(r["exact"] for r in rows),
            first=sum(r["ids"][:1]==[r["target"]] for r in rows),
            all_four=sum(all(r["exact"] for (_,_,t),r in zip(items,rows) if t["event"]==event)
                         for event in {t["event"] for _,_,t in items}),
            canonical=hits("wording","canonical"),variant=hits("wording","variant"),
            direct=hits("form","direct"),inverse=hits("form","inverse"),
            giver=hits("role","giver"),receiver=hits("role","receiver"),
            first_half=sum(r["exact"] for r in rows if r["index"]<8),
            second_half=sum(r["exact"] for r in rows if r["index"]>=8),
            silent=len(rows)-len(nll),first_nll=mean(nll) if nll else None,
            intrusion=sum(r["answer"] not in (t["giver"]+".",t["receiver"]+".")
                          for (_,_,t),r in zip(items,rows)),wrong=wrong)
        if cf:
            out[arm]["onset_on_this_history"]={w:dict(
                changes=sum(p for a,b,p,k in cf if k==w),n=sum(k==w for *_,k in cf),
                wins=sum(b and not a for a,b,_,k in cf if k==w),
                losses=sum(a and not b for a,b,_,k in cf if k==w))
                for w in ("canonical","variant")}
    return out


if __name__=="__main__":
    d=Path(sys.argv[1])
    if sys.argv[2:] not in ([],["--relations"]):
        raise SystemExit("Expected folder [--relations]")
    relations=bool(sys.argv[2:])
    summary={n:audit(d,n,relations=relations) for n in (42,43)}
    with (d/("mixed_relations.json" if relations else "mixed.json")).open("x",encoding="utf-8") as file:
        json.dump(summary,file,indent=2,allow_nan=False)
    print(json.dumps(dict(stage="checked",seeds=list(summary))))
