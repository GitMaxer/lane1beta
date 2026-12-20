"""Recount decisions from individual records, excluding interrupted jobs."""
from __future__ import annotations

import json
from pathlib import Path
import math
from statistics import median, mean
import sys


def require(ok,where):
    if not ok:
        raise ValueError(where)


def load(d,name):
    text=(d/(name+".log")).read_text(encoding="utf-8").splitlines()
    rows=[json.loads(line) for line in text if line.startswith("{")]
    require(rows and rows[-1]["stage"]=="checked",name)
    return rows


def select(rows,stage,**filters):
    return [r for r in rows if r["stage"]==stage and all(r[k]==v for k,v in filters.items())]


def address_stats(pairs):
    def block(k):
        return dict(median_norm=median(a["blocks"][k]["norm"] for a,_ in pairs),
                    median_logit_range=median(a["blocks"][k]["span"] for a,_ in pairs))
    for a,_ in pairs:
        blocks=a["blocks"]
        predictions=[sum(v["logits"][i] for v in blocks.values()) for i in range(len(a["ids"]))]
        require(max(abs(l-r) for l,r in zip(predictions,a["scores"],strict=True))<1.e-5,
                "Block decomposition")
        top=max(range(len(predictions)),key=predictions.__getitem__)
        require(a["ids"][top]==a["winner"],"Argmax")
        witness=a["worst_scores"]
        gap=witness[top]-max(v for i,v in enumerate(witness) if i!=top)
        require(abs(gap-a["worst_gap"])<1.e-5 and a["worst_gap"]<=a["gap"]+1.e-5,
                "Adversarial address witness")
    return dict(n=len(pairs),first=sum(a["winner"]==t for a,t in pairs),
        top_without=sum(a["without_address"]==t for a,t in pairs),
        protected=sum(a["worst_gap"]>0 for a,t in pairs),
        min_worst_gap=min(a["worst_gap"] for a,t in pairs),
        sensitive=sum(a["changed_rolls"]>0 for a,t in pairs),
        flips=sum(a["changed_rolls"] for a,t in pairs),
        shifts=sum(a["shifts"] for a,t in pairs),
        removed_changes=sum(a["without_address"]!=a["winner"] for a,t in pairs),
        help=sum(a["winner"]==t and a["without_address"]!=t for a,t in pairs),
        harm=sum(a["winner"]!=t and a["without_address"]==t for a,t in pairs),
        blocks={k:block(k) for k in pairs[0][0]["blocks"]})


def indexed(rows):
    by={(r["condition"],r["index"]):r for r in rows}
    keys={(c,i) for c in ("inverse","inverse_new","inverse_short","direct") for i in range(8)}
    require(len(rows)==len(by)==32 and set(by)==keys,"Incomplete episode blocks")
    return by


def compare(rows,ref):
    wins=losses=full=first=0
    for k,r in rows.items():
        b=ref[k]
        require((r["prompt"],r["expected"])==(b["prompt"],b["expected"]),"Unpaired")
        ok=r["answer"]==r["expected"] and r["finish"]=="learned_eos"
        require(r["full"]==ok and r["first"]==(r["ids"][:1]==[b["target"]]),"Score mismatch")
        full+=ok
        first+=r["first"]
        wins+=ok and not b["full"]
        losses+=b["full"] and not ok
    return dict(n=len(rows),full=full,first=first,wins=wins,losses=losses,
                ticks=sum(sum(r["ticks"]) for r in rows.values()))


def readout(d,seed,base):
    fit=load(d,f"fit{seed}")
    require(fit[-1]["projector"]==load(d,f"live{seed}_r1")[-1]["projector"],"Parent W")
    train=select(fit,"observation")
    require(len(train)==16 and {r["prompt"] for r in train}.isdisjoint(
            r["prompt"] for r in base.values()),"Training overlap")
    result={}
    for arm in ("frozen","population","address_control","all_rows"):
        (meta,)=select(fit,"fit",arm=arm)
        rows=indexed(select(fit,"paired",arm=arm))
        losses=[]
        for k,r in rows.items():
            b=base[k]
            scores=r["scores"]
            goal=b["address"]["ids"].index(b["target"])
            loss=math.log(sum(math.exp(s) for s in scores))-scores[goal]
            require(abs(loss-r["nll"])<1.e-5 and
                    r["correct"]==(scores.index(max(scores))==goal),"Paired loss")
            losses.append(loss)
        free=base if arm=="frozen" else indexed(select(fit,"generation",arm=arm))
        result[arm]=dict(delta=meta["delta"],pop_delta=meta["pop_delta"],n=meta["n"],
            fixed_correct=sum(r["correct"] for r in rows.values()),nll=mean(losses),
            stream=compare(free,base),
            address=address_stats([(r["address"],base[k]["target"]) for k,r in free.items()]))
    return result


def spans(d,seed):
    data=load(d,f"span{seed}")
    width=load(d,f"width{seed}")
    require(data[-1]["projector"]==width[-1]["projector"],"W changed in length test")
    require(len(select(data,"capture"))==32,"Missing lessons")
    result={}
    for size in ("single","long"):
        groups={}
        for arm,form in (("base","inverse"),("bound","inverse"),("bound","direct")):
            cases=select(data,"span",arm=arm,form=form,size=size)
            for r in cases:
                require((r["gold"]==r["ids"])==r["full"],"Span ID mismatch")
            groups[arm+"_"+form]=cases
        if size=="long":
            groups["pooled_inverse"]=select(width,"width",arm="pooled",item=size)
        result[size]=span_stats(groups)
    result["new"]=span_stats({a:select(width,"width",arm=a,item="new") for a in ("reference","pooled")})
    return result


def span_stats(groups):
    totals={}
    examples={}
    for name,cases in groups.items():
        require(len(cases)==16 and {r["index"] for r in cases}==set(range(16)),name)
        for r in cases:
            require((r["answer"]==r["expected"] and r["finish"]=="learned_eos")==r["full"],
                    "Decoded span mismatch")
            if "direct" not in name:
                key=(r["prompt"],r["expected"])
                require(examples.setdefault(r["index"],key)==key,"Unpaired span prompt")
        totals[name]=dict(n=len(cases),full=sum(r["full"] for r in cases),
            first=sum(r["first"] for r in cases),aligned=sum(r["aligned"] for r in cases),
            offsets=sorted({r["trace"]["offset"] for r in cases}),
            correct_onset_bad_finish=sum(r["first"] and not r["full"] for r in cases))
    return totals


def report(d,seed):
    initial=select(load(d,"address"),"address",seed=seed,split="heldout")
    require(len(initial)==8,"Missing archived decisions")
    output={"archive":address_stats([(r,r["target"]) for r in initial])}
    live=load(d,f"live{seed}_r1")
    base=indexed(select(live,"onset",arm="base"))
    for arm in ("train","base","adapt"):
        group=select(live,"onset",arm=arm)
        require(len(group)==(16 if arm=="train" else 32),"State cohort")
        require(all(r["coverage"] and r["ids"][0]==r["address"]["winner"] for r in group),
                "Missing event or winner")
        ab=address_stats([(r["address"],r["target"]) for r in group])
        ab["median_ticks"]=median(r["onset_ticks"] for r in group)
        ab["active_cells"]=sum(len(r["fired"]) for r in group)
        if arm!="train":
            ab["stream"]=compare(indexed(group),base)
        if arm=="adapt":
            require(all(r["calls"]==2*r["onset_ticks"] and r["changed"] for r in group),
                    "Missing local intervention")
            ab["max_norm_error"]=max(r["norm_error"] for r in group)
        output[arm]=ab
    output["learning"]=readout(d,seed,base)
    output["roles"]=spans(d,seed)
    return output


if __name__=="__main__":
    d=Path(sys.argv[1])
    summary={str(n):report(d,n) for n in (42,43)}
    with (d/"results.json").open("x",encoding="utf-8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    print("Validated both seeds, all branches and paired scores")
