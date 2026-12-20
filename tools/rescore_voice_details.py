"""Audit choices, real continuations and paired interventions from JSONL only."""
from pathlib import Path
from collections import Counter
import json
import math
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_population_credit import load,require,select
from voice_detail_data import evaluation
from voice_detail_transfer import probes


def rows(d,stem,stage):
    return [r for l in (d/f"{stem}.log").read_text(encoding="utf-8").splitlines()
            if l.startswith("{") and (r:=json.loads(l)).get("stage")==stage]


def verify(items,ids,pieces,*,width=30):
    require(len(ids)==len(set(ids))==width and len(items)>0,"Incomplete coverage")
    for r in items:
        gold=r["gold"]
        actual=r["ids"]
        require(gold==[pieces[s] for s in r["expected"][:-1].split()]+[13,50256],"Teacher mismatch")
        require(r["exact"]==(gold==actual)==(r["answer"]==r["expected"] and
                r["finish"]=="learned_eos"),"Inconsistent exact flag")
        require(len(r["detail"])==len(actual)+int(r["finish"]=="no_mesh_event"),"Wrong step count")
        for i,s in enumerate(r["detail"]):
            z=s["scores"]
            require(len(z)==len(ids) and all(map(math.isfinite,z)),"Vocabulary changed")
            if i<len(actual):
                require(s["active"] and actual[i]==ids[z.index(max(z))],"Unexplained choice")
            else:
                require(not s["active"],"Missing an active choice")


def summary(items):
    def first(r):
        return next((str(i) for i,t in enumerate(r["gold"]) if r["ids"][i:i+1]!=[t]),"exact")
    return dict(n=len(items),full=sum(r["exact"] for r in items),text=sum(
        r["answer"]==r["expected"] for r in items),first_error=dict(Counter(map(first,items))),
        prefix=[sum(r["ids"][:j]==r["gold"][:j] for r in items) for j in range(1,10)],
        finish=dict(Counter(r["finish"] for r in items)),silent_after_correct_prefix=sum(
        r["finish"]=="no_mesh_event" and r["ids"]==r["gold"][:len(r["ids"])] for r in items),
        examples=[{k:r[k] for k in ("prompt","expected","answer","finish")} for r in items])


def language(d,n,stem,pieces):
    log=load(d,stem+str(n))
    ids=select(log,"spec")[0]["ids"]
    items=select(log,"free")
    verify(items,ids,pieces)
    plan=[(group,i,p,a) for group,group_rows in evaluation() for i,(p,a) in enumerate(group_rows)]
    require(plan==[(r["group"],r["index"],r["prompt"],r["expected"]) for r in items],"Questions changed")
    by_prompt=Counter(r["prompt"] for r in items if r["exact"])
    pairs=[]
    for i in range(32):
        a,b=items[i],items[-1-i]
        require(a["prompt"]==b["prompt"] and a["group"]!=b["group"],"Unpaired session")
        pairs.append(sorted([a,b],key=lambda r:r["index"]))
    def timing(k):
        half=[p[k] for p in pairs]
        return dict(n=len(half),full=sum(r["exact"] for r in half),
                    no_event=sum(r["finish"]=="no_mesh_event" for r in half),
                    onset_ticks=sum(r["ticks"][0] for r in half),
                    onset_spikes=sum(r["spikes"][0] for r in half))
    return dict(**summary(items),both_orders=sum(v==2 for v in by_prompt.values()),
                early=timing(0),late=timing(1),
                silent_decisions=[dict(index=r["index"],group=r["group"],position=len(r["ids"]),
                                      spikes=r["spikes"][-1],winners=r["winners"][-1],ticks=r["ticks"][-1])
                                  for r in items if r["finish"]=="no_mesh_event"],
                both_views=sum(a["exact"] and b["exact"] for a,b in zip(items[::2],items[1::2],strict=True)),
                by_role={verb:sum(r["exact"] for r in items if f" {verb} " in r["expected"])
                         for verb in ("sent","got")})


def transfer(d,n,stem,pieces):
    log=load(d,stem+str(n))
    ids=select(log,"spec")[0]["ids"]
    results={}
    for mode in (("full","off","new_phrase") if stem=="neutral" else ("full","off")):
        items=select(log,"transfer",group=mode)
        verify(items,ids,pieces)
        require([(row["prompt"],row["expected"]) for row in items]==[
            (p.replace("the item?","the package?") if mode=="new_phrase" else p,a)
            for p,a in probes()],"Neutral wording changed")
        results[mode]=summary(items)
    return results


def causal(d,n,stem):
    log=rows(d,stem,"intervention")
    require(any(r["seed"]==n and r["rollouts"]==64 for r in rows(d,stem,"verified")),"No causal audit")
    result={}
    for i,field in enumerate(("object","time"),1):
        a=select(log,"intervention",seed=n,field=i)
        pos=3 if field=="object" else 6
        eligible=select(load(d,f"direct{n}"),"free")
        prefix=[r for r in eligible if r["ids"][:pos]==r["gold"][:pos]]
        require(len(a)==sum(len(r["ids"])>pos for r in prefix),"Wrong intervention denominator")
        result[field]=dict(total=len(eligible),mismatched_or_short_prefix=len(eligible)-len(prefix),
                           no_decision=len(prefix)-len(a),reached=len(a),
                           correct=sum(r["original"]==r["target"] for r in a),
                           ablated=sum(r["off"]==r["target"] for r in a),
                           unrelated_off=sum(r["other_off"]==r["target"] for r in a),
                           donor_chosen=sum(r["swapped"]==r["donor"] for r in a))
    return result


def retention(d,n,pieces):
    log=load(d,"legacy"+str(n))
    ids=select(log,"spec")[0]["ids"]
    result={}
    for task in ("focus","longer","independent","names"):
        new=select(log,"legacy",task=task)
        verify(new,ids,pieces)
        old=select(load(d.parent/"voice_event_focus",task+"_axis"+str(n)),"free")
        require(len(new)==len(old)==32 and all(
            (a["group"],a["prompt"],a["gold"],a["exact"])==(b["group"],b["prompt"],b["gold"],b["prior"])
            for a,b in zip(old,new,strict=True)),"Legacy mismatch")
        result[task]=dict(n=len(new),prior=sum(x["prior"] for x in new),now=sum(x["exact"] for x in new),
                          gained=sum(x["exact"] and not x["prior"] for x in new),
                          lost=sum(x["prior"] and not x["exact"] for x in new),
                          cue_reads=sum(any(s["detail_norm"] for s in x["detail"]) for x in new))
    return result


def rescore(d):
    result={}
    for n in (42,43):
        spec=select(load(d,f"direct{n}"),"spec")[0]
        pieces={s.strip():i for s,i in zip(spec["vocabulary"],spec["ids"],strict=True)}
        report={key:language(d,n,key,pieces) for key in ("speech","stable","direct")}
        report.update({key:transfer(d,n,key,pieces) for key in ("transfer","neutral")})
        report["causal"]=causal(d,n,"counterfactual")
        report["prior"]=retention(d,n,pieces)
        report["training"]=rows(d,f"train{n}","teacher")[0]
        result[str(n)]=report
    return result


if __name__=="__main__":
    d=Path(sys.argv[1])
    payload=json.dumps(rescore(d),indent=2,ensure_ascii=False,allow_nan=False)
    with (d/"results.json").open("x",encoding="utf-8") as file:
        file.write(payload+"\n")
