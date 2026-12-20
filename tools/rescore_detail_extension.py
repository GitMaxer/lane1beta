"""Audit growth, fatigue, individual receptor and matched final-window interventions."""
import json
import sys
from pathlib import Path
from statistics import mean
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from rescore_population_credit import load,require,select
from rescore_voice_details import summary,verify
from voice_detail_growth_data import evaluation,NEW_OBJECTS


def totals(rows):
    for r in rows:
        require(r["exact"]==(r["ids"]==r["gold"])==(r["answer"]==r["expected"]
                and r["finish"]=="learned_eos"),"Ambiguous reported score")
    out=summary(rows)
    out.pop("examples")
    out["ticks"]=sum(sum(r["ticks"]) for r in rows)
    out["spikes"]=sum(sum(r["spikes"]) for r in rows)
    return out


def growth(d,n):
    log=load(d,f"growth{n}")
    update=select(log,"commit")[0]
    spec=select(log,"expand")[0]
    ref=load(d,f"direct{n}")
    before=select(ref,"spec")[0]
    require(before["W"]==spec["base"] and spec["ids"][:30]==before["ids"]
            and update["ids"]==spec["ids"],"Incorrect base")
    words={s.strip():i for s,i in zip(spec["words"],spec["ids"],strict=True)}
    expected=[(k,i,p,a) for k,rows in evaluation() for i,(p,a) in enumerate(rows)]
    lessons=select(log,"observed")
    require(len(lessons)==20 and len(set(l["uid"] for l in lessons))==20,"Duplicate receipts")
    committed=[l for l in lessons if all(l["observed"])]
    require(sum(len(l["flags"]) for l in committed)==sum(update["support"])-sum(
            select(load(d,f"train{n}"),"checked")[-1]["support"]),"Credit count mismatch")
    results=dict(committed=len(committed),total_support=sum(update["support"]),
                 new_support=update["support"][30:])
    transitions=load(d,f"transition{n}")
    before_support=sum(update["support"])-sum(len(l["flags"]) for l in committed)
    lexical,following=select(transitions,"local_fit")
    require(len(lexical["partial"])==len(following["partial"])==len(lessons),"Partial coverage")
    for ep in committed:
        positions=[]
        linked=set()
        start=0
        for segment in ep["targets"]:
            for j,t in enumerate(segment):
                if t in set(spec["ids"][30:]):
                    positions.append(start+j)
                    linked.add(start+j)
                    if j+1<len(segment):
                        linked.add(start+j+1)
            start+=len(segment)
        require(lexical["partial"][ep["uid"]]==positions and
                following["partial"][ep["uid"]]==sorted(linked),"Illegal temporal support")
    for t in (lexical,following):
        require(sum(t["support"])==before_support+t["rows"],"Wrong partial support")
    for arm in ("direct","grown","selective","lexical","successor"):
        source=(transitions if arm in ("lexical","successor") else
                load(d,f"adapt{n}") if arm=="selective" else log)
        rows=select(source,"free",arm=arm)
        require([(r["group"],r["index"],r["prompt"],r["expected"]) for r in rows]==expected,
                "Unaligned challenge")
        require(all(r["novel"]==(r["expected"].split()[3] in NEW_OBJECTS) for r in rows),
                "Incorrect group")
        width=30 if arm=="direct" else 34
        verify(rows,spec["ids"][:width],words,width=width)
        results[arm]={k:totals([r for r in rows if r["novel"]==v]) for k,v in
                      (("new",True),("old",False))}
        results[arm]["stable"]=sum(r["exact"] and rows[-i-1]["exact"] for i,r in enumerate(rows[:16]))
        if arm=="selective":
            results["selection"]=select(source,"channel")[0]
        if arm in ("lexical","successor"):
            results[arm]["training_positions"]=select(source,"local_fit",arm=arm)[0]["rows"]
    return results


def cycle(d,n):
    log=load(d,f"cycle{n}")
    start=select(log,"branch")
    require(len(start)==4 and len({r["parent"] for r in start})==1 and
            all(r["state"]==start[0]["state"] for r in start),"Unmatched fatigue")
    intervals=select(log,"interval")
    require([r["arm"] for r in intervals]==["sleep","quiet"] and
            intervals[0]["duration"]==intervals[1]["duration"],"Unmatched rest")
    out=dict(intervals=intervals)
    ref=select(log,"free",arm="uninterrupted")
    for arm in ("uninterrupted","no_nicotinic","sleep","quiet"):
        rows=select(log,"free",arm=arm)
        if arm=="sleep" and not intervals[0]["completed"]:
            require(not rows,"Asleep generation")
            continue
        require(len(ref)==len(rows)==16 and all(
            (r["prompt"],r["index"],r["gold"])==(b["prompt"],b["index"],b["gold"])
            for r,b in zip(rows,ref)),"Different evaluation")
        require(all(r["before"]["tick"]==r["before"]["clock"] and
                    r["after"]["tick"]==r["after"]["clock"] for r in rows),"Clock mismatch")
        if arm=="no_nicotinic":
            require(all(r["contact_first"][1]==r["contact_first"][2] for r in rows)
                    and ref[0]["contact_first"][:2]==rows[0]["contact_first"][:2]
                    and ref[0]["contact_first"][2]!=rows[0]["contact_first"][2],"Invalid receptor control")
        out[arm]=dict(**totals(rows),changed=sum(r["ids"]!=b["ids"] for r,b in zip(rows,ref)),
                      mean_turn_gain=mean(r["gain_avg"] for r in rows),
                      onset_raster_changes=sum(r["raster"][0]!=b["raster"][0] for r,b in zip(rows,ref)))
    return out


def forks(d,n):
    baseline=select(load(d,f"direct{n}"),"free")
    log=load(d,f"fork{n}")
    cutoff=select(log,"spec")[0]["through"]
    expected={(r["group"],r["index"]):r for r in baseline if max(r["ticks"])>cutoff}
    out={}
    parents={}
    for arm in ("last-arbor","last-cohort"):
        rows=select(log,"fork",arm=arm)
        require(len(rows)==len(expected),"Missing trials")
        parent_map={}
        for r in rows:
            key=r["group"],r["index"]
            base=expected[key]
            require(key not in parent_map and r["prior"]==base["finish"] and
                    r["prior_ids"]==base["ids"] and r["gold"]==base["gold"] and
                    r["prior_exact"]==base["exact"],"Unmatched local trial")
            parent_map[key]=r["parent"]
        if parents:
            require(parent_map==parents,"Intervention parent mismatch")
        parents=parent_map
        silent=[r for r in rows if r["prior"]=="no_mesh_event"]
        clean=[r for r in silent if r["prior_ids"]==r["gold"][:len(r["prior_ids"])]]
        require(all(r["ids"][:len(r["prior_ids"])]==r["prior_ids"] for r in silent),
                "Changed a token before the silent decision")
        out[arm]=dict(cases=len(rows),prior_silent=len(silent),
                      resumed=sum(len(r["ids"])>len(r["prior_ids"]) for r in silent),
                      rescued=sum(r["exact"] for r in silent),
                      clean_prefix=len(clean),rescued_clean=sum(r["exact"] for r in clean),
                      lost=sum(r["prior_exact"] and not r["exact"] for r in rows),
                      gained=sum(not r["prior_exact"] and r["exact"] for r in rows),
                      wakes=sum(e["wakes"] for r in rows for e in r["redistribution"]),
                      max_layer_error=max((e["layer_error"] for r in rows for e in r["redistribution"]),default=0))
    return out


def preservation(d):
    log=load(d,"preservation")
    out={}
    for arm in ("direct","grown","selective","partial_lexical","partial_successor"):
        rows=select(log,"retention",arm=arm)
        require(len({(r["seed"],r["group"],r["index"]) for r in rows})==len(rows)==128,
                "Incomplete preservation test")
        correct=[r for r in rows if r["originally_exact"]]
        out[arm]=dict(original=len(correct),changed=sum(r["first"] is not None for r in rows),
                      changed_exact=sum(r["first"] is not None for r in correct))
    return out


if __name__=="__main__":
    d=Path(sys.argv[1])
    data={n:dict(growth=growth(d,n),forks=forks(d,n)) for n in (42,43)}
    data[43]["cycle"]=cycle(d,43)
    data["preservation"]=preservation(d)
    with (d/"extension.json").open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
