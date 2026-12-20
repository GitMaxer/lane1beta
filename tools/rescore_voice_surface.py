"""Audit query calibration and balanced surface-order learning against saved event tapes."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_selective_fit import read
from voice_crossed import additional
from voice_selective_data import independent
from rescore_voice_selective import (coverage,plan,verify_rows,score_mixed,load,
                                     require,select,mixed,NAMES)


def counts(rows):
    failures={}
    for r in rows:
        if not r["exact"]:
            pos=next((str(i) for i,t in enumerate(r["gold"]) if r["ids"][i:i+1]!=[t]),"suffix")
            failures[pos]=failures.get(pos,0)+1
    return dict(n=len(rows),full=sum(r["exact"] for r in rows),first_error=failures,
                first=sum(r["ids"][:1]==r["gold"][:1] for r in rows),
                second=sum(r["ids"][4:5]==r["gold"][4:5] for r in rows),
                verb=sum(r["ids"][1:2]==r["gold"][1:2] for r in rows),
                outside=sum(bool(r["ids"]) and r["ids"][0] not in r["gold"][::4] for r in rows),
                learned_eos=sum(r["finish"]=="learned_eos" for r in rows))


def breakdown(rows):
    """Localize the first failed decision and avoid counting errors induced by a wrong prefix."""
    out={}
    for relation,verbs in (("transfer",{"gave","got"}),("loan",{"lent","borrowed"})):
        group=[r for r in rows if r["expected"].split()[1] in verbs]
        start=[r for r in group if r["ids"][:1]==r["gold"][:1]]
        before_second=[r for r in start if r["ids"][:4]==r["gold"][:4]]
        out[relation]=dict(counts(group),verb_after_first=sum(r["ids"][1:2]==r["gold"][1:2] for r in start),
                           prefix4=len(before_second),partner_after_prefix4=sum(
                               r["ids"][4:5]==r["gold"][4:5] for r in before_second),
                           repeated_after_prefix4=sum(r["ids"][4:5]==r["gold"][:1] for r in before_second))
    require(sum(s["n"] for s in out.values())==len(rows),"Missing action")
    return out


def continuity(rows):
    """Same question, different preceding events. Compare before vs after the first token."""
    groups={}
    for r in rows:
        groups.setdefault(r["prompt"],[]).append(r)
    require(all(len(p)==2 and p[0]["gold"]==p[1]["gold"] and
                p[0]["group"].startswith("forward") and p[1]["group"].startswith("reverse")
                for p in groups.values()),"Missing state pair")
    values=list(groups.values())
    return dict(pairs=len(values),stable_first=sum(a["ids"][:1]==b["ids"][:1]!=[] for a,b in values),
                first_both_correct=sum(a["ids"][:1]==b["ids"][:1]==a["gold"][:1] for a,b in values),
                both_correct=sum(a["exact"] and b["exact"] for a,b in values),
                one_correct=sum(a["exact"]!=b["exact"] for a,b in values),
                same_wrong=sum(not a["exact"] and a["ids"]==b["ids"] for a,b in values))


def verify(d,n,arm,baseline,commit,schedule,ids,tokens,*,blind=False):
    import torch
    stem=("surface_" if arm in ("same","cross") else "mixed_")+arm
    if blind:
        stem="independent_"+arm
    job=load(d,stem+str(n))
    spec,=select(job,"spec")
    require(spec["ids"]==ids and spec["seed"]==n and spec["arm"]==arm and
            spec["projector"]==commit["projector"] and
            spec["parent"]==job[-1]["parent"]==baseline["parent"] and job[-1]["stage"]=="checked"
            and spec["cfg"]==baseline["cfg"] and spec["max_tokens"]==10 and
            spec["beam"]==spec["branch"]==1 and not spec["ngrams"],"Inconsistent conditions")
    rows=select(job,"free")
    verify_rows(rows,plan(schedule),ids,tokens)
    tape=read(d,"trajectory_"+stem,n)
    profile=read(d,arm,n)
    require(voice.fingerprint(profile["W"])==spec["projector"],"Wrong matrix")
    active=0
    first_features=[]
    for r,trace in zip(rows,tape,strict=True):
        require(voice.fingerprint(trace)==r["x_hash"],"Changed features")
        first_features.append(voice.fingerprint(trace[0]))
        for x,step in zip(trace,r["detail"],strict=True):
            if step["active"]:
                torch.testing.assert_close(x@profile["W"],torch.tensor(step["scores"]))
                active+=1
    voice.record(stage="verified",arm=arm,seed=n,active=active,records=len(rows),blind=blind,
                 unique_onsets=len(set(first_features)),summary=counts(rows))
    return rows


def surface(d,n,ids,tokens,training,spec):
    job=load(d,f"order{n}")
    meta,=select(job,"spec")
    require(meta["source"]==spec["projector"] and meta["parent"]==spec["parent"]==
            job[-1]["parent"] and job[-1]["stage"]=="checked","Source mismatch")
    obs=select(job,"observed")
    require(len(obs)==32 and all(all(r["flags"]) for r in obs) and
            select(job,"support")[0]["matched"]==list(range(16)),"Unequal support")
    schedule=[(g,b) for g,b in mixed() if g.startswith("forward")]
    schedule.append(("fresh",voice.read(d/"fresh.json")))
    arms={}
    for i,arm in enumerate(("same","cross")):
        for (uid,pair,batch),r in zip(additional(bool(i)),obs[16*i:16*(i+1)],strict=True):
            require(r["uid"]==uid and r["views"]==[list(v) for v in batch] and
                    r["targets"]==[[tokens[w] for w in a[:-1].split()]+[13,50256]
                                   for _,a in batch],"Lesson drift")
            training.update(p for p,a in batch)
        require(not training.intersection(p for _,_,p,a in plan(schedule)),"Leaked prompt")
        c,=select(job,"commit",arm=arm)
        if i:
            require(c["support"]==previous,"Unmatched teaching counts")
        previous=c["support"]
        arms[arm]=verify(d,n,arm,spec,c,schedule,ids,tokens)
    result={}
    for subset,sl in (("forward",slice(0,32)),("fresh",slice(32,None))):
        x,y=arms["same"][sl],arms["cross"][sl]
        result[subset]={k:counts(v[sl]) for k,v in arms.items()}
        result[subset]["paired"]=dict(gained=sum(b["exact"] and not a["exact"] for a,b in zip(x,y)),
                                      lost=sum(a["exact"] and not b["exact"] for a,b in zip(x,y)))
    return result

def routes(d,n,ids,tokens,spec):
    import torch
    orig=read(d,"axis",n)
    results={}
    base=verify(d,n,"axis",spec,spec,list(mixed()),ids,tokens)
    prev=base
    old=None
    for arm in ("phase","width"):
        log=f"verify_{arm}{n}"
        data=load(d,log)
        # 42 committed before an attempted second interop-thread initialization.
        # The independent fresh-process check of its stored map is mandatory.
        commit,=select(data,"commit",seed=n)
        meta,=select(data,"spec",seed=n)
        require(meta["source"]==spec["projector"]==commit["projector"] and
                meta["parent"]==spec["parent"] and commit["arm"]==arm,"Parent mismatch")
        prof=read(d,arm,n)
        require(all(torch.equal(orig["role_basis"][k],v) for k,v in prof["role_basis"].items())
                and torch.equal(orig["W"],prof["W"]) and prof["frozen"]==orig["frozen"] and
                all(torch.equal(orig["memory"][k],prof["memory"][k]) for k in voice.BANK)
                and all(torch.equal(orig["phase_map"][k],prof["phase_map"][k]) for k in ("center","rms")),
                "More than phase changed")
        if arm=="phase":
            require(prof["phase_map"]["span_maps"]==meta["maps"],"Wrong maps")
        else:
            require(prof["phase_map"]["span_maps"]==meta["maps"] and
                    prof["phase_map"]["span_widths"]==meta["widths"],"Width drift")
        trace={}
        for key in ("axis",arm):
            records=select(data,"route",seed=n,arm=key)
            trace[key]={r["prompt"]:r for r in records}
            require(len(records)==len(trace[key])==32 and set(trace[key])=={r["prompt"] for r in base},
                    "Incomplete phase trace")
            for r in records:
                answer=next(row["expected"] for row in base if row["prompt"]==r["prompt"])
                people=answer[:-1].split()[::4]
                sites=[(s or "").strip() for s in r["sites"]]
                require(len(set(people).intersection(sites))==r["matched"],"Bad span coverage")
        if old is None:
            old=trace["axis"]
            results["axis"]=dict(full=score_mixed(base),by_action=breakdown(base),continuity=continuity(base),
                                 both_names=sum(r["matched"]==2 for r in old.values()))
            last=old
        require(all(r["ordered"]==old[p]["ordered"] for p,r in trace["axis"].items()),"Input drift")
        change={p for p,r in trace[arm].items() if r["ordered"]!=last[p]["ordered"]}
        rows=verify(d,n,arm,spec,commit,list(mixed()),ids,tokens)
        split={}
        for changed in (True,False):
            which=[i for i,r in enumerate(rows) if (r["prompt"] in change)==changed]
            split["changed" if changed else "unchanged"]=dict(
                before=counts([prev[i] for i in which]),after=counts([rows[i] for i in which]),
                different_features=sum(rows[i]["x_hash"]!=prev[i]["x_hash"] for i in which),
                different_first_raster=sum(rows[i]["detail"][0]["raster"]!=prev[i]["detail"][0]["raster"]
                                           for i in which))
        results[arm]=dict(full=score_mixed(rows),by_action=breakdown(rows),continuity=continuity(rows),
                          versus_previous=split,
                          both_names=sum(r["matched"]==2 for r in trace[arm].values()))
        prev=rows
        last=trace[arm]
    job=load(d,f"refresh{n}")
    commit,=select(job,"commit")
    require(select(job,"spec")[0]["source"]==spec["projector"],"Unexpected initial W")
    rows=verify(d,n,"refresh",spec,commit,list(mixed()),ids,tokens)
    before=read(d,"width",n)
    after=read(d,"refresh",n)
    require(before["experience"]==after["experience"] and before["ids"]==after["ids"]
            and torch.equal(before["statistics"]["counts"],after["statistics"]["counts"])
            and all(torch.equal(v,after["role_basis"][k]) for k,v in before["role_basis"].items())
            and all(torch.equal(v,after["phase_map"][k]) if torch.is_tensor(v)
                    else v==after["phase_map"][k] for k,v in before["phase_map"].items()),
            "Not a matched exposure")
    results["refresh"]=dict(full=score_mixed(rows),by_action=breakdown(rows),continuity=continuity(rows),
                            replaced=len(commit["replaced"]),
                            skipped=len(commit["skipped"]),delta=commit["delta"])
    return results


def new_pairs(d,n,ids,tokens,spec,training):
    results={}
    schedule=list(independent())
    prompts={p for _,_,p,a in plan(schedule)}
    require(len(prompts)==16 and not prompts.intersection(training),"Invalid partition")
    for arm in ("axis","width","refresh"):
        commit=select(load(d,f"refresh{n}"),"commit")[0] if arm=="refresh" else spec
        rows=verify(d,n,arm,spec,commit,schedule,ids,tokens,blind=True)
        a,b=rows[:16],rows[16:][::-1]
        require([r["prompt"] for r in a]==[r["prompt"] for r in b],"Unpaired history")
        results[arm]=dict(all=counts(rows),by_action=breakdown(rows),continuity=continuity(rows),
                          both_correct=sum(x["exact"] and y["exact"] for x,y in zip(a,b)),
                          both_identical=sum(x["ids"]==y["ids"] for x,y in zip(a,b)))
    return results


def main(d):
    result={}
    for n in (42,43):
        ids,tokens,training=coverage(d,n,True)
        spec,=select(load(d,f"mixed_axis{n}"),"spec")
        result[n]=dict(surface=surface(d,n,ids,tokens,training,spec),
                       routes=routes(d,n,ids,tokens,spec),
                       independent=new_pairs(d,n,ids,tokens,spec,training))
    with (d/"surface.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    voice.record(stage="checked",seeds=list(result))


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    main(Path(sys.argv[1]))
