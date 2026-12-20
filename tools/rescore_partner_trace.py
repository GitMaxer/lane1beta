"""Independent recount of paired decisions and saved projection tapes. CPU only."""
from pathlib import Path
import json
import sys
import statistics
import collections
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_selective_fit import read
from rescore_voice_selective import coverage,plan,verify_rows,load,select,require
from rescore_voice_surface import continuity
from voice_selective_data import mixed,independent
import voice_partner_vocab as names
import voice_partner_length as longer

def aggregate(rows):
    failures=collections.Counter()
    hits=eligible=repeat=outside=0
    for r in rows:
        gold,pred=r["gold"],r["ids"]
        if not r["exact"]:
            failures[next((str(i) for i,t in enumerate(gold) if pred[i:i+1]!=[t]),"excess")]+=1
        idx=len(gold)-3
        if pred[:idx]==gold[:idx]:
            eligible+=1
            hits+=int(pred[idx:idx+1]==[gold[idx]])
            repeat+=int(pred[idx:idx+1]==gold[:1])
            outside+=int(len(pred)>idx and pred[idx] not in (gold[0],gold[idx]))
    return dict(n=len(rows),first=sum(r["gold"][:1]==r["ids"][:1]for r in rows),
                full=sum(r["exact"]for r in rows),eligible=eligible,partner=hits,
                repeat=repeat,outside=outside,first_failure=dict(failures),
                finishes=dict(collections.Counter(r["finish"]for r in rows)))
def interventions(d,n,arm,profile):
    import torch
    job=load(d,f"probe_{arm}{n}")
    spec,=select(job,"spec")
    ids=spec["ids"]
    require(ids==profile["ids"] and spec["projector"]==voice.fingerprint(profile["W"]) and
            job[-1]["parent"]==spec["parent"],"Probe profile mismatch")
    rows=select(job,"intervention")
    frames=read(d,"frames_"+arm,n)
    require(len(rows)==16==2*len(frames),"Missing minimal pair")
    summary={}
    for i,r in enumerate(rows):
        rec,donor=frames[i//2][::1 if i%2==0 else -1]
        require(r["eligible"] and all(rec["active"]) and all(donor["active"]) and
                rec["prefix"]==r["prefix"]==donor["prefix"] and len(r["prefix"])==4
                and r["target"]==rec["target"] and r["donor"]==donor["target"]
                and rec["ids"]==ids and r["raster"]==voice.fingerprint(
                    *(f["spikes_by_zone"] for f in rec["frames"])),"Damaged comparison")
        torch.testing.assert_close(rec["features"]@profile["W"],rec["scores"])
        require(rec["scores"].tolist()==r["comparisons"]["intact"]["scores"]==
                r["comparisons"]["restore"]["scores"],"Restore drift")
        for arm2,val in r["comparisons"].items():
            scores=val["scores"]
            require(len(scores)==len(ids) and val["winner"]==ids[scores.index(max(scores))],
                    "Invalid intervention winner")
            gap=scores[ids.index(r["target"])]-scores[ids.index(r["donor"])]
            require(abs(val["gap"]-gap)<1e-6,"Margin mismatch")
    for mode in ("intact","zero","rotate","donor","restore"):
        s=[r["comparisons"][mode] for r in rows]
        summary[mode]=dict(n=len(rows),source=sum(v["winner"]==r["target"] for v,r in zip(s,rows)),
                           donor=sum(v["winner"]==r["donor"] for v,r in zip(s,rows)),
                           gap=statistics.mean(v["gap"] for v in s),
                           rank=statistics.mean(v["rank"] for v in s),
                           flips=sum(v["winner"]!=r["comparisons"]["intact"]["winner"] for v,r in zip(s,rows)))
    return summary


def study(d,n,kind,old,ids,tokens):
    import torch
    module,stage,armed,raw=("newnames","grow","remember","expanded") if kind=="names" else (
                           "sending","teach","sendtrace","sendbase")
    job=load(d,f"{stage}{n}")
    spec,=select(job,"spec")
    require(spec["ids"][:len(ids)]==ids and len(spec["ids"])==len(ids)+2 and
            spec["source"]==voice.fingerprint(old["W"]) and
            spec["gate"]==voice.fingerprint(old["partner_gate"]),"Wrong parent")
    ids=spec["ids"]
    episodes=read(d,"events_"+module,n)
    base=read(d,"events_native"+("" if kind=="names" else "_send"),n)
    expected=names.lessons() if kind=="names" else longer.lessons()
    keep=select(job,"support")[0]["matched"]
    matched=[j for i in range(0,len(episodes),2) if all(all(e["flags"]) for e in episodes[i:i+2])
             for j in (i,i+1)]
    require(keep==matched,"Unmatched inclusion")
    oldcounts=old["statistics"]["counts"].tolist()
    counts=collections.Counter(dict(zip(old["ids"],oldcounts,strict=True)))
    from ziwago.cognition.language.partner_trace import read_population,counterpart
    for i,(ep,ctrl,row,lesson) in enumerate(zip(episodes,base,select(job,"observed"),expected,strict=True)):
        uid,persons,items=lesson
        require(ep["uid"]==row["uid"]==ctrl["uid"]==uid and
                row["views"]==[list(v) for v in items] and ctrl["targets"]==ep["targets"]==row["targets"]
                and ep["hash"]==row["hash"]==voice.fingerprint(ep["x"]) and
                ctrl["hash"]==voice.fingerprint(ctrl["x"]),"Training provenance")
        x=ctrl["x"].clone()
        cursor=0
        for (_,answer),targets in zip(items,ep["targets"],strict=True):
            for word,tok in zip(answer[:-1].split(),targets[:-2],strict=True):
                require(tokens.setdefault(word,tok)==tok,"Label changes identity")
            require(targets[-2:]==[13,50256],"Suffix mismatch")
            if i in matched:
                counts.update(targets)
                trace=counterpart(x[cursor,384:512])
                for j in range(cursor+1,cursor+len(targets)):
                    x[j,384:512]=read_population(x[j],trace,old["partner_gate"])
            cursor+=len(targets)
        if i in matched:
            require(torch.equal(x,ep["x"]),"Unmatched teaching representation")
    require(set(tokens.values())==set(ids)-{13,50256} and len(set(ids))==len(ids),"Vocabulary mismatch")
    for arm in (raw,armed):
        profile=read(d,arm,n)
        commit,=select(job,"commit",arm=arm)
        require(profile["ids"]==ids and voice.fingerprint(profile["W"])==commit["projector"]
                and commit["support"]==profile["statistics"]["counts"].tolist()==[counts[t] for t in ids],
                "Incorrect statistics or W")
    active=read(d,armed,n)
    require(torch.equal(active["partner_gate"],old["partner_gate"]),"Gate retrained")
    return active,ids

def evaluate(d,n,arm,group,ids,tokens):
    import torch
    from ziwago.cognition.language.partner_trace import activation,counterpart,read_population
    folder=d.parent/"voice_selective_memory" if arm=="refresh" else d
    profile=read(folder,arm,n)
    prefix=group+"_"+arm
    job=load(folder,prefix+str(n))
    spec,=select(job,"spec")
    W=profile["W"]
    require(spec["ids"]==profile["ids"]==ids and spec["seed"]==n and spec["arm"]==arm
            and spec["parent"]==job[-1]["parent"] and spec["projector"]==voice.fingerprint(W)
            and spec["max_tokens"]==10 and spec["beam"]==spec["branch"]==1 and not spec["ngrams"],
            "Unmatched rollout")
    rows=select(job,"free")
    schedule=dict(mixed=mixed,independent=independent,names=names.evaluation,longer=longer.evaluation)
    if group=="focus":
        from voice_focus_bench import evaluation
        schedule[group]=evaluation
    verify_rows(rows,plan(schedule[group]()),ids,tokens)
    tape=read(folder,"trajectory_"+prefix,n)
    active=0
    gate_stats=collections.defaultdict(list)
    same=collections.Counter()
    for r,trace in zip(rows,tape,strict=True):
        require(r["x_hash"]==voice.fingerprint(trace),"Modified event trace")
        partner=len(r["gold"])-3
        all_correct=True
        for i,(x,step) in enumerate(zip(trace,r["detail"],strict=True)):
            if not step["active"]:
                require(i==len(trace)-1 and r["finish"]=="no_mesh_event","Eventless vote")
                continue
            active+=1
            torch.testing.assert_close(x@W,torch.tensor(step["scores"]))
            if "partner_gate" in profile:
                if i==0:
                    memory=counterpart(x[384:512])
                require(step["trace"]==voice.fingerprint(memory),"Register drift")
                if i>0:
                    g=float(activation(x,profile["partner_gate"]))
                    require(abs(g-step["read_gate"])<1e-8,"Wrong retrieval gain")
                    if all_correct:
                        gate_stats["retrieval" if i==partner else "other"].append(g)
                    if "unbound_population" in step:
                        off=x.clone()
                        off[384:512]=torch.tensor(step["unbound_population"])
                        torch.testing.assert_close(read_population(off,memory,profile["partner_gate"]),
                                                   x[384:512],rtol=0,atol=0)
                        if all_correct and i==partner:
                            winning=ids[int((off@W).argmax())]
                            same["eligible"]+=1
                            same["on"]+=int(r["ids"][i]==r["gold"][i])
                            same["off"]+=int(winning==r["gold"][i])
                            same["changed"]+=int(winning!=r["ids"][i])
            all_correct=all_correct and r["ids"][i:i+1]==r["gold"][i:i+1]
    result=dict(all=aggregate(rows),continuity=continuity(rows),active=active,
                gate={k:dict(n=len(v),mean=statistics.mean(v)) for k,v in gate_stats.items()},
                same_state=dict(same))
    for label in sorted({r["expected"].split()[1] for r in rows}):
        result[label]=aggregate([r for r in rows if r["expected"].split()[1]==label])
    if group=="mixed":
        result["loan_new"]=aggregate([r for r in rows if r["expected"].split()[1] in ("lent","borrowed")
                                      and set(r["expected"][:-1].split()) & {"Jack","Rose"}])
    voice.record(stage="verified",seed=n,arm=arm,group=group,active=active,**result["all"])
    return result,spec["parent"],rows


def rescore(d,n):
    import torch
    prior=d.parent/"voice_selective_memory"
    ids,tokens,training=coverage(prior,n,True)
    base=read(prior,"refresh",n)
    trace=read(d,"trace",n)
    fit,=select(load(d,"fit_trace"),"commit",seed=n)
    require(fit["source"]==voice.fingerprint(base["W"]) and fit["projector"]==voice.fingerprint(trace["W"])
            and torch.equal(base["statistics"]["counts"],trace["statistics"]["counts"]),"Not matched")
    from voice_partner_fit import bank_for
    from ziwago.cognition.language.partner_trace import fit_gate
    bank=list(bank_for(prior,n,base))
    recomputed=fit_gate(torch.cat([x[1:] for x,_,_,_ in bank]),
                        torch.tensor([t==other for _,row,other,_ in bank for t in row[1:]]),
                        base["statistics"]["ridge"])
    require(torch.equal(recomputed,trace["partner_gate"]),"Calibration drift")
    result={"probe":{arm:interventions(d,n,arm,p) for arm,p in (("refresh",base),("trace",trace))}}
    def compare(group,arms,key):
        prev=None
        summary={}
        for arm in arms:
            rec,parent,rows=evaluate(d,n,arm,group,ids,tokens)
            summary[arm]=rec
            if prev is not None:
                require(parent==old_parent,"Different starting markers")
                matched=[(a,b) for a,b in zip(prev,rows,strict=True)
                         if a["ids"][:len(a["gold"])-3]==b["ids"][:len(b["gold"])-3]==a["gold"][:-3]]
                summary["common_prefix"]=dict(n=len(matched),
                    before=sum(a["ids"][len(a["gold"])-3:len(a["gold"])-2]==a["gold"][-3:-2] for a,b in matched),
                    after=sum(b["ids"][len(b["gold"])-3:len(b["gold"])-2]==b["gold"][-3:-2] for a,b in matched),
                    gained=sum(b["exact"] and not a["exact"] for a,b in zip(prev,rows)),
                    lost=sum(a["exact"] and not b["exact"] for a,b in zip(prev,rows)))
            prev,old_parent=rows,parent
        result[key]=summary
    for group in ("mixed","independent"):
        compare(group,("refresh","trace"),group)
    active,ids=study(d,n,"names",trace,ids,tokens)
    compare("names",("expanded","remember"),"names")
    active,ids=study(d,n,"longer",active,ids,tokens)
    compare("longer",("sendbase","sendtrace"),"longer")
    from voice_partner_fit import expanded_bank
    renewed=read(d,"retimed",n)
    review,=select(load(d,"fit_retimed"),"commit",seed=n)
    final_bank=list(expanded_bank(d,n))
    learned=fit_gate(torch.cat([x[1:] for x,_,_,_ in final_bank]),
                     torch.tensor([t==other for _,row,other,_ in final_bank for t in row[1:]]),
                     active["statistics"]["ridge"])
    require(review["projector"]==voice.fingerprint(renewed["W"]) and
            torch.equal(learned,renewed["partner_gate"]) and
            torch.equal(active["statistics"]["counts"],renewed["statistics"]["counts"])
            and active["experience"]==renewed["experience"],"Retiming source drift")
    result["longer"]["retimed"],parent,_=evaluate(d,n,"retimed","longer",ids,tokens)
    require(parent==select(load(d,f"longer_sendtrace{n}"),"spec")[0]["parent"],"State drift")
    for group,key,prior_arm in (("independent","old19","trace"),("names","old21","remember")):
        rec,parent,rows=evaluate(d,n,"sendtrace",group,ids,tokens)
        prior=load(d,f"{group}_{prior_arm}{n}")
        require(select(prior,"spec")[0]["parent"]==parent,"Retention state mismatch")
        before=select(prior,"free")
        require(all(a["prompt"]==b["prompt"] and a["gold"]==b["gold"] and
                    a["group"]==b["group"] for a,b in zip(before,rows,strict=True)),
                "Old task changed")
        rec["survival"]=dict(prior=sum(a["exact"] for a in before),
                             retained=sum(a["exact"] and b["exact"] for a,b in zip(before,rows)),
                             gained=sum(b["exact"] and not a["exact"] for a,b in zip(before,rows)))
        result[key]=rec
    return result


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    d=Path(sys.argv[1])
    summary={n:rescore(d,n) for n in (42,43)}
    with (d/"results.json").open("x",encoding="utf-8") as file:
        json.dump(summary,file,indent=2,allow_nan=False)
    voice.record(stage="checked",seeds=list(summary))
