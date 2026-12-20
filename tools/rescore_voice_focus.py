"""Reconstruct onset, continuation, matching and role interventions. No organism."""
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_selective_fit import read
from rescore_partner_trace import coverage, study, aggregate, evaluate, load, select, require
from voice_focus_causal import cases
from voice_focus_bench import EVENTS, paired_roles
from voice_partner_fit import expanded_bank
from voice_focus_fit import recode


def same_frame(x,p):
    import torch
    from ziwago.cognition.language.role_product import role_product
    from ziwago.cognition.language.event_focus import focus_product
    fn = focus_product if p["cfg"]["onset_code"]=="event-focus" else role_product
    z = x.clone()
    z[384:512] = fn(x[:64],p["role_basis"])
    choices = {}
    for key in ("intact","reverse","blank"):
        tested = z.clone()
        if key=="reverse":
            tested[448:512].neg_()
        elif key=="blank":
            tested[448:512].zero_()
        scores = tested @ p["W"]
        choices[key] = p["ids"][int(scores.argmax())]
    return z,choices


def causal(d,n,profiles,tokens):
    import torch
    events=read(d,"fork",n)
    job=load(d,f"fork{n}")
    spec,=select(job,"spec")
    require(spec["parent"]==job[-1]["parent"] and spec["budget"]==1 and
            spec["projector"]==voice.fingerprint(profiles["shared"]["W"]),"Fork identity")
    comparisons={arm:{} for arm in profiles}
    records={}
    for (key,prompt),r,raw in zip(cases(),events,select(job,"onset"),strict=True):
        k,swap,passive,side=key
        require(r["key"]==key==tuple(raw["key"]) and r["prompt"]==raw["prompt"]==prompt
                and r["words"]==raw["ids"] and r["raster"]==raw["raster"]
                and r["ticks"]==raw["ticks"] and r["active"]==raw["active"] and
                voice.fingerprint(r["ordered"],r["native"],r["query"],r["x"])==raw["signature"],
                "Altered fork")
        records[key]=r
        if not r["active"]:
            require(not r["words"],"Silent vote")
            continue
        target=tokens[EVENTS[k][side^swap]]
        other=tokens[EVENTS[k][1^side^swap]]
        for arm,p in profiles.items():
            z,choices=same_frame(r["x"],p)
            if arm=="shared":
                require(torch.equal(z,r["x"]) and [choices["intact"]]==r["words"],"Onset reconstruction")
                torch.testing.assert_close(z@p["W"],torch.tensor(r["scores"]))
            comparisons[arm][key]=dict(target=target,other=other,**choices)
    require(len(records)==32,"Missing crossed cells")
    out={}
    for arm,choices in comparisons.items():
        stats=dict(total=len(records),active=len(choices),
            correct=sum(v["intact"]==v["target"] for v in choices.values()),
            blank=sum(v["blank"]==v["target"] for v in choices.values()),
            reversed_to_peer=sum(v["reverse"]==v["other"] for v in choices.values()),
            changed=sum(v["reverse"]!=v["intact"] for v in choices.values()),
            causal_pair=sum(v["intact"]==v["target"] and v["reverse"]==v["other"] for v in choices.values()))
        for j,label in enumerate(("direction","voice","focus"),1):
            pairs=[]
            for key in records:
                if key[j]:continue
                paired=key[:j]+(1,)+key[j+1:]
                pairs.append((key,paired))
            complete=[(choices[a],choices[b]) for a,b in pairs if a in choices and b in choices]
            stats[label]=dict(n=len(pairs),active=len(complete),
                both_correct=sum(a["intact"]==a["target"] and b["intact"]==b["target"] for a,b in complete),
                changed=sum(a["intact"]!=b["intact"] for a,b in complete),
                collisions={field:sum(torch.equal(records[a][field],records[b][field]) for a,b in pairs)
                            for field in ("ordered","query","x")},
                same_raster=sum(records[a]["raster"]==records[b]["raster"] for a,b in pairs))
        out[arm]=stats
    return out


def matched(previous,rows):
    both=before=after=gain=loss=0
    for a,b in zip(previous,rows,strict=True):
        require((a["group"],a["prompt"],a["gold"])==(b["group"],b["prompt"],b["gold"]),"Pair drift")
        gain+=int(b["exact"] and not a["exact"])
        loss+=int(a["exact"] and not b["exact"])
        i=len(a["gold"])-3
        if a["ids"][:i]==b["ids"][:i]==a["gold"][:i]:
            both+=1
            before+=int(a["ids"][i:i+1]==a["gold"][i:i+1])
            after+=int(b["ids"][i:i+1]==a["gold"][i:i+1])
    return dict(gained=gain,lost=loss,common=both,partner_before=before,partner_after=after)


def factorized(rows):
    by_key={(r["group"],r["prompt"]):r for r in rows}
    jobs=[]
    for group in ("forward_0","reverse_0"):
        for scene in paired_roles().values():
            jobs.append([by_key[group,p] for p,_ in scene.values()])
    return dict(quartets=len(jobs),all_four=sum(all(v["exact"] for v in batch) for batch in jobs),
                first_four=sum(all(v["ids"][:1]==v["gold"][:1] for v in batch) for batch in jobs))


def rescore(d,n):
    import torch
    old=d.parent/"voice_partner_trace"
    ids,tokens,_=coverage(d.parent/"voice_selective_memory",n,True)
    prior=read(old,"trace",n)
    for name in ("names","longer"):
        prior,ids=study(old,n,name,prior,ids,tokens)
    profiles={arm:read(d,arm,n) for arm in ("retimed","axis","shared")}
    baseline=profiles["retimed"]
    automatic=read(d,"consolidated",n)
    verified=profiles["axis"]
    require(automatic["cfg"]==verified["cfg"] and automatic["ids"]==verified["ids"]
            and torch.equal(automatic["W"],verified["W"])
            and torch.equal(automatic["partner_gate"],verified["partner_gate"])
            and all(torch.equal(v,automatic["role_basis"][k]) for k,v in verified["role_basis"].items())
            and all(torch.equal(automatic["statistics"][k],verified["statistics"][k])
                    for k in ("gram","cross","counts")),"Automatic update and reference differ")
    require((d/f"retimed{n}.pt").read_bytes()==(old/f"retimed{n}.pt").read_bytes(),"Parent mismatch")
    bank=list(expanded_bank(old,n))
    observed={edge for *_,edge in bank}
    require(all(tuple(sorted((tokens[a],tokens[b]))) not in observed for a,b,*_ in EVENTS),
            "Training overlap")
    summary={}
    for arm,p in profiles.items():
        require(p["experience"]==baseline["experience"] and p["frozen"]==baseline["frozen"]
                and p["ids"]==ids and torch.equal(p["partner_gate"],baseline["partner_gate"])
                and all(torch.equal(p["memory"][k],baseline["memory"][k]) for k in voice.BANK)
                and torch.equal(p["event_correction"],baseline["event_correction"]),"Wrong branch")
        x=recode(bank,p).double()
        y=torch.tensor([ids.index(t) for _,ts,*_ in bank for t in ts])
        one=torch.nn.functional.one_hot(y,len(ids)).double()
        gram=x.T@x
        cross=x.T@one
        torch.testing.assert_close(gram,p["statistics"]["gram"])
        torch.testing.assert_close(cross,p["statistics"]["cross"])
        gram.diagonal().add_(p["statistics"]["ridge"])
        W=torch.linalg.solve(gram,cross-cross.mean(1,keepdim=True))
        torch.testing.assert_close(W.float(),p["W"])
    summary["fork"]=causal(d,n,profiles,tokens)
    for group in ("longer","focus","independent","names"):
        parent=prev=None
        summary[group]={}
        for arm,p in profiles.items():
            if group in ("independent","names") and arm=="shared":
                continue
            folder=old if arm=="retimed" and group=="longer" else d
            result,root,rows=evaluate(folder,n,arm,group,ids,tokens)
            require(parent is None or root==parent,"Unmatched physiology")
            if group=="focus":
                result["roles"]=factorized(rows)
            tape=read(folder,f"trajectory_{group}_{arm}",n)
            for x,r in zip(tape,rows,strict=True):
                if r["detail"][0]["active"]:
                    z,choices=same_frame(x[0],p)
                    require(torch.equal(z,x[0]) and r["ids"][:1]==[choices["intact"]],"Wrong onset")
            if prev is None:
                prev,parent=rows,root
            else:
                result["paired"]=matched(prev,rows)
            summary[group][arm]=result
            voice.record(stage="scored",seed=n,group=group,arm=arm,**result["all"])
    return summary


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    d=Path(sys.argv[1])
    results={n:rescore(d,n) for n in (42,43)}
    with (d/"results.json").open("x",encoding="utf-8") as file:
        json.dump(results,file,indent=2,allow_nan=False)
    voice.record(stage="checked",seeds=list(results))
