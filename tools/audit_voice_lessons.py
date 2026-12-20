"""Reconstruct local statistics and audit transfer on frozen teacher events.

Requires the project limiter. No organism instantiation. Free answers are read
only for the last, separate X @ W replay; nothing here updates a live decoder.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from rescore_population_credit import load,require,select


def audit(folder,n):
    import torch
    from ziwago.cognition.language.experience import ActiveExperience
    def saved(name):
        return torch.load(folder/f"{name}{n}.pt",map_location="cpu",weights_only=True)
    def evidence(key):
        return saved("events_"+key)
    def choices(features,profile):
        # Use the same per-position matrix-vector product as live SLL.
        return [profile["ids"][int((x@profile["W"]).argmax())] for x in features]
    def wrong(rows,profile):
        errors=set()
        for ep in rows:
            expected=sum(ep["targets"],[])
            actual=choices(ep["x"],profile)
            errors.update((ep["uid"],i) for i,(a,b) in enumerate(zip(actual,expected,strict=True)) if a!=b)
        return errors
    paths={"seed":["seed"]}
    for key in ("batch_a","batch_b","batch_c"):
        paths[key]=paths["seed"]+[key]
    logs=load(folder,f"explore{n}")
    paths["expanded"]=paths[select(logs,"spec")[0]["initial"]]+["next_batch_b"]
    for row in select(logs,"applied"):
        paths[row["arm"]]=paths["expanded"]+[row["source"]]
    for key in ("links","island"):
        paths[key]=paths["repair"]+[key]
    for key in ("exchange","repeat"):
        paths[key]=paths["links"]+[key]
    parent={"expanded":"batch_c","easy":"expanded","repair":"expanded","links":"repair","island":"repair"}
    parent.update(exchange="links",repeat="links")
    summary={}
    studies={f"study_{i}":evidence(f"study_{i}") for i in range(4)}
    for arm,keys in paths.items():
        p=saved(arm)
        events=[ep for key in keys for ep in evidence(key)]
        journal=ActiveExperience.from_state(p["experience"])
        require(len(events)==len({e["uid"] for e in events})==journal.stats()["completed"],"Receipt support")
        for ep in events:
            require(voice.fingerprint(ep["x"])==ep["hash"] and all(ep["flags"])
                    and journal.contains(ep["uid"]),"Invalid stored features or receipt")
        x=torch.cat([e["x"] for e in events]).double()
        y=torch.tensor([p["ids"].index(t) for e in events for r in e["targets"] for t in r])
        target=torch.nn.functional.one_hot(y,len(p["ids"])).double()
        stats=p["statistics"]
        gram=x.T@x
        cross=x.T@target
        torch.testing.assert_close(gram,stats["gram"],atol=1.e-10,rtol=1.e-10)
        torch.testing.assert_close(cross,stats["cross"],atol=1.e-10,rtol=1.e-10)
        require(torch.equal(target.sum(0).long(),stats["counts"]),"Wrong lexical counts")
        gram.diagonal().add_(stats["ridge"])
        ref=torch.linalg.solve(gram,cross-cross.mean(dim=1,keepdim=True)).float()
        torch.testing.assert_close(ref,p["W"],atol=1.e-6,rtol=1.e-6)
        result=dict(decisions=len(y),width=x.size(1),ridge=stats["ridge"],
                    max_diff=float((ref-p["W"]).abs().max()),training_errors=len(wrong(events,p)))
        if arm in parent:
            prev=saved(parent[arm])
            prior=events[:-len(evidence(keys[-1]))]
            before,after=wrong(prior,prev),wrong(prior,p)
            result.update(previous=sum(len(e["x"]) for e in prior),lost=len(after-before),gained=len(before-after))
        if arm in {"expanded","repair","easy"}:
            result["probes"]={k:len(wrong(rows,p)) for k,rows in studies.items()}
        if arm=="expanded":
            for rows in studies.values():
                for ep in rows:
                    require(choices(ep["x"],p)==ep["predictions"],"Teacher feedback mismatch")
        if arm in ("exchange","repeat"):
            stem="partner_"
        elif arm in ("links","island"):
            stem="vocab_"
        elif arm in ("repair","expanded","easy"):
            stem="plus_"
        else:
            stem="free_"
        prefixes=[stem]+(["challenge_"] if arm=="batch_c" else [])
        count=0
        for pre in prefixes:
            results=select(load(folder,f"{pre}{arm}{n}"),"free")
            traces=saved("trajectory_"+("" if pre=="free_" else pre)+arm)
            for record,features in zip(results,traces,strict=True):
                require(voice.fingerprint(features)==record["x_hash"],"Trajectory hash mismatch")
                for step,feature in zip(record["detail"],features,strict=True):
                    if step["active"]:
                        torch.testing.assert_close(feature@p["W"],torch.tensor(step["scores"]))
                        count+=1
        if arm in ("links","island","exchange","repeat"):
            baseline=saved("repair")
            old=select(load(folder,f"plus_repair{n}"),"free")
            original=saved("trajectory_plus_repair")
            losses=[]
            for a,x,b,z in zip(old,original,results,traces):
                if a["group"].startswith("challenge"):
                    break
                require(a["prompt"]==b["prompt"],"Prior cases differ")
                if not a["exact"] or b["exact"]:
                    continue
                i=next(i for i,t in enumerate(a["ids"]) if b["ids"][i:i+1]!=[t])
                require(i<len(z),"Missing divergence")
                label=a["ids"][i]
                winner=choices(x[i:i+1],p)[0]
                earlier=choices(z[i:i+1],baseline)[0] if b["detail"][i]["active"] else None
                actual=b["ids"][i] if i<len(b["ids"]) else None
                if winner==label:
                    why="event_or_state"
                elif winner not in baseline["ids"]:
                    why="novel_column"
                else:
                    why="prior_column"
                losses.append(dict(prompt=a["prompt"],index=i,gold=label,observed=actual,
                                   new_W_old_x=winner,old_W_new_x=earlier,same_x=torch.equal(x[i],z[i]),
                                   reason_on_old_trace=why))
            result["paired_losses"]=losses
        result["replayed_active"]=count
        summary[arm]=result
    return summary


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for n in (42,43):
        voice.record(stage="reconstruction",seed=n,arms=audit(Path(sys.argv[1]),n))
    voice.record(stage="checked",seeds=[42,43])
