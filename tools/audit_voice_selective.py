"""Verify certificates on stored teacher vectors and replay every active score."""
from collections import Counter
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_selective_fit import read
from voice_relation_axis import active_bank,margin
from rescore_population_credit import load,require,select


def check(d,n):
    import torch
    from types import SimpleNamespace
    from ziwago.cognition.language.local_projector import LocalProjector
    from ziwago.cognition.language.selective_projector import references
    from voice_elastic import fit as elastic_fit
    from ziwago.cognition.language.role_product import role_product
    old=d.parent/"voice_active_experience"
    items=active_bank(d,n)
    base=read(d,"plain",n)
    axis=read(d,"axis",n)
    points=torch.cat([e["x"] for e in items])
    starts=torch.tensor([i for i in range(len(points)) if i%7==0])
    target=torch.tensor([base["ids"].index(t) for e in items for row in e["targets"] for t in row])
    labels=torch.nn.functional.one_hot(target,len(base["ids"])).double()
    sign=torch.tensor([1.,-1.]).repeat(len(starts)//2)
    orient={}
    for key,p in (("plain",base),("axis",axis)):
        basis=p["role_basis"]
        orient[key]=float(torch.sign((margin(points[starts,:64],basis)*sign).sum()))
        x=points.clone()
        for i in starts:
            x[i,384:512]=role_product(points[i,:64],basis)
        if key=="plain":
            torch.testing.assert_close(x,points)
        full=x.double()
        stats=p["statistics"]
        gram=full.T@full
        cross=full.T@labels
        torch.testing.assert_close(gram,stats["gram"],atol=1e-10,rtol=1e-10)
        torch.testing.assert_close(cross,stats["cross"],atol=1e-10,rtol=1e-10)
        gram.diagonal().add_(stats["ridge"])
        solved=torch.linalg.solve(gram,cross-cross.mean(1,keepdim=True)).float()
        torch.testing.assert_close(solved,p["W"],atol=1e-6,rtol=1e-6)
        voice.record(stage="statistic",seed=n,arm=key,n=len(x),max_diff=float((solved-p["W"]).abs().max()),
                     train_errors=int(((x@p["W"]).argmax(1)!=target).sum()))
    for arm in ("selective","elastic","plain","growing","elastic19","axis"):
        p=read(d,arm,n)
        prefix="vocab_" if len(p["ids"])==15 else "mixed_"
        name=prefix+arm
        log=load(d,name+str(n))
        rows=select(log,"free")
        tape=read(d,"trajectory_"+name,n)
        require(voice.fingerprint(p["W"])==select(log,"spec")[0]["projector"],"Mismatched W")
        counters=Counter()
        for r,trace in zip(rows,tape,strict=True):
            require(voice.fingerprint(trace)==r["x_hash"],"Trajectory hash mismatch")
            for x,info in zip(trace,r["detail"],strict=True):
                if info["active"]:
                    torch.testing.assert_close(x@p["W"],torch.tensor(info["scores"]))
                    counters["active"]+=1
                else:
                    counters["silent"]+=1
            if not r["ids"]:
                counters["no_first"]+=1
                continue
            v=trace[0]
            block=role_product(v[:64],p["role_basis"])
            torch.testing.assert_close(block,v[384:512])
            first=r["gold"][0]
            chosen=r["ids"][0]
            counters["first"]+=1
            counters["first_correct"]+=int(chosen==first)
            counters["other_participant"]+=int(chosen==r["gold"][4])
            counters["outside_pair"]+=int(chosen not in (first,r["gold"][4]))
            role_key="axis" if arm=="axis" else "plain"
            side=1 if r["expected"].split()[1] in ("gave","lent") else -1
            right=bool(margin(v[:64],p["role_basis"])*side*orient[role_key]>0)
            counters["role_correct"]+=int(right)
            counters["role_correct_name_wrong"]+=int(right and first!=chosen)
            masked=v.clone()
            masked[448:512].zero_()
            ablated=p["ids"][int((masked@p["W"]).argmax())]
            counters["role_interaction_changes"]+=int(chosen!=ablated)
            counters["no_interaction_correct"]+=int(ablated==first)
        voice.record(stage="replay",seed=n,arm=arm,rows=len(rows),**counters)
    state=read(d,"selective",n)["statistics"]["retention"]
    prior=read(old,"repair",n)
    verified=[ep for ep in read(d,"events_anchors",n) if all(ep["flags"])]
    source=torch.cat([e["x"] for e in verified])
    labels=torch.tensor([prior["ids"].index(t) for e in verified for ts in e["targets"] for t in ts])
    ref=references(prior["W"],source,labels)
    require(all(torch.equal(v,state[k]) if torch.is_tensor(v) else v==state[k]
                for k,v in ref.items()),"Different support at native precision")
    for arm in ("selective","growing","elastic","elastic19"):
        p=read(d,arm,n)
        if arm.startswith("elastic"):
            candidate,_=elastic_fit(d,n,arm=="elastic19")
            reconstructed=candidate["W"]
        else:
            loop=SimpleNamespace(w_projector=torch.empty_like(p["W"]),d_features=len(p["W"]),
                                 token_ids=p["ids"])
            acc=LocalProjector.resume(loop,p["statistics"])
            acc.commit(loop)
            reconstructed=loop.w_projector
        require(torch.equal(reconstructed,p["W"]),"Final projector changed")
        scores=torch.stack([x@p["W"] for x in state["x"]])
        rem=scores.clone()
        rem.scatter_(1,state["y"].unsqueeze(1),-torch.inf)
        gaps=scores.gather(1,state["y"].unsqueeze(1)).flatten()-rem.max(dim=1).values
        require(bool((gaps>0).all()),"Unprotected old decision")
        voice.record(stage="margins",seed=n,arm=arm,rows=len(scores),
                     max_loss=float((state["floor"]-gaps).clamp_min(0).max()))


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for n in (42,43):
        check(Path(sys.argv[1]),n)
    voice.record(stage="checked",seeds=[42,43])
