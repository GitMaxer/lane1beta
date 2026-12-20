"""Intervene on memory at the same event, without recomputing a prefix or scoring a fake rollout."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_selective_fit import read
from rescore_population_credit import load,require,select
from voice_detail_data import evaluation


def audit(d,n,arm):
    import torch
    from ziwago.cognition.language.detail_trace import read as recall
    state=read(d,arm,n)
    parent=read(d.parent/"voice_event_focus","consolidated",n)
    w=state["W"]
    ids=state["ids"]
    tape=read(d,f"free_{arm}_full",n)
    records=select(load(d,f"{arm}{n}"),"free")
    samples={}
    for i,(log,r) in enumerate(zip(records,tape,strict=True)):
        x=r["x"]
        require(log["memory"]==voice.fingerprint(r["memory"]) and log["x_hash"]==voice.fingerprint(x),
                "Memory or vector changed")
        scores=x@w
        if log["ids"]:
            first=parent["ids"][int((x[0,:516]@parent["W"]).argmax())]
            voice.record(stage="onset",seed=n,previous=first,now=log["ids"][0],target=log["gold"][0])
        torch.testing.assert_close(scores,torch.tensor([s["scores"] for s in log["detail"]]),
                                   atol=1e-5,rtol=1e-5)
        require(not x[0,516:].any(),"Premature detail read")
        for j in range(1,len(x)):
            if log["detail"][j]["active"]:
                torch.testing.assert_close(x[j,516:],recall(x[j],r["memory"],state["detail_gate"]))
        r["log"]=log
        samples[log["group"],log["prompt"]]=r
    forward,_=evaluation()
    rows=forward[1]
    require(len(samples)==2*len(rows),"Missing samples")
    for group in ("forward_0","reverse_0"):
        for i,(prompt,_) in enumerate(rows):
            r=samples[group,prompt]
            log=r["log"]
            for field,pos,bit in ((1,3,4),(2,6,2)):
                # Change just the noun or the day within this held-out minimal pair.
                donor=samples[group,rows[i^bit][0]]
                target=log["gold"][pos]
                other=donor["log"]["gold"][pos]
                require(other!=target and all(x==y for j,(x,y) in enumerate(
                        zip(log["gold"],donor["log"]["gold"],strict=True)) if j!=pos),"Confounded pair")
                if log["ids"][:pos]!=log["gold"][:pos] or len(log["ids"])<=pos:
                    continue
                x=r["x"][pos]
                def decide(memory):
                    tail=recall(x,memory,state["detail_gate"])
                    z=torch.cat((x[:516],tail))@w
                    return ids[int(z.argmax())]
                m=r["memory"].clone()
                require(decide(m)==log["ids"][pos],"Replay drift")
                m[field].zero_()
                off=decide(m)
                m[field]=donor["memory"][field]
                swap=decide(m)
                m=r["memory"].clone()
                m[3-field].zero_()
                voice.record(stage="intervention",seed=n,arm=arm,group=group,index=i,field=field,
                             original=log["ids"][pos],target=target,donor=other,off=off,swapped=swap,
                             other_off=decide(m),prompt=prompt)
    voice.record(stage="verified",seed=n,arm=arm,rollouts=len(tape))


def retention(d,n,arm):
    # Previous trajectories are valid only up to the first changed winner.
    import torch
    prev=d.parent/"voice_event_focus"
    state=read(d,arm,n)
    prior=read(prev,"consolidated",n)
    require(torch.equal(prior["W"],read(prev,"axis",n)["W"]),"Historical profile mismatch")
    for group in ("focus","longer","independent","names"):
        tape=read(prev,f"trajectory_{group}_axis",n)
        logs=select(load(prev,f"{group}_axis{n}"),"free")
        for row,x in zip(logs,tape,strict=True):
            require(row["x_hash"]==voice.fingerprint(x),"Archived event mismatch")
            y=x@state["W"][:516]
            first=next((j for j,t in enumerate(row["ids"]) if state["ids"][int(y[j].argmax())]!=t),None)
            voice.record(stage="prior_replay",seed=n,arm=arm,task=group,prompt=row["prompt"],
                         old=row["exact"],first_changed=first,
                         winner=None if first is None else state["ids"][int(y[first].argmax())])


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    arm=sys.argv[2] if len(sys.argv)>2 else "stable"
    for n in (42,43):
        audit(Path(sys.argv[1]),n,arm)
        retention(Path(sys.argv[1]),n,arm)
